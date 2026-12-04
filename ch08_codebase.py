"""Chapter 8: Finding Code for a Coding Agent in a Large Repository.

    git clone --depth 1 https://github.com/langchain-ai/langchain

    python ch08_codebase.py file    # which lines of one LangChain file answer a question, then a long file
    python ch08_codebase.py tree    # narrow from folders to files to lines with one Choice per folder
    python ch08_codebase.py find "where is a risky tool call blocked?"   # the search as one command
    python ch08_codebase.py agent   # a small agent with and without the search, three runs per task
    python ch08_codebase.py serve   # the search as an MCP tool, for a coding agent to start
    python ch08_codebase.py bench   # Claude Code with and without that tool, three runs per task

Needs TYPESAFE_API_KEY and OPENAI_API_KEY in .env, and Claude Code for the bench command. The clone is expected next to this file; set
LANGCHAIN_REPO to use another path. For a LangSmith trace of each command (and of each agent run),
also set LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
"""

import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage
from langchain.tools import tool
from langsmith import traceable
from langsmith.utils import ContextThreadPoolExecutor  # a ThreadPoolExecutor that keeps the trace
from typesafe_sdk import Choice, Noul, NoulCriteria, RetryPolicy, TypeSafeClient

load_dotenv()

MODEL = "jev-latest"
REPO = (Path(os.environ.get("LANGCHAIN_REPO", Path(__file__).parent / "langchain")) / "libs").resolve()
MAX_OPTIONS = 255  # the most options a Choice question accepts
MAX_PART = 1500  # the most lines of a long file we send in one request
MAX_WORKERS = 4  # start low; if you see 429s, lower it, as the TypeSafe cookbooks advise
PRICE_PER_TOKEN = 42 / 1_000_000_000  # $42 per billion input tokens; output is free

client = TypeSafeClient(
    api_key=os.environ.get("TYPESAFE_API_KEY"),
    model=MODEL,
    retry=RetryPolicy(),  # the defaults: 2 retries, backoff from 0.5 s up to 5 s
    timeout=30.0,
)


class JevUsage:
    """Count Jev calls and input tokens. Safe to update from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = self.input_tokens = 0

    def add(self, response) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += response.usage.input_tokens or 0

    def report(self) -> str:
        return (f"Jev total: {self.calls} calls, {self.input_tokens} input tokens, "
                f"${self.input_tokens * PRICE_PER_TOKEN:.6f}")


usage = JevUsage()


# ---------------------------------------------------------------- lines


def line_id(i: int) -> str:
    return f"L{i + 1}"  # the same number your editor shows


def numbered(lines: list[str], indexes: list[int]) -> str:
    """Prefix each line with its ID, as in TypeSafe's semantic_find cookbook."""
    return "\n".join(f"{line_id(i)}| {lines[i]}" for i in indexes)


def exists_question(query: str) -> Noul:
    return Noul(
        instructions=f'Does any line of the document address or answer: "{query}"?',
        criteria=NoulCriteria(
            true="At least one line of the document states or directly implies the answer",
            false="No line of the document addresses this",
        ),
    )


@dataclass
class Found:
    exists: float
    ranked: list[tuple[int, float]]  # (line index, probability), best first
    input_tokens: int


def _rank(probabilities: dict[str, float], ids: dict[str, int]) -> list[tuple[int, float]]:
    pairs = [(index, probabilities.get(key, 0.0)) for key, index in ids.items()]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)


@traceable
def find_lines(query: str, lines: list[str], indexes: list[int] | None = None) -> Found:
    """Ask which line answers the query, and whether any line does."""
    indexes = list(range(len(lines))) if indexes is None else indexes
    if len(indexes) > MAX_OPTIONS:
        raise ValueError(f"{len(indexes)} lines; use find_in_long_file() above {MAX_OPTIONS}")
    ids = {line_id(i): i for i in indexes}
    where = Choice(
        instructions=f'Which line of the document contains the answer to: "{query}"?',
        criteria={key: None for key in ids},  # the text of each line is already in the state
    )
    response = client.system_one(
        state=numbered(lines, indexes),
        questions={"where": where, "exists": exists_question(query)},
    )
    usage.add(response)
    return Found(
        exists=response.answers["exists"].noul,
        ranked=_rank(response.answers["where"].probabilities, ids),
        input_tokens=response.usage.input_tokens or 0,
    )


@traceable
def pick_blocks(query: str, lines: list[str], start: int, end: int, block: int) -> Found:
    """First pass over lines[start:end]: which block of lines holds the answer, and does any?"""
    block_ids = {f"B{n:02d}": first for n, first in enumerate(range(start, end, block))}
    parts = []
    for key, first in block_ids.items():  # a header line in front of every block
        parts += [f"## {key}", numbered(lines, list(range(first, min(first + block, end))))]
    which_block = Choice(
        instructions=f'Which block of the document contains the answer to: "{query}"?',
        criteria={key: None for key in block_ids},
    )
    response = client.system_one(
        state="\n".join(parts), questions={"block": which_block, "exists": exists_question(query)}
    )
    usage.add(response)
    exists = response.answers["exists"].noul
    ranked = _rank(response.answers["block"].probabilities, block_ids)
    # Weight each block by the part's exists answer, so blocks from different parts can be compared.
    return Found(exists, [(first, p * exists) for first, p in ranked], response.usage.input_tokens or 0)


@traceable
def find_in_long_file(query: str, lines: list[str], block: int = 40, keep: int = 2) -> Found:
    """Two passes: a Choice over blocks of 40 lines, then find_lines() on the best two blocks.
    Above 1,500 lines the first pass is split into equal parts, to stay under the 32,000-token limit per question."""
    count = -(-len(lines) // MAX_PART)  # how many parts
    part = -(-len(lines) // (count * block)) * block  # lines per part, a whole number of blocks
    starts = range(0, len(lines), part)
    with ContextThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        passes = list(pool.map(lambda s: pick_blocks(query, lines, s, min(s + part, len(lines)), block), starts))
    blocks = sorted((pair for found in passes for pair in found.ranked), key=lambda pair: pair[1], reverse=True)
    indexes = sorted(i for first, _ in blocks[:keep] for i in range(first, min(first + block, len(lines))))
    second = find_lines(query, lines, indexes)
    return Found(
        exists=max(found.exists for found in passes),
        ranked=second.ranked,
        input_tokens=sum(found.input_tokens for found in passes) + second.input_tokens,
    )


def search_lines(query: str, lines: list[str]) -> Found:
    """One pass for a short file, two for a long one."""
    return find_lines(query, lines) if len(lines) <= MAX_OPTIONS else find_in_long_file(query, lines)


def window(lines: list[str], center: int, radius: int = 10) -> str:
    """The numbered lines around one line. This is what the frontier model reads."""
    start, end = max(0, center - radius), min(len(lines), center + radius + 1)
    return numbered(lines, list(range(start, end)))


MIDDLEWARE = REPO / "langchain_v1" / "langchain" / "agents" / "middleware"
FILE = MIDDLEWARE / "auto_mode.py"
QUERIES = [
    "Where is a risky tool call blocked?",
    "Where is the conversation summarized?",  # not in this file
]
LLM_QUESTION = "Explain how this code decides to block a tool call, and what the agent gets back when it does."

LONG_FILE = MIDDLEWARE / "summarization.py"
LONG_QUERY = "Where are the old messages replaced by a summary?"

frontier = init_chat_model("openai:gpt-6-sol")


def ask_frontier(text: str) -> tuple[int, str]:
    reply = frontier.invoke(
        [
            {"role": "system", "content": "You review Python code. Answer in at most five sentences."},
            {"role": "user", "content": f"{LLM_QUESTION}\n\n```\n{text}\n```"},
        ]
    )
    return reply.usage_metadata["input_tokens"], reply.text


@traceable
def search_file() -> None:
    lines = FILE.read_text().splitlines()
    print(f"== {FILE.relative_to(REPO)}: {len(lines)} lines")
    for query in QUERIES:
        found = find_lines(query, lines)
        print(f"\n{query}\n  exists={found.exists:.2f}  jev_tokens={found.input_tokens}")
        for index, p in found.ranked[:3]:
            print(f"  {line_id(index)} p={p:.2f}  {lines[index].strip()[:70]}")
        if query == QUERIES[0]:
            best_line = found.ranked[0][0]

    print("\n== frontier model: whole file vs window")
    whole_tokens, whole_answer = ask_frontier("\n".join(lines))
    window_tokens, window_answer = ask_frontier(window(lines, best_line, radius=10))
    print(f"  whole file : input_tokens={whole_tokens}\n    {whole_answer[:800]}")
    print(f"  window     : input_tokens={window_tokens} (+ {usage.input_tokens} Jev tokens so far)")
    print(f"    {window_answer[:800]}")

    long_lines = LONG_FILE.read_text().splitlines()
    print(f"\n== {LONG_FILE.relative_to(REPO)}: {len(long_lines)} lines\n\n{LONG_QUERY}")
    try:
        find_lines(LONG_QUERY, long_lines)
    except ValueError as error:
        print(f"  one pass refused: {error}")
    started = time.perf_counter()
    found = find_in_long_file(LONG_QUERY, long_lines)
    print(f"  two passes: exists={found.exists:.2f}  jev_tokens={found.input_tokens}  "
          f"seconds={time.perf_counter() - started:.2f}")
    for index, p in found.ranked[:3]:
        print(f"  {line_id(index)} p={p:.2f}  {long_lines[index].strip()[:70]}")
    print(f"\n{usage.report()}")


# ---------------------------------------------------------------- folders to files

TOP_LEVEL = re.compile(r"^(?:async def|def|class) (\w+)", re.MULTILINE)
MAX_NAMES = 150  # file names in the description of one folder


@lru_cache(maxsize=None)
def sources(folder: Path) -> tuple[Path, ...]:
    """Every Python source file under a folder. Tests and __init__.py files are left out."""
    return tuple(sorted(
        p for p in folder.rglob("*.py")
        if "tests" not in p.relative_to(REPO).parts and p.name != "__init__.py"
    ))


def describe(path: Path) -> str:
    """A short description of a folder or file: names, and the first line of a file's docstring."""
    if path.is_dir():
        names = [str(p.relative_to(path)) for p in sources(path)]
        step = -(-len(names) // MAX_NAMES)  # every file name, or an even sample of about 150 of them
        return f"Folder {path.name}/ containing: {', '.join(names[::step])}"
    text = path.read_text()
    docstring = text[3:].lstrip().split("\n")[0].strip('" ') if text.startswith('"""') else ""
    defined = TOP_LEVEL.findall(text)
    return f"File {path.name}. {docstring} Defines: {', '.join(defined[:40]) or 'nothing'}"


def children(folder: Path) -> list[Path]:
    """Subfolders that hold Python source, then .py files, each in sorted order."""
    folders = sorted(p for p in folder.iterdir() if p.is_dir() and sources(p))
    files = sorted(p for p in folder.iterdir() if p in sources(folder))
    return (folders + files)[:MAX_OPTIONS]


@dataclass
class Candidate:
    path: Path
    product: float = 1.0  # product of the probabilities of every decision on the path
    decisions: int = 0
    trail: list[tuple[str, float]] = field(default_factory=list)

    @property
    def score(self) -> float:
        # The cookbook's path score: product(edge_probabilities) ** (1 / decisions)
        return self.product ** (1 / self.decisions) if self.decisions else 1.0


@traceable
def expand(query: str, parent: Candidate, root: Path) -> list[Candidate]:
    kids = children(parent.path)
    if len(kids) == 1:  # one way down is not a decision; no call needed
        only = kids[0]
        return [Candidate(only, parent.product, parent.decisions, parent.trail + [(only.name, 1.0)])]
    keys = {f"c{i}": kid for i, kid in enumerate(kids)}
    question = Choice(
        instructions="Which item in `folder` most likely holds the code that answers `query`?",
        criteria={key: describe(kid) for key, kid in keys.items()},
    )
    response = client.system_one(
        state={"query": query, "folder": str(parent.path.relative_to(root)) or "."},
        questions={"next": question},
    )
    usage.add(response)
    probabilities = response.answers["next"].probabilities
    result = []
    for key, kid in keys.items():
        p = max(probabilities.get(key, 0.0), 1e-9)
        result.append(Candidate(kid, parent.product * p, parent.decisions + 1, parent.trail + [(kid.name, p)]))
    return result


def walk_tree(query: str, root: Path = REPO, beam_width: int = 2, max_depth: int = 10) -> list[Candidate]:
    """Beam search from the root folder down to files. Returns the best files, best first."""
    beam = [Candidate(root)]
    for _ in range(max_depth):
        open_folders = [c for c in beam if c.path.is_dir()]
        if not open_folders:
            break
        with ContextThreadPoolExecutor(max_workers=beam_width) as pool:
            expanded = list(pool.map(lambda c: expand(query, c, root), open_folders))
        finished = [c for c in beam if c.path.is_file()]
        candidates = finished + [kid for kids in expanded for kid in kids]
        beam = sorted(candidates, key=lambda c: c.score, reverse=True)[:beam_width]
    return [c for c in beam if c.path.is_file()]


TREE_QUERIES = [
    "Where is a risky tool call blocked?",
    "Where is Markdown text split on its headers?",
    "Where does the OpenAI chat model turn a message into the dictionary the API expects?",
]


@traceable
def narrow() -> None:
    print(f"== {len(sources(REPO))} Python source files under libs/")
    for query in TREE_QUERIES:
        before, started = usage.input_tokens, time.perf_counter()
        files = walk_tree(query)
        print(f"\n{query}")
        for candidate in files:
            print(f"  score={candidate.score:.2f}  " + " > ".join(f"{n} ({p:.2f})" for n, p in candidate.trail))
        if not files:
            print("  no file reached")
            continue
        lines = files[0].path.read_text().splitlines()
        found = search_lines(query, lines)
        top, p = found.ranked[0]
        print(f"  line: {files[0].path.relative_to(REPO)} {line_id(top)} of {len(lines)} p={p:.2f} exists={found.exists:.2f}")
        print("  " + window(lines, top, radius=3).replace("\n", "\n  "))
        print(f"  Jev input tokens for this query: {usage.input_tokens - before}"
              f"  seconds: {time.perf_counter() - started:.2f}")
    print(f"\n{usage.report()}")


# ---------------------------------------------------------------- the agent


def find_in_repo(query: str) -> str:
    """Walk the tree, search the best file, and return a short header and a window of lines."""
    files = walk_tree(query)
    if not files:
        return "No file found."
    best = files[0]
    lines = best.path.read_text().splitlines()
    found = search_lines(query, lines)
    top_line, p_line = found.ranked[0]
    rel = best.path.relative_to(REPO.parent)
    others = ", ".join(str(c.path.relative_to(REPO.parent)) for c in files[1:])
    header = (
        f"{rel} ({len(lines)} lines, path score {best.score:.2f}), best line {line_id(top_line)} "
        f"(p={p_line:.2f}), exists={found.exists:.2f}"
    )
    if others:
        header += f"\nOther candidate files: {others}"
    return f"{header}\n{window(lines, top_line, radius=8)}"


@traceable
def find_with_usage(query: str) -> str:
    """find_in_repo(), plus one line with what the search cost in Jev calls, tokens and seconds."""
    started, calls, tokens = time.perf_counter(), usage.calls, usage.input_tokens
    text = find_in_repo(query)
    return (f"{text}\nJev: {usage.calls - calls} calls, {usage.input_tokens - tokens} input tokens, "
            f"{time.perf_counter() - started:.1f} seconds")


def find() -> None:
    print(find_with_usage(sys.argv[2]))


TOOL_DESCRIPTION = (
    "Find where in this repository something happens. Call this first for any question about where "
    "code lives or how something works, with the question in plain words. It returns the best file, "
    "the best line, an `exists` value between 0 and 1, and a window of numbered lines around the best "
    "line. If `exists` is 0.5 or higher, the window is probably the answer. If it is lower, the window "
    "is probably wrong: ask again in other words, or use Grep."
)


def serve() -> None:
    """Offer find_in_repo to a coding agent as an MCP tool, over stdin and stdout."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("jev")
    server.tool(name="find_in_repo", description=TOOL_DESCRIPTION)(find_with_usage)
    server.run()


# How Claude Code starts the server: this same file, with the serve command.
MCP_CONFIG = {"mcpServers": {"jev": {"command": sys.executable, "args": [str(Path(__file__).resolve()), "serve"]}}}
JEV_TOOL = "mcp__jev__find_in_repo"
FIRST = "To find code in this repository, call the find_in_repo tool first, before Grep or Glob."

RUNS = 3
# Each task is a question and the files that answer it, checked by hand against the clone.
TASKS = [
    ("Where does the code check that a run of digits is a real payment card number before hiding it?",
     ["agents/middleware/_redaction.py"]),
    ("Where is JSON that was cut off in the middle of a stream repaired so it can still be read?",
     ["langchain_core/utils/json.py"]),
    ("Where are old tool results thrown away once the conversation gets too big?",
     ["agents/middleware/context_editing.py"]),
    ("Where are provider-specific caching hints removed from a request before it goes to a backup model?",
     ["agents/middleware/model_fallback.py"]),
    ("Where is a terminal command stopped when it runs for too long?",
     ["agents/middleware/shell_tool.py"]),
    ("Where does the code avoid writing the same document into a vector store twice?",
     ["langchain_core/indexing/api.py"]),
]
TASK = (
    "{question} Search this checkout of the LangChain repository. Name the file and the "
    "function or method, and explain it in two sentences. Do not change any files."
)


ROOT = REPO.parent  # the clone's root folder; every path the tools print is relative to it


@tool
def list_files(folder: str = "libs") -> str:
    """List the folders and Python files directly inside one folder of the repository."""
    target = (ROOT / folder).resolve()
    if not target.is_dir() or ROOT not in [target, *target.parents]:
        return f"no folder named {folder!r}"
    return "\n".join(f"{p.relative_to(ROOT)}{'/' if p.is_dir() else ''}" for p in children(target))


@tool
def grep(pattern: str) -> str:
    """Search every Python file in the repository for a regular expression.
    Returns up to 40 matches as path:line: text."""
    try:
        regex = re.compile(pattern)
    except re.error as error:
        return f"bad pattern: {error}"
    hits = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()[:120]}"
        for path in sources(REPO)
        for n, line in enumerate(path.read_text().splitlines(), start=1)
        if regex.search(line)
    ]
    more = f"\n... and {len(hits) - 40} more matches" if len(hits) > 40 else ""
    return "\n".join(hits[:40]) + more if hits else "no matches"


@tool
def read_file(path: str, start: int = 1, end: int = 400) -> str:
    """Return lines start to end of a file, numbered. At most 400 lines per call."""
    target = (ROOT / path).resolve()
    if ROOT not in target.parents or not target.is_file():
        return f"no file named {path!r}"
    lines = target.read_text().splitlines()
    first = max(start, 1) - 1
    last = min(end, first + 400, len(lines))
    return f"{path}: {len(lines)} lines\n{numbered(lines, list(range(first, last)))}"


SYSTEM_PROMPT = (
    "You are a careful software engineer reading the LangChain repository, a Python monorepo. "
    "Use the tools to find and read code. Paths are relative to the repository root, and the code is under libs/."
)
find_tool = tool(find_in_repo, description=TOOL_DESCRIPTION)
FIND_HINT = " Use find_in_repo first, and use the other tools only if its window is not enough."


def build_agent(tools: list, prompt: str):
    """The Chapter 10 setup: the same model and the same call limit as a backstop."""
    return create_agent(
        "openai:gpt-6-luna",
        tools=tools,
        system_prompt=prompt,
        middleware=[ModelCallLimitMiddleware(run_limit=20, exit_behavior="end")],
    )


VARIANTS = {
    "grep and read": build_agent([list_files, grep, read_file], SYSTEM_PROMPT),
    "with find": build_agent([list_files, grep, read_file, find_tool], SYSTEM_PROMPT + FIND_HINT),
}


@traceable(name="agent_run")  # one trace per run: the agent, its tools, and the Jev calls inside find_in_repo
def run_once(label: str, question: str, answers: list[str]) -> dict:
    usage.calls = usage.input_tokens = 0
    started = time.perf_counter()
    result = VARIANTS[label].invoke(
        {"messages": [{"role": "user", "content": TASK.format(question=question)}]},
        {"recursion_limit": 100},
    )
    seconds = time.perf_counter() - started
    replies = [m for m in result["messages"] if isinstance(m, AIMessage)]
    calls = [call["name"] for m in replies for call in m.tool_calls]
    answer = result["messages"][-1].text
    return {
        "steps": len(replies),
        "seconds": seconds,
        "agent_input": sum((m.usage_metadata or {}).get("input_tokens", 0) for m in replies),
        "jev_input": usage.input_tokens,
        "reads": calls.count("read_file"),
        "greps": calls.count("grep"),
        "finds": calls.count("find_in_repo"),
        "correct": any(path in answer for path in answers),  # a plain check: the answer names the file
        "answer": " ".join(answer.split())[:160],
    }


def compare_agents() -> None:
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else RUNS
    rows: dict[str, list[dict]] = {label: [] for label in VARIANTS}
    for number, (question, answers) in enumerate(TASKS, start=1):
        print(f"\n== task {number}: {question}")
        for _ in range(runs):  # interleave the variants, as in Chapter 10
            for label in VARIANTS:
                row = run_once(label, question, answers)
                rows[label].append(row)
                print(f"{label:13} steps={row['steps']} seconds={row['seconds']:.1f} "
                      f"agent_input={row['agent_input']} jev_input={row['jev_input']} greps={row['greps']} "
                      f"reads={row['reads']} finds={row['finds']} correct={row['correct']}\n  {row['answer']}")

    print("\nvariant        median seconds  median agent tokens  median Jev tokens  median reads  correct")
    for label, done in rows.items():
        print(f"{label:13}  {statistics.median(r['seconds'] for r in done):>14.1f}"
              f"  {statistics.median(r['agent_input'] for r in done):>19.0f}"
              f"  {statistics.median(r['jev_input'] for r in done):>17.0f}"
              f"  {statistics.median(r['reads'] for r in done):>12.0f}"
              f"  {sum(r['correct'] for r in done)}/{len(done)}")


# ---------------------------------------------------------------- Claude Code

CLAUDE_VARIANTS = ["plain", "with jev"]
BENCH = Path(__file__).parent / "output" / "bench"


def run_claude(label: str, question: str, answers: list[str], log: Path) -> dict:
    """One headless Claude Code run in the clone. The whole event stream is saved to `log`."""
    with_jev = label == "with jev"
    command = [
        "claude", "-p", TASK.format(question=question),
        "--output-format", "stream-json", "--verbose",  # one JSON event per line, tool calls included
        "--model", "sonnet",
        "--setting-sources", "project", "--strict-mcp-config",  # nothing from the user's own setup
        "--permission-mode", "dontAsk", "--max-turns", "30", "--no-session-persistence",
        "--mcp-config", json.dumps(MCP_CONFIG if with_jev else {"mcpServers": {}}),
        "--allowedTools", "Read", "Grep", "Glob", *([JEV_TOOL] if with_jev else []),
    ]
    if with_jev:  # without this sentence Claude Code went straight to Grep in our first try
        command += ["--append-system-prompt", FIRST]
    stream = subprocess.run(command, cwd=REPO.parent, capture_output=True, text=True, timeout=900).stdout
    log.write_text(stream)
    events = [json.loads(line) for line in stream.splitlines() if line.startswith("{")]
    result = events[-1]  # the last event holds the answer, the time, the cost and the token counts
    blocks = [b for e in events if e["type"] in ("assistant", "user") for b in e["message"]["content"]
              if isinstance(b, dict)]
    calls = [b for b in blocks if b["type"] == "tool_use"]
    finds = [b for b in calls if b["name"] == JEV_TOOL]
    tokens = result["usage"]
    answer = result.get("result") or ""
    return {
        "seconds": result["duration_ms"] / 1000,
        "turns": result["num_turns"],
        "input": tokens["input_tokens"] + tokens["cache_creation_input_tokens"] + tokens["cache_read_input_tokens"],
        "output": tokens["output_tokens"],
        "cost": result["total_cost_usd"],
        "jev_input": sum(int(n) for b in blocks if b["type"] == "tool_result"  # the tool's own last line
                         for n in re.findall(r"Jev: \d+ calls, (\d+) input tokens", json.dumps(b["content"]))),
        "calls": len(calls),
        "finds": len(finds),
        "correct": any(path in answer for path in answers),  # a plain check: the answer names the file
        "answer": " ".join(answer.split())[:160],
    }


def bench() -> None:
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else RUNS
    BENCH.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict]] = {label: [] for label in CLAUDE_VARIANTS}
    for number, (question, answers) in enumerate(TASKS, start=1):
        print(f"\n== task {number}: {question}")
        for run in range(1, runs + 1):  # interleave the variants
            for label in CLAUDE_VARIANTS:
                row = run_claude(label, question, answers, BENCH / f"{label.replace(' ', '_')}_t{number}_r{run}.jsonl")
                rows[label].append(row)
                print(f"{label:9} seconds={row['seconds']:.1f} turns={row['turns']} calls={row['calls']} "
                      f"finds={row['finds']} input={row['input']} output={row['output']} cost=${row['cost']:.4f} "
                      f"jev_input={row['jev_input']} correct={row['correct']}\n  {row['answer']}")

    print("\nvariant    median seconds  median turns  median input tokens  median cost  median Jev tokens  correct")
    for label, done in rows.items():
        print(f"{label:9}  {statistics.median(r['seconds'] for r in done):>14.1f}"
              f"  {statistics.median(r['turns'] for r in done):>12.0f}"
              f"  {statistics.median(r['input'] for r in done):>19.0f}"
              f"  {statistics.median(r['cost'] for r in done):>11.4f}"
              f"  {statistics.median(r['jev_input'] for r in done):>17.0f}"
              f"  {sum(r['correct'] for r in done)}/{len(done)}")


if __name__ == "__main__":
    {"file": search_file, "tree": narrow, "find": find, "agent": compare_agents, "serve": serve, "bench": bench}[sys.argv[1]]()

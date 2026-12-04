"""Chapter 9: Giving Claude Code the Ability to Ask Jev.

    python ch09_jev_ask.py ask free.json 'docs/src/oss/python/integrations/**/*.mdx'  # one question, every file
    grep -rn "api_key" docs/src/oss | python ch09_jev_ask.py ask q.json --lines        # one question, every line
    python ch09_jev_ask.py bench key_table                                             # Claude Code with and without the skill

The tasks are about the LangChain docs. Clone them once, next to this file:

    git clone --depth 1 https://github.com/langchain-ai/docs

Needs TYPESAFE_API_KEY in .env. `bench` also needs Claude Code installed and signed in. For a
LangSmith trace of each `ask`, also set LANGSMITH_TRACING=true and LANGSMITH_API_KEY.
"""

import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from langsmith.utils import ContextThreadPoolExecutor  # a ThreadPoolExecutor that keeps the trace
from typesafe_sdk import Choice, Noul, RetryPolicy, TypeSafeClient

load_dotenv()

MODEL = "jev-latest"
HERE = Path(__file__).resolve().parent
ANSWERS = Path("answers")
PRICE_PER_TOKEN = 42 / 1_000_000_000  # $42 per billion input tokens; output is free

# ---------------------------------------------------------------- asking Jev about many files or lines

MAX_WORKERS = 8  # requests in flight; if you see 429s, lower it
MAX_CHARS = 20_000  # of each file; far below the 32k tokens one question may read
MAX_OPTIONS = 255  # the most options a Choice question accepts
UNSURE_CHOICE = 0.6  # a Choice answer below this is unsure
UNSURE_NOUL = (0.3, 0.7)  # a Noul between these is unsure


def load_question(path: str) -> Noul | Choice:
    """Read {"kind": "noul" | "choice", "question": ..., "options": {name: description}} from a JSON file."""
    spec = json.loads(Path(path).read_text())
    if spec.get("kind") == "noul":
        return Noul(instructions=spec["question"])
    options = spec.get("options") or {}
    if spec.get("kind") != "choice" or not 2 <= len(options) <= MAX_OPTIONS:
        sys.exit(f'{path}: "kind" must be "noul" or "choice", and a choice needs 2 to {MAX_OPTIONS} options')
    return Choice(instructions=spec["question"], criteria=options)


client = TypeSafeClient(api_key=os.environ.get("TYPESAFE_API_KEY"), model=MODEL, retry=RetryPolicy(), timeout=30.0)


@traceable
def ask_one(question: Noul | Choice, item: str, is_file: bool) -> tuple[str, str, float, int]:
    """One item, one request. Returns the item, the answer, its probability and the input tokens."""
    text = Path(item).read_text(errors="replace") if is_file else item
    response = client.system_one(state=text[:MAX_CHARS], questions={"q": question})
    answer = response.answers["q"]
    tokens = response.usage.input_tokens or 0
    if isinstance(question, Noul):
        return item, ("yes" if answer.noul >= 0.5 else "no"), answer.noul, tokens
    name, probability = max(answer.probabilities.items(), key=lambda pair: pair[1])
    return item, name, probability, tokens


@traceable
def ask_all(question: Noul | Choice, items: list[str], is_file: bool) -> list[tuple[str, str, float, int]]:
    with ContextThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(lambda item: ask_one(question, item, is_file), items))


def unsure(question: Noul | Choice, probability: float) -> bool:
    if isinstance(question, Noul):
        return UNSURE_NOUL[0] < probability < UNSURE_NOUL[1]
    return probability < UNSURE_CHOICE


def ask() -> None:
    question_file, *patterns = sys.argv[2:]
    question = load_question(question_file)
    is_file = patterns != ["--lines"]
    if patterns in (["-"], ["--lines"]):  # file paths, or the items themselves, on standard input, one per line
        items = [line.strip().replace("\t", " ") for line in sys.stdin if line.strip()]
    else:
        items = sorted(path for pattern in patterns for path in glob.glob(pattern, recursive=True)
                       if Path(path).is_file())
    if not items:
        sys.exit("nothing to ask about")

    started = time.perf_counter()
    rows = ask_all(question, items, is_file)
    seconds = time.perf_counter() - started
    tokens = sum(row[3] for row in rows)

    ANSWERS.mkdir(exist_ok=True)
    table = ANSWERS / f"{Path(question_file).stem}.tsv"
    table.write_text("".join(f"{item}\t{answer}\t{probability:.2f}\n" for item, answer, probability, _ in rows))
    with (ANSWERS / "questions.jsonl").open("a") as log:  # every question that was asked, for us to read later
        log.write(json.dumps({**json.loads(Path(question_file).read_text()), "items": len(rows), "tokens": tokens}) + "\n")

    print(f"asked about {len(rows)} {'files' if is_file else 'lines'} in {seconds:.1f} s -> {table}")
    print(", ".join(f"{answer}: {count}" for answer, count in Counter(row[1] for row in rows).most_common()))
    doubts = sorted((row for row in rows if unsure(question, row[2])), key=lambda row: row[2])
    print(f"unsure: {len(doubts)}")
    for item, answer, probability, _ in doubts:
        print(f"{item}\t{answer}\t{probability:.2f}")
    print(f"Jev: {len(rows)} calls, {tokens} input tokens, ${tokens * PRICE_PER_TOKEN:.6f}")


# ---------------------------------------------------------------- Claude Code with and without the skill

DOCS = "The LangChain docs are in docs/src, a clone of github.com/langchain-ai/docs. "
TASKS = {
    "key_table": DOCS + "For every integration page, Python and JavaScript, find out whether a reader needs an API key "
                        "or a paid account to follow it. Write the result to pages.tsv, one line per page: the path, "
                        "a tab, and yes or no.",
    "audience": DOCS + "For every page under docs/src/langsmith, decide who the page is for: a developer writing "
                       "application code, someone who works in the LangSmith web UI, or an administrator who deploys "
                       "or runs LangSmith. Write the result to audience.tsv, one line per page: the path, a tab, and "
                       "the reader.",
    "security": DOCS + "Which pages warn the reader about a security risk, such as running generated code, SQL "
                       "or shell commands? List each page with what it warns about.",
}
CLAUDE_VARIANTS = ["plain", "with skill"]
RUNS = 3
BENCH = HERE / "output" / "bench"
TRACE_PLUGIN = os.environ.get("CLAUDE_TRACE_PLUGIN")  # folder of the LangSmith tracing plugin for Claude Code
STAMP = time.strftime("%m%d-%H%M")


def workspace(with_skill: bool) -> Path:
    """A fresh directory with a copy of the docs pages, and for one variant the skill and this script."""
    home = Path(tempfile.mkdtemp(prefix="ch09_"))
    shutil.copytree(HERE / "docs" / "src", home / "docs" / "src",
                    ignore=shutil.ignore_patterns("images", "fonts", "*.png", "*.gif", "*.jpg", "*.mp4"))
    (home / "tmp").mkdir()
    if with_skill:
        shutil.copytree(HERE / ".claude", home / ".claude")
        shutil.copy(__file__, home)
    return home


@traceable
def run_claude(task: str, label: str, log: Path) -> dict:
    """One headless Claude Code run in a fresh workspace. The whole event stream is saved to `log`."""
    home = workspace(label == "with skill")
    command = [
        "claude", "-p", TASKS[task],
        "--output-format", "stream-json", "--verbose",  # one JSON event per line, tool calls included
        "--model", "sonnet",
        "--setting-sources", "project", "--strict-mcp-config",  # nothing from the user's own setup
        "--permission-mode", "dontAsk", "--max-turns", "60",
        "--allowedTools", "Read", "Glob", "Grep", "Write", "Bash", "Skill",
    ]
    env = {**os.environ, "TMPDIR": str(home / "tmp"),  # scratch files stay in the workspace
           "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}  # `python` is this one
    if not TRACE_PLUGIN:
        command.append("--no-session-persistence")  # the tracing plugin needs the saved session
    if TRACE_PLUGIN:  # the plugin sends each Claude Code turn to LangSmith, under this run
        run = get_current_run_tree()
        project = run.session_name  # the LangSmith project `bench` chose for this run
        command += ["--plugin-dir", TRACE_PLUGIN]
        env |= {"TRACE_TO_LANGSMITH": "true", "CC_LANGSMITH_API_KEY": os.environ["LANGSMITH_API_KEY"],
                "CC_LANGSMITH_PROJECT": project, "LANGSMITH_PROJECT": project,  # `ask` traces go to the same project
                "LANGSMITH_TRACING": "true", "CC_LANGSMITH_PARENT_DOTTED_ORDER": run.dotted_order}
    started = time.perf_counter()
    stream = subprocess.run(command, cwd=home, env=env, capture_output=True, text=True, timeout=1800).stdout
    seconds = time.perf_counter() - started
    log.write_text(stream)
    events = [json.loads(line) for line in stream.splitlines() if line.startswith("{")]
    results = [e for e in events if e["type"] == "result"]  # more than one when the run waits for sub-agents
    used = list(results[-1]["modelUsage"].values())  # the totals of the whole run, sub-agents included
    blocks = [b for e in events if e["type"] in ("assistant", "user") for b in e["message"]["content"]
              if isinstance(b, dict)]
    calls = [b for b in blocks if b["type"] == "tool_use"]
    log.with_suffix(".answer.md").write_text(results[-1].get("result") or "")
    for table in home.glob("*.tsv"):  # the table the task asked for
        shutil.copy(table, log.with_suffix(f".{table.name}"))
    if (home / ANSWERS).is_dir():  # the questions Claude Code wrote, and Jev's answers
        shutil.copytree(home / ANSWERS, log.with_suffix(".answers"), dirs_exist_ok=True)
    jev = [(int(n), int(t)) for b in blocks if b["type"] == "tool_result"  # the last line `ask` prints
           for n, t in re.findall(r"Jev: (\d+) calls, (\d+) input tokens", json.dumps(b["content"]))]
    return {
        "seconds": seconds,
        "turns": sum(r["num_turns"] for r in results),
        "input": sum(u["inputTokens"] + u["cacheCreationInputTokens"] + u["cacheReadInputTokens"] for u in used),
        "output": sum(u["outputTokens"] for u in used),
        "cost": results[-1]["total_cost_usd"],
        "reads": sum(1 for b in calls if b["name"] == "Read"),
        "asks": len(jev),
        "jev_calls": sum(n for n, _ in jev),
        "jev_input": sum(t for _, t in jev),
    }


def bench() -> None:
    task = sys.argv[2]
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else RUNS
    bench_dir = HERE / "output" / "traced" if TRACE_PLUGIN else BENCH
    (bench_dir / task).mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict]] = {label: [] for label in CLAUDE_VARIANTS}
    for run in range(1, runs + 1):  # interleave the variants
        for label in CLAUDE_VARIANTS:
            project = f"jev-ch09-{STAMP}-{task}-{label.replace(' ', '_')}"  # one LangSmith project per run
            row = run_claude(task, label, bench_dir / task / f"{label.replace(' ', '_')}_r{run}.jsonl",
                             langsmith_extra={"project_name": project})
            rows[label].append(row)
            print(f"{label:10} seconds={row['seconds']:.1f} turns={row['turns']} reads={row['reads']} "
                  f"input={row['input']} output={row['output']} cost=${row['cost']:.4f} "
                  f"asks={row['asks']} jev_calls={row['jev_calls']} jev_input={row['jev_input']}", flush=True)

    print("\nvariant     median seconds  median turns  median input tokens  median cost  median Jev calls  median Jev tokens")
    for label, done in rows.items():
        print(f"{label:10}  {statistics.median(r['seconds'] for r in done):>14.1f}"
              f"  {statistics.median(r['turns'] for r in done):>12.0f}"
              f"  {statistics.median(r['input'] for r in done):>19.0f}"
              f"  {statistics.median(r['cost'] for r in done):>11.4f}"
              f"  {statistics.median(r['jev_calls'] for r in done):>16.0f}"
              f"  {statistics.median(r['jev_input'] for r in done):>17.0f}")


if __name__ == "__main__":
    {"ask": ask, "bench": bench}[sys.argv[1]]()

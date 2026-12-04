"""Run one Chapter 9 benchmark pair and keep separate agent and Jev HTTP traces."""
import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import ch09_jev_ask as chapter


def ticket_workspace(tickets, with_skill):
    home = Path(tempfile.mkdtemp(prefix="ch09_support_"))
    (home / "tmp").mkdir()
    (home / "tickets").mkdir()
    for number, ticket in enumerate(tickets, 1):
        (home / "tickets" / f"{number:02}.txt").write_text(ticket + "\n")
    if with_skill:
        shutil.copytree(chapter.HERE / ".claude", home / ".claude")
        shutil.copy(chapter.__file__, home)
    return home


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*chapter.TASKS, "support"])
    parser.add_argument("--tickets-csv", type=Path,
                        default=chapter.HERE.parent / "ch07/data/labeled_tickets.csv")
    args = parser.parse_args()
    if args.task == "support":
        with args.tickets_csv.open(newline="") as source:
            tickets = [row["ticket"] for row in csv.DictReader(source)][:12]
        chapter.TASKS["support"] = ("The tickets folder contains this week’s support tickets. "
                                   "What are people having trouble with this week?")
        chapter.workspace = lambda with_skill: ticket_workspace(tickets, with_skill)

    parent = chapter.HERE / "output" / "traced"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=args.task + "_", dir=parent))
    print(f"Saving traces in {output}", flush=True)
    capture_dir = str(chapter.HERE / "trace_capture")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [capture_dir, os.getenv("PYTHONPATH")]))
    api_key = os.environ["TYPESAFE_API_KEY"]
    enable_langsmith = bool(os.getenv("LANGSMITH_API_KEY"))
    for label in chapter.CLAUDE_VARIANTS:
        with_skill = label == "with skill"
        variant = "skill" if with_skill else "plain"
        trace = output / f"{variant}.http.jsonl"
        trace.touch()
        os.environ["CH12_WIRE_LOG"] = str(trace)
        os.environ["LANGSMITH_PROJECT"] = "jev-ch09-" + output.name + "-" + variant
        os.environ["LANGSMITH_TRACING"] = "true" if with_skill and enable_langsmith else "false"
        if with_skill:
            os.environ["TYPESAFE_API_KEY"] = api_key
        else:
            os.environ.pop("TYPESAFE_API_KEY", None)
        log = output / f"{variant}.jsonl"
        metrics = chapter.run_claude(args.task, label, log)
        result = next(event for line in reversed(log.read_text().splitlines())
                      if (event := json.loads(line)).get("type") == "result")
        if result.get("is_error") or result.get("subtype") != "success":
            raise RuntimeError(f"Claude Code did not finish. See {log}.")
        with trace.open() as events:
            attempts = sum(json.loads(line)["event"] == "request" for line in events)
        questions = output / f"{variant}.answers" / "questions.jsonl"
        batches = [json.loads(line) for line in questions.read_text().splitlines()] if questions.exists() else []
        items = sum(batch["items"] for batch in batches)
        tokens = sum(batch["tokens"] for batch in batches)
        if attempts < max(items, metrics["jev_calls"]) or metrics["jev_calls"] > items:
            raise RuntimeError(f"Capture is incomplete. Check {trace} and {log}.")
        metrics.update(prompt=chapter.TASKS[args.task], http_requests=attempts,
                       completed_items=items, jev_input=tokens,
                       combined_estimate=metrics["cost"] + chapter.PRICE_PER_TOKEN * tokens)
        (output / f"{variant}.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"{label}: {metrics['seconds']:.1f} s, {attempts} Jev HTTP requests, "
              f"${metrics['combined_estimate']:.4f} estimated", flush=True)


if __name__ == "__main__":
    main()

"""Read one local system fact with a scripted selector or stock Ollama."""

import argparse
import asyncio
import json
import platform
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from nsa import (
    ActionCandidate,
    ActionChoiceModel,
    CallableBackend,
    GovernedCognitiveRuntime,
    OllamaBackend,
    PersistentCognitionRunner,
    PersistentGoal,
    ToolRegistry,
    ToolSpec,
)

MAX_CYCLES = 1
GOAL_ID = "system-check"
OFFLINE_TASK = "How much disk space is free?"
EXIT_CODES = {"completed": 0, "failed": 1, "denied": 3, "no_result": 4}


def disk_space() -> str:
    return f"Free disk space: {shutil.disk_usage('.').free / 2**30:.1f} GiB"


async def _run(args: argparse.Namespace) -> dict:
    backend = OllamaBackend(args.model) if args.model else CallableBackend(lambda prompt, state: "1")
    disk = ToolSpec("disk_space", "read")
    version = ToolSpec("python_version", "read")
    model = ActionChoiceModel(
        backend,
        {
            "Free disk space": ActionCandidate(payload={}, **disk.to_action_defaults()),
            "Python version": ActionCandidate(payload={}, **version.to_action_defaults()),
        },
    )
    tools = ToolRegistry((disk, version))
    checkpoint = None
    path = args.resume or args.save
    if args.resume is not None:
        if not path.is_file() or path.is_symlink():
            raise ValueError("--resume requires a regular checkpoint file")
        runtime, checkpoint = GovernedCognitiveRuntime.restore_local(path, model, tools=tools)
        goal = checkpoint.goal
        if goal.goal_id != GOAL_ID:
            raise ValueError("expected a system-check goal")
        if not args.model and goal.objective != OFFLINE_TASK:
            raise ValueError("resuming a custom task requires --model")
        if checkpoint.status != "budget_exhausted":
            raise ValueError(f"cannot resume a {checkpoint.status} goal")
    else:
        if path is not None and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"refusing to overwrite {path}")
        runtime = GovernedCognitiveRuntime.local(model, tools=tools)
        goal = PersistentGoal(GOAL_ID, args.task or OFFLINE_TASK)
    audit_start = len(runtime.monitor.audit.entries)
    runtime.monitor.register_tool(disk.name, disk_space)
    runtime.monitor.register_tool(version.name, lambda: f"Python version: {platform.python_version()}")
    if not args.deny:
        for tool in (disk, version):
            runtime.monitor.allow_tool("local", tool.name)

    runner = PersistentCognitionRunner(
        runtime,
        goal,
        checkpoint=checkpoint,
        checkpoint_writer=runtime.checkpoint_writer(path) if path is not None else None,
        is_complete=lambda state, step: step.action_executed and isinstance(step.action_result, str),
        max_consecutive_errors=1,
    )
    result = await runner.run(max_cycles=MAX_CYCLES)
    authorizations = [
        {"target": entry.data["target"], "allowed": entry.data["allowed"]}
        for entry in runtime.monitor.audit.entries[audit_start:]
        if entry.kind == "access" and entry.data["operation"] == "authorize"
    ]
    observed = None
    if result.status == "failed":
        outcome = "failed"
    elif result.status == "completed" and result.last_step is not None:
        outcome = "completed"
        observed = result.last_step.action_result
    elif any(not entry["allowed"] for entry in authorizations):
        outcome = "denied"
    else:
        outcome = "no_result"
    return {
        "outcome": outcome,
        "max_cycles": MAX_CYCLES,
        "cycles_run": result.cycles_run,
        "result": observed,
        "authorizations": authorizations,
        "error": result.checkpoint.last_error if outcome == "failed" else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", help="Ollama model; omit for a scripted disk-space check")
    parser.add_argument("--task", help="Question for the selected local model")
    parser.add_argument("--deny", action="store_true", help="Withhold both tool grants")
    parser.add_argument("--json", action="store_true", help="Print one JSON outcome")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--save", type=Path, metavar="PATH",
                         help="Create a new checkpoint in trusted single-writer storage")
    storage.add_argument("--resume", type=Path, metavar="PATH",
                         help="Resume and update a trusted single-writer checkpoint")
    args = parser.parse_args(argv)
    if args.model is not None and not args.model.strip():
        parser.error("--model must not be blank")
    if args.resume is not None and args.task is not None:
        parser.error("--resume cannot override the saved task")
    if args.task is not None and not args.model:
        parser.error("--task requires --model; the offline example always selects disk space")

    try:
        report = asyncio.run(_run(args))
    except (OSError, ValueError, RuntimeError) as exc:
        report = {
            "outcome": "failed", "max_cycles": MAX_CYCLES, "cycles_run": 0,
            "result": None, "authorizations": [], "error": f"{type(exc).__name__}: {exc}",
        }
    outcome = report["outcome"]
    if args.json:
        print(json.dumps(report))
    else:
        if outcome == "failed":
            print(report["error"], file=sys.stderr)
        elif outcome == "completed":
            print(report["result"])
        else:
            print("No result: tool denied, unavailable, or no valid selection.")
        for entry in report["authorizations"]:
            print(f"Authorization: {entry['target']} allowed={entry['allowed']}")
    return EXIT_CODES[outcome]


if __name__ == "__main__":
    raise SystemExit(main())
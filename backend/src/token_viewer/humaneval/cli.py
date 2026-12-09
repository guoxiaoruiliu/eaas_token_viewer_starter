"""Terminal commands for HumanEval generation, grading and exchange."""

import argparse
import json
import sys
from pathlib import Path
from typing import Final

from token_viewer.humaneval.data import DatasetError
from token_viewer.humaneval.exchange import ExchangeError, export_run, import_run
from token_viewer.humaneval.generate import GenerationError, generate_experiment
from token_viewer.humaneval.grade import GradeError, grade_run
from token_viewer.humaneval.import_shared import (
    ImportError as SharedImportError,
)
from token_viewer.humaneval.import_shared import (
    import_sample_run,
    import_shared_run,
)
from token_viewer.humaneval.provider import ProviderError
from token_viewer.humaneval.runner import RunnerError
from token_viewer.humaneval.store import RunHandle, StoreError
from token_viewer.humaneval.vocabulary import Oracle

_BACKEND_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_RUNS_ROOT: Final[Path] = _BACKEND_ROOT / "runs"


class CliError(Exception):
    """A terminal command could not complete its requested operation."""


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-oriented command line."""
    parser = argparse.ArgumentParser(prog="humaneval")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate or resume a run")
    generate.add_argument("experiment", help="the registry.toml experiment name")
    generate.add_argument("--task", action="append", dest="task_ids")
    generate.add_argument("--limit", type=int)
    generate.add_argument("--repeat", action="store_true")

    commands.add_parser("import-shared", help="import the pinned GPT-4 archive")
    sample_import = commands.add_parser(
        "import-sample", help="import another pinned EvalPlus sample run"
    )
    sample_import.add_argument("name")
    import_command = commands.add_parser("import", help="import an exchange folder")
    import_command.add_argument("folder", type=Path)

    grade = commands.add_parser("grade", help="grade a stored run")
    grade.add_argument("run_id")
    grade.add_argument(
        "--oracle",
        choices=("base", "plus", "both"),
        default="both",
    )
    grade.add_argument("--task", action="append", dest="task_ids")
    grade.add_argument("--timeout", type=float, default=30.0)

    export = commands.add_parser("export", help="write an audited exchange folder")
    export.add_argument("run_id")
    export.add_argument("--to", type=Path)
    commands.add_parser("status", help="list stored HumanEval runs")
    return parser


def main() -> int:
    """Parse and run one HumanEval terminal command."""
    parser: argparse.ArgumentParser = build_parser()
    arguments: argparse.Namespace = parser.parse_args()
    try:
        return _dispatch(arguments)
    except (
        CliError,
        DatasetError,
        ExchangeError,
        GenerationError,
        GradeError,
        ProviderError,
        RunnerError,
        SharedImportError,
        StoreError,
    ) as error:
        print(f"humaneval: {error}", file=sys.stderr)
        return 1


def _dispatch(arguments: argparse.Namespace) -> int:
    if arguments.command == "generate":
        generation_summary = generate_experiment(
            arguments.experiment,
            _BACKEND_ROOT,
            arguments.task_ids,
            limit=arguments.limit,
            repeat=arguments.repeat,
        )
        print(
            f"run {generation_summary.run.run_id}: "
            f"requested {generation_summary.requested}, "
            f"written {generation_summary.written}, "
            f"reused {generation_summary.reused}"
        )
        if generation_summary.rate_limited:
            print(
                "Stopped after HTTP 429; "
                f"Retry-After: {generation_summary.retry_after or 'not supplied'}",
                file=sys.stderr,
            )
            return 1
        return 0
    if arguments.command == "import-shared":
        run: RunHandle = import_shared_run(_BACKEND_ROOT)
        print(f"imported shared GPT-4 run {run.run_id}")
        return 0
    if arguments.command == "import-sample":
        run = import_sample_run(arguments.name, _BACKEND_ROOT)
        print(f"imported EvalPlus sample run {run.run_id}")
        return 0
    if arguments.command == "import":
        run = import_run(_BACKEND_ROOT, arguments.folder)
        print(f"imported exchange run {run.run_id}")
        return 0
    if arguments.command == "grade":
        run = _find_run(arguments.run_id)
        oracles: tuple[Oracle, ...] = (
            ("base", "plus") if arguments.oracle == "both" else (arguments.oracle,)
        )
        grade_summaries = grade_run(
            _BACKEND_ROOT,
            run,
            task_ids=arguments.task_ids,
            oracles=oracles,
            timeout_seconds=arguments.timeout,
        )
        for summary in grade_summaries:
            print(
                f"{summary.oracle}: {summary.passed} passed, "
                f"{summary.failed} failed, {summary.excluded} excluded, "
                f"{summary.not_graded} not graded; "
                f"{summary.tests_run} tests run, {summary.cached} cached"
            )
        return 0
    if arguments.command == "export":
        run = _find_run(arguments.run_id)
        destination: Path = (
            arguments.to
            if arguments.to is not None
            else _BACKEND_ROOT / "exports" / run.run_id
        )
        exported: Path = export_run(_BACKEND_ROOT, run, destination)
        print(f"audited export written to {exported}")
        return 0
    if arguments.command == "status":
        _show_status()
        return 0
    raise CliError(f"Unknown command {arguments.command!r}.")


def _find_run(run_id: str) -> RunHandle:
    """Resolve a local run id without trusting fields from user input as paths."""
    if not _RUNS_ROOT.exists():
        raise CliError("No runs are stored yet.")
    for path in _RUNS_ROOT.glob("*/*/run.json"):
        manifest: dict[str, object] = _read_object(path)
        if manifest.get("run_id") != run_id:
            continue
        generation: object = manifest.get("generation_identity")
        if not isinstance(generation, dict):
            raise StoreError(f"{path} has no generation identity.")
        digest: object = generation.get("hash")
        if not isinstance(digest, str):
            raise StoreError(f"{path} has no generation hash.")
        return RunHandle(path.parent, run_id, digest)
    raise CliError(f"No stored run has id {run_id!r}.")


def _show_status() -> None:
    if not _RUNS_ROOT.exists():
        print("No runs are stored yet.")
        return
    found: bool = False
    for path in sorted(_RUNS_ROOT.glob("*/*/run.json")):
        manifest: dict[str, object] = _read_object(path)
        tasks: object = manifest.get("tasks")
        if not isinstance(tasks, dict):
            raise StoreError(f"{path} has no task counts.")
        counts: object = tasks.get("status")
        if not isinstance(counts, dict):
            raise StoreError(f"{path} has no status counts.")
        found = True
        print(
            f"{manifest.get('run_id')} | {manifest.get('source')} | "
            f"{tasks.get('answered')}/{tasks.get('total')} answered | "
            f"missing {counts.get('missing')}, error {counts.get('error')}"
        )
    if not found:
        print("No runs are stored yet.")


def _read_object(path: Path) -> dict[str, object]:
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StoreError(f"Could not read {path}: {error}") from error
    if not isinstance(value, dict):
        raise StoreError(f"{path} must contain a JSON object.")
    return value


if __name__ == "__main__":
    raise SystemExit(main())

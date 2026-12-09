"""Exchange exports are audited and imports are verifiable and idempotent."""

import json
from pathlib import Path

import pytest

from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.exchange import ExchangeError, export_run, import_run
from token_viewer.humaneval.generate import generate_echo
from token_viewer.humaneval.grade import grade_run
from token_viewer.humaneval.store import RunStore

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def test_exchange_round_trip_keeps_answer_and_cached_verdicts(
    tmp_path: Path,
) -> None:
    source_runs: Path = tmp_path / "source-runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=source_runs, limit=1)
    grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=source_runs,
        task_ids=["HumanEval/0"],
    )
    export_path: Path = tmp_path / "exchange"

    export_run(BACKEND_ROOT, generated.run, export_path, runs_root=source_runs)
    imported = import_run(
        BACKEND_ROOT, export_path, runs_root=tmp_path / "imported-runs"
    )
    imported_again = import_run(
        BACKEND_ROOT, export_path, runs_root=tmp_path / "imported-runs"
    )

    assert imported.run_id == imported_again.run_id
    with (export_path / "answers.jsonl").open(encoding="utf-8") as file:
        answer = json.loads(file.readline())
    assert answer["task_id"] == "HumanEval/0"
    verdict_files = list((export_path / "verdicts").glob("*/verdicts.jsonl"))
    assert len(verdict_files) == 2
    with verdict_files[0].open(encoding="utf-8") as file:
        verdict = json.loads(file.readline())
    assert verdict["task_id"] == "HumanEval/0"

    tasks = load_tasks(BACKEND_ROOT)
    store = RunStore(tmp_path / "imported-runs", [task.task_id for task in tasks])
    assert len(store.read_answers(imported)) == 1
    assert store.read_run(imported)["source"] == "imported"


def test_export_refuses_possible_credentials_and_keeps_destination_absent(
    tmp_path: Path,
) -> None:
    runs_root: Path = tmp_path / "runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    tasks = load_tasks(BACKEND_ROOT)
    store = RunStore(runs_root, [task.task_id for task in tasks])
    answer = store.read_answer(generated.run, "HumanEval/0")
    assert answer is not None
    answer["final"] = {"status": "error", "content": "nvapi-12345678901234567890"}
    store.save_answer(generated.run, answer)
    destination: Path = tmp_path / "blocked-export"

    with pytest.raises(ExchangeError, match="possible credentials"):
        export_run(
            BACKEND_ROOT,
            generated.run,
            destination,
            runs_root=runs_root,
        )

    assert not destination.exists()


def test_import_rejects_an_invalid_generation_identity(tmp_path: Path) -> None:
    folder: Path = tmp_path / "exchange"
    folder.mkdir()
    (folder / "run.json").write_text(
        json.dumps(
            {
                "format": "eaas-humaneval-run",
                "version": 1,
                "run_id": "source-run",
                "source": "generated",
                "generation_identity": {
                    "hash": "0" * 64,
                    "short": "0" * 12,
                    "fields": {"route": "echo"},
                },
                "dataset": {},
                "provenance": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ExchangeError, match="identity hash"):
        import_run(BACKEND_ROOT, folder, runs_root=tmp_path / "runs")

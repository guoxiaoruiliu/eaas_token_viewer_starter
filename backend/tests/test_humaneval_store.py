"""The store resumes by identity and commits each answer atomically."""

from pathlib import Path

from token_viewer.humaneval.store import RunStore, canonical_hash


def answer(task_id: str, status: str) -> dict[str, object]:
    """Return a minimal exchange-format answer record."""
    return {"task_id": task_id, "final": {"status": status}}


def test_identity_is_canonical_and_changes_with_input() -> None:
    assert canonical_hash({"route": "echo", "model": "reference"}) == canonical_hash(
        {"model": "reference", "route": "echo"}
    )
    assert canonical_hash({"route": "echo"}) != canonical_hash({"route": "other"})


def test_partial_run_resumes_and_counts_reconcile_after_a_crash(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "runs", ["HumanEval/0", "HumanEval/1"])
    fields: dict[str, object] = {"route": "echo"}
    dataset: dict[str, object] = {"name": "HumanEval+"}
    provenance: dict[str, object] = {"model": "reference"}
    run = store.open_or_create(fields, dataset, provenance)
    store.save_answer(run, answer("HumanEval/0", "ok"))

    resumed = store.open_or_create(fields, dataset, provenance)
    manifest = store.read_run(resumed)

    assert resumed.run_id == run.run_id
    tasks: object = manifest["tasks"]
    assert isinstance(tasks, dict)
    assert tasks["total"] == 2
    assert tasks["answered"] == 1
    assert tasks["status"] == {
        "ok": 1,
        "length": 0,
        "empty": 0,
        "error": 0,
        "missing": 1,
    }
    assert store.read_answer(resumed, "HumanEval/0") == answer("HumanEval/0", "ok")
    assert store.read_answer(resumed, "HumanEval/1") is None


def test_completed_run_is_reused_and_repeat_creates_a_new_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs", ["HumanEval/0"])
    arguments: dict[str, object] = {"route": "echo"}
    run = store.open_or_create(arguments, {}, {})
    store.save_answer(run, answer("HumanEval/0", "ok"))

    reused = store.open_or_create(arguments, {}, {})
    repeated = store.open_or_create(arguments, {}, {}, repeat=True)

    assert reused.run_id == run.run_id
    assert repeated.run_id != run.run_id


def test_replacing_same_task_does_not_duplicate_it(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs", ["HumanEval/0"])
    run = store.open_or_create({"route": "echo"}, {}, {})

    store.save_answer(run, answer("HumanEval/0", "error"))
    store.save_answer(run, answer("HumanEval/0", "ok"))

    assert len(store.read_answers(run)) == 1
    tasks: object = store.read_run(run)["tasks"]
    assert isinstance(tasks, dict)
    assert tasks["answered"] == 1

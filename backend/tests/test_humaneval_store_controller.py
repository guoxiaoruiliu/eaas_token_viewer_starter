"""The store-backed controller presents persisted answers and verdicts."""

import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import pytest

from token_viewer.humaneval.controller import CommandError
from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.generate import GenerationSummary, generate_echo
from token_viewer.humaneval.grade import grade_run
from token_viewer.humaneval.store import RunStore
from token_viewer.humaneval.store_controller import StoreComparisonController

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def test_controller_loads_real_runs_and_task_details(tmp_path: Path) -> None:
    runs_root: Path = tmp_path / "runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/0"],
    )
    controller = StoreComparisonController(BACKEND_ROOT, runs_root)

    view = controller.view_model()
    detail = controller.select_task("HumanEval/0")

    assert len(view.tasks) == 164
    assert view.left.experiment == view.right.experiment
    assert view.left.scores[0].passed == 1
    assert view.left.scores[0].denominator == 1
    assert detail.task is not None
    assert detail.task.left.input is not None
    assert detail.task.left.input.messages[0].role == "user"
    assert detail.task.left.output is not None
    assert detail.task.left.output.code is not None
    assert detail.task.left.verdicts[0].status == "passed"


def test_controller_rejects_unknown_experiment_and_task(tmp_path: Path) -> None:
    controller = StoreComparisonController(BACKEND_ROOT, tmp_path / "empty-runs")

    with pytest.raises(CommandError, match="No experiment"):
        controller.select_experiment("left", "missing")
    with pytest.raises(CommandError, match="Unknown HumanEval"):
        controller.select_task("HumanEval/999")


def test_check_without_hugging_face_declaration_reports_that_no_lookup_was_made(
    tmp_path: Path,
) -> None:
    runs_root: Path = tmp_path / "runs"
    generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    controller = StoreComparisonController(BACKEND_ROOT, runs_root)

    view = controller.check("left")

    assert view.left.provenance is not None
    result = view.left.provenance.check
    assert result is not None
    assert result.current_commit is None
    assert result.weights_same is None
    assert result.run_state == "partial"
    assert "no remote lookup was made" in result.note


@pytest.mark.parametrize(
    ("current_commit", "expected_weights_same"),
    [("declared-sha", True), ("different-sha", None)],
)
def test_check_resolves_public_repository_head_without_downloading_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    current_commit: str,
    expected_weights_same: bool | None,
) -> None:
    runs_root: Path = tmp_path / "runs"
    generated: GenerationSummary = generate_echo(
        BACKEND_ROOT, runs_root=runs_root, limit=1
    )
    store = RunStore(
        runs_root, tuple(task.task_id for task in load_tasks(BACKEND_ROOT))
    )
    manifest = store.read_run(generated.run)
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    declared = provenance["declared"]
    assert isinstance(declared, dict)
    declared["repo"] = "example/model"
    declared["revision"] = "declared-sha"
    store.update_provenance(generated.run, provenance)

    def fake_urlopen(request: Request, timeout: float) -> BytesIO:
        assert request.full_url == "https://huggingface.co/api/models/example/model"
        assert timeout == 10
        return BytesIO(json.dumps({"sha": current_commit}).encode("utf-8"))

    monkeypatch.setattr("token_viewer.humaneval.store_controller.urlopen", fake_urlopen)
    controller = StoreComparisonController(BACKEND_ROOT, runs_root)

    view = controller.check("left")

    assert view.left.provenance is not None
    result = view.left.provenance.check
    assert result is not None
    assert result.declared_revision == "declared-sha"
    assert result.current_commit == current_commit
    assert result.weights_same is expected_weights_same
    assert result.run_state == "partial"
    assert result.command == "uv run humaneval generate echo"
    if expected_weights_same is None:
        assert "Weight-file hashes were not downloaded or compared" in result.note

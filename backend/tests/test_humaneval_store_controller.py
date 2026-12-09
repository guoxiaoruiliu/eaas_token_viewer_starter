"""The store-backed controller presents persisted answers and verdicts."""

from pathlib import Path

import pytest

from token_viewer.humaneval.controller import CommandError
from token_viewer.humaneval.generate import generate_echo
from token_viewer.humaneval.grade import grade_run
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


def test_check_refuses_an_unimplemented_optional_menu_item(
    tmp_path: Path,
) -> None:
    controller = StoreComparisonController(BACKEND_ROOT, tmp_path / "empty-runs")

    with pytest.raises(CommandError, match="not implemented"):
        controller.check("left")

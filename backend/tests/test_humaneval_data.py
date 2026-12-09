"""The verified task loader joins the two pinned oracle datasets."""

from pathlib import Path

import pytest

from token_viewer.humaneval.data import DatasetError, load_tasks


def test_loads_all_pinned_tasks_with_base_and_plus_tests() -> None:
    tasks = load_tasks()

    assert len(tasks) == 164
    assert tasks[0].task_id == "HumanEval/0"
    assert tasks[0].base_test != tasks[0].plus_test
    assert len(tasks[0].prompt_sha256) == 64


def test_refuses_a_dataset_root_without_the_pinned_manifest(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match=r"sources\.toml"):
        load_tasks(tmp_path)

"""Importing the shared archive reads only expected, pinned archive members."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.import_shared import (
    ImportError,
    _read_archive,
    import_sample_run,
)
from token_viewer.humaneval.store import RunStore

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def make_archive(path: Path, members: dict[str, str]) -> bytes:
    """Write a small zip fixture and return its exact bytes."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path.read_bytes()


def test_reads_expected_answers_and_parses_args_as_text(tmp_path: Path) -> None:
    members: dict[str, str] = {
        "gpt-4_temp_0.0/args.txt": (
            "Namespace(model='gpt-4', temperature=0.0, dataset='humaneval', "
            "n_samples=1, greedy=True)"
        ),
        "gpt-4_temp_0.0/HumanEval_0/0.py": "def f():\n    return 1\n",
        "gpt-4_temp_0.0/HumanEval_1/0.py": "def g():\n    return 2\n",
    }
    archive_path: Path = tmp_path / "source.zip"
    raw: bytes = make_archive(archive_path, members)

    info = _read_archive(
        archive_path,
        "gpt-4_temp_0.0",
        ["HumanEval/0", "HumanEval/1"],
        expected_bytes=len(raw),
        expected_hash=hashlib.sha256(raw).hexdigest(),
    )

    assert info.model == "gpt-4"
    assert info.dataset == "humaneval"
    assert info.temperature == 0.0
    assert info.answers["HumanEval/1"] == "def g():\n    return 2\n"


def test_refuses_unpinned_archive_contents(tmp_path: Path) -> None:
    archive_path: Path = tmp_path / "source.zip"
    raw: bytes = make_archive(archive_path, {"unrelated.txt": "not a run"})

    with pytest.raises(ImportError, match="SHA-256"):
        _read_archive(
            archive_path,
            "gpt-4_temp_0.0",
            ["HumanEval/0"],
            expected_bytes=len(raw),
            expected_hash="0" * 64,
        )


def test_refuses_archives_missing_a_task_answer(tmp_path: Path) -> None:
    members: dict[str, str] = {
        "gpt-4_temp_0.0/args.txt": (
            "Namespace(model='gpt-4', temperature=0.0, dataset='humaneval', "
            "n_samples=1, greedy=True)"
        ),
    }
    archive_path: Path = tmp_path / "source.zip"
    raw: bytes = make_archive(archive_path, members)

    with pytest.raises(ImportError, match="HumanEval_0"):
        _read_archive(
            archive_path,
            "gpt-4_temp_0.0",
            ["HumanEval/0"],
            expected_bytes=len(raw),
            expected_hash=hashlib.sha256(raw).hexdigest(),
        )


def test_imports_pinned_nested_sample_run_idempotently(tmp_path: Path) -> None:
    tasks = load_tasks(BACKEND_ROOT)
    runs_root: Path = tmp_path / "runs"

    first = import_sample_run(
        "mistral-7b_temp_0.0",
        BACKEND_ROOT,
        runs_root=runs_root,
    )
    second = import_sample_run(
        "mistral-7b_temp_0.0",
        BACKEND_ROOT,
        runs_root=runs_root,
    )
    store = RunStore(runs_root, [task.task_id for task in tasks])
    manifest = store.read_run(first)
    identity = manifest["generation_identity"]
    assert isinstance(identity, dict)
    fields = identity["fields"]
    assert isinstance(fields, dict)
    assert fields["model"] == "mistral-7b"
    assert first.run_id == second.run_id
    assert len(store.read_answers(first)) == 164

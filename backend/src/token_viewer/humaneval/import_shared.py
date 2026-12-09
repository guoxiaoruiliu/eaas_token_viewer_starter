"""Import EvalPlus's pinned shared GPT-4 run into the local run store."""

import hashlib
import re
import tomllib
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Final

from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.store import RunHandle, RunStore

_TASK_ID: Final[re.Pattern[str]] = re.compile(r"^HumanEval/(\d+)$")
_STRING_ARG: Final[re.Pattern[str]] = re.compile(
    r"""(?:\(|,)\s*{key}\s*=\s*(['"])(?P<value>.*?)\1"""
)
_NUMBER_ARG: Final[re.Pattern[str]] = re.compile(
    r"(?:\(|,)\s*{key}\s*=\s*(?P<value>-?(?:\d+(?:\.\d*)?|\.\d+))"
)


class ImportError(Exception):
    """The pinned shared run is missing, invalid or inconsistent."""


@dataclass(frozen=True)
class ArchiveInfo:
    """Verified archive answers and the plain-text experiment arguments."""

    sha256: str
    answers: Mapping[str, str]
    model: str
    dataset: str
    temperature: float


def import_shared_run(backend_root: Path | None = None) -> RunHandle:
    """Verify and import the pinned GPT-4 archive, resuming an interrupted import."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    try:
        manifest: dict[str, object] = tomllib.loads(
            (root / "sources.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ImportError(f"Could not read sources.toml: {error}") from error

    shared: dict[str, object] = _required_table(manifest, "shared_run")
    root_name: str = _required_string(shared, "name")
    archive_name: str = _required_string(shared, "file")
    archive_bytes: int = _required_int(shared, "bytes")
    archive_hash: str = _required_string(shared, "sha256")
    archive_path: Path = root / "downloads" / archive_name

    tasks: tuple[Task, ...] = load_tasks(root)
    task_ids: tuple[str, ...] = tuple(task.task_id for task in tasks)
    info: ArchiveInfo = _read_archive(
        archive_path,
        root_name,
        task_ids,
        expected_bytes=archive_bytes,
        expected_hash=archive_hash,
    )

    dataset: dict[str, object] = _dataset_metadata(manifest)
    return _store_archive_run(root, root_name, task_ids, info, dataset)


def import_sample_run(
    name: str,
    backend_root: Path | None = None,
    *,
    runs_root: Path | None = None,
) -> RunHandle:
    """Verify and import one additional sample archive pinned in sources.toml."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    try:
        manifest: dict[str, object] = tomllib.loads(
            (root / "sources.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ImportError(f"Could not read sources.toml: {error}") from error
    entries: object = manifest.get("more_runs")
    if not isinstance(entries, list):
        raise ImportError("sources.toml has no more_runs list.")
    description: dict[str, object] | None = next(
        (
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("name") == name
        ),
        None,
    )
    if description is None:
        raise ImportError(f"sources.toml has no sample run {name!r}.")
    archive_name: str = _required_string(description, "file")
    archive_path: Path = root / "downloads" / archive_name
    tasks: tuple[Task, ...] = load_tasks(root)
    task_ids: tuple[str, ...] = tuple(task.task_id for task in tasks)
    info: ArchiveInfo = _read_archive(
        archive_path,
        name,
        task_ids,
        expected_bytes=_required_int(description, "bytes"),
        expected_hash=_required_string(description, "sha256"),
        expected_model=None,
    )
    dataset: dict[str, object] = _dataset_metadata(manifest)
    return _store_archive_run(root, name, task_ids, info, dataset, runs_root=runs_root)


def _dataset_metadata(manifest: Mapping[str, object]) -> dict[str, object]:
    humaneval: dict[str, object] = _required_table(manifest, "humanevalplus")
    files: object = humaneval.get("files")
    if not isinstance(files, list):
        raise ImportError("sources.toml has no HumanEval+ files list.")
    source: dict[str, object] | None = next(
        (
            entry
            for entry in files
            if isinstance(entry, dict) and entry.get("file") == "HumanEvalPlus.jsonl.gz"
        ),
        None,
    )
    if source is None:
        raise ImportError("sources.toml does not pin HumanEvalPlus.jsonl.gz.")
    return {
        "name": "HumanEval+",
        "release": _required_string(humaneval, "release"),
        "file": "HumanEvalPlus.jsonl.gz",
        "sha256": _required_string(source, "sha256"),
    }


def _store_archive_run(
    root: Path,
    root_name: str,
    task_ids: Sequence[str],
    info: ArchiveInfo,
    dataset: Mapping[str, object],
    *,
    runs_root: Path | None = None,
) -> RunHandle:
    identity_fields: dict[str, object] = {
        "route": "shared_archive",
        "model": info.model,
        "dataset": info.dataset,
        "temperature": info.temperature,
        "greedy": True,
        "samples": 1,
        "archive_sha256": info.sha256,
    }
    provenance: dict[str, object] = {
        "declared": {
            "archive": root_name,
            "model": info.model,
            "dataset": info.dataset,
            "temperature": info.temperature,
            "greedy": True,
            "samples": 1,
            "sampling": {"temperature": info.temperature},
            "not_sent": None,
        },
        "measured": {"reported": [], "mixed": False},
    }
    store = RunStore(root / "runs" if runs_root is None else runs_root, task_ids)
    run: RunHandle = store.open_or_create(
        identity_fields, dataset, provenance, source="imported"
    )
    for task_id in task_ids:
        if store.read_answer(run, task_id) is not None:
            continue
        content: str = info.answers[task_id]
        status: str = "ok" if content.strip() else "empty"
        store.save_answer(
            run,
            {
                "task_id": task_id,
                "prompt_sha256": None,
                "request": None,
                "attempts": [],
                "final": {
                    "status": status,
                    "content": content,
                    "reasoning": None,
                    "reasoning_field": None,
                    "finish_reason": None,
                    "usage": None,
                    "reported_model": None,
                    "reported_provider": None,
                },
            },
        )
    return run


def _read_archive(
    path: Path,
    root_name: str,
    task_ids: Sequence[str],
    *,
    expected_bytes: int,
    expected_hash: str,
    expected_model: str | None = "gpt-4",
) -> ArchiveInfo:
    """Verify a pinned zip and read only its expected members."""
    try:
        archive_data: bytes = path.read_bytes()
    except OSError as error:
        raise ImportError(f"Could not read {path}: {error}") from error
    actual_hash: str = hashlib.sha256(archive_data).hexdigest()
    if len(archive_data) != expected_bytes or actual_hash != expected_hash:
        raise ImportError(f"{path.name} failed its pinned size or SHA-256 check.")

    try:
        with zipfile.ZipFile(BytesIO(archive_data)) as archive:
            names: list[str] = archive.namelist()
            args_names: list[str] = [
                member
                for member in names
                if member == f"{root_name}/args.txt"
                or member.endswith(f"/{root_name}/args.txt")
            ]
            if len(args_names) != 1:
                raise ImportError(
                    f"The archive must contain exactly one args.txt for {root_name}."
                )
            args_name: str = args_names[0]
            run_prefix: str = args_name[: -len("args.txt")]
            args_text: str = archive.read(args_name).decode("utf-8")
            model: str = _string_arg(args_text, "model")
            dataset: str = _string_arg(args_text, "dataset")
            temperature: float = _number_arg(args_text, "temperature")
            if (
                (expected_model is not None and model != expected_model)
                or dataset != "humaneval"
                or _number_arg(args_text, "n_samples") != 1
                or not re.search(r"(?:\(|,)\s*greedy\s*=\s*True(?:[,)]|$)", args_text)
            ):
                message: str = "The archive args do not describe the pinned run."
                raise ImportError(message)

            answers: dict[str, str] = {}
            for task_id in task_ids:
                match = _TASK_ID.fullmatch(task_id)
                if match is None:
                    raise ImportError(f"Invalid HumanEval task ID {task_id!r}.")
                member: str = f"{run_prefix}HumanEval_{match.group(1)}/0.py"
                if names.count(member) != 1:
                    raise ImportError(f"The archive must contain exactly one {member}.")
                answers[task_id] = archive.read(member).decode("utf-8")
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile, KeyError) as error:
        raise ImportError(f"Could not parse {path.name}: {error}") from error
    return ArchiveInfo(actual_hash, answers, model, dataset, temperature)


def _string_arg(arguments: str, key: str) -> str:
    pattern_text: str = _STRING_ARG.pattern.format(key=re.escape(key))
    pattern: re.Pattern[str] = re.compile(pattern_text)
    match = pattern.search(arguments)
    if match is None:
        raise ImportError(f"The archive args have no string {key!r}.")
    return match["value"]


def _number_arg(arguments: str, key: str) -> float:
    pattern_text: str = _NUMBER_ARG.pattern.format(key=re.escape(key))
    pattern: re.Pattern[str] = re.compile(pattern_text)
    match = pattern.search(arguments)
    if match is None:
        raise ImportError(f"The archive args have no numeric {key!r}.")
    return float(match["value"])


def _required_table(manifest: Mapping[str, object], key: str) -> dict[str, object]:
    value: object = manifest.get(key)
    if not isinstance(value, dict):
        raise ImportError(f"sources.toml has no {key} table.")
    return value


def _required_string(table: Mapping[str, object], key: str) -> str:
    value: object = table.get(key)
    if not isinstance(value, str):
        raise ImportError(f"sources.toml has no string {key!r}.")
    return value


def _required_int(table: Mapping[str, object], key: str) -> int:
    value: object = table.get(key)
    if type(value) is not int:
        raise ImportError(f"sources.toml has no integer {key!r}.")
    return value

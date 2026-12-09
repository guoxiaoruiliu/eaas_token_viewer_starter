"""Translate local runs to and from the assignment's version-1 exchange format."""

import json
import re
import shutil
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.store import (
    RunHandle,
    RunStore,
    canonical_hash,
)

_FORMAT: Final[str] = "eaas-humaneval-run"
_VERSION: Final[int] = 1
_SENSITIVE_KEY: Final[frozenset[str]] = frozenset(
    {"authorization", "api_key", "api-key", "apikey", "access_token", "password"}
)
_SECRET: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:nvapi-[A-Za-z0-9_-]{16,}|sk-(?:or-v1-)?[A-Za-z0-9_-]{20,})"
)
_LOCAL_PATH: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:[A-Z]:\\(?:Users|Documents and Settings)\\[^\\\s]+"
    r"|/(?:home|Users)/[^/\s]+)"
)
_TASK_ID: Final[re.Pattern[str]] = re.compile(r"^HumanEval/\d+$")


class ExchangeError(Exception):
    """A run is not safe or valid for exchange."""


def export_run(
    backend_root: Path,
    run: RunHandle,
    destination: Path,
    *,
    runs_root: Path | None = None,
) -> Path:
    """Write an audited run folder without overwriting an existing export."""
    root: Path = backend_root.resolve()
    tasks: tuple[Task, ...] = load_tasks(root)
    store = RunStore(
        root / "runs" if runs_root is None else runs_root,
        [task.task_id for task in tasks],
    )
    manifest: dict[str, object] = store.read_run(run)
    answers: dict[str, dict[str, object]] = store.read_answers(run)
    verdict_sets: list[tuple[str, dict[str, object], dict[str, dict[str, object]]]] = []
    verdict_root: Path = run.path / "verdicts"
    if verdict_root.exists():
        for directory in sorted(verdict_root.iterdir()):
            metadata_path: Path = directory / "verdict.json"
            if not metadata_path.is_file():
                continue
            metadata: dict[str, object] = _read_object(metadata_path)
            fields: object = metadata.get("fields")
            if not isinstance(fields, dict):
                raise ExchangeError(f"{metadata_path} has no identity fields.")
            records: dict[str, dict[str, object]] = store.read_verdicts(run, fields)
            verdict_sets.append((directory.name, metadata, records))
    payload: dict[str, object] = {
        "run": manifest,
        "answers": list(answers.values()),
        "verdicts": [
            {"metadata": metadata, "records": list(records.values())}
            for _, metadata, records in verdict_sets
        ],
    }
    if _contains_sensitive_data(payload):
        raise ExchangeError(
            "Export refused: possible credentials or machine-local paths were found."
        )

    target: Path = destination.resolve()
    if target.exists():
        raise ExchangeError(f"Export destination already exists: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging: Path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        staging.mkdir()
    except OSError as error:
        raise ExchangeError(f"Could not prepare export folder: {error}") from error
    try:
        _write_json(staging / "run.json", manifest)
        ordered_answers: list[dict[str, object]] = [
            answers[task.task_id] for task in tasks if task.task_id in answers
        ]
        _write_jsonl(staging / "answers.jsonl", ordered_answers)
        for short, metadata, records in verdict_sets:
            valid_short: bool = re.fullmatch(r"[0-9a-f]{12}", short) is not None
            if metadata.get("short") != short or not valid_short:
                raise ExchangeError(f"Invalid verdict directory name {short!r}.")
            oracle_folder: Path = staging / "verdicts" / short
            oracle_folder.mkdir(parents=True, exist_ok=True)
            _write_json(oracle_folder / "verdict.json", metadata)
            ordered_records: list[dict[str, object]] = [
                records[task.task_id] for task in tasks if task.task_id in records
            ]
            _write_jsonl(oracle_folder / "verdicts.jsonl", ordered_records)
        staging.replace(target)
    except (OSError, ExchangeError) as error:
        if staging.exists():
            shutil.rmtree(staging)
        if isinstance(error, ExchangeError):
            raise
        raise ExchangeError(f"Could not write export: {error}") from error
    return target


def import_run(
    backend_root: Path,
    source_folder: Path,
    *,
    runs_root: Path | None = None,
) -> RunHandle:
    """Validate an exchange folder and idempotently import answers and verdicts."""
    root: Path = backend_root.resolve()
    tasks: tuple[Task, ...] = load_tasks(root)
    task_ids: tuple[str, ...] = tuple(task.task_id for task in tasks)
    source_dir: Path = source_folder.resolve()
    manifest: dict[str, object] = _read_object(source_dir / "run.json")
    if manifest.get("format") != _FORMAT or manifest.get("version") != _VERSION:
        raise ExchangeError("Only eaas-humaneval-run version 1 is supported.")
    run_id: object = manifest.get("run_id")
    source_kind: object = manifest.get("source")
    identity: object = manifest.get("generation_identity")
    dataset: object = manifest.get("dataset")
    provenance: object = manifest.get("provenance")
    if (
        not isinstance(run_id, str)
        or not isinstance(source_kind, str)
        or source_kind not in ("generated", "imported")
        or not isinstance(identity, dict)
        or not isinstance(dataset, dict)
        or not isinstance(provenance, dict)
    ):
        raise ExchangeError("The exchange run manifest is missing required fields.")
    identity_fields: object = identity.get("fields")
    identity_hash: object = identity.get("hash")
    if (
        not isinstance(identity_fields, dict)
        or not isinstance(identity_hash, str)
        or canonical_hash(identity_fields) != identity_hash
    ):
        raise ExchangeError("The exchange generation identity hash is invalid.")
    if identity.get("short") != identity_hash[:12]:
        raise ExchangeError("The exchange generation identity short hash is invalid.")
    if re.fullmatch(r"[0-9a-f]{64}", identity_hash) is None:
        raise ExchangeError("The exchange generation identity is not a SHA-256 hash.")
    _verify_dataset(root, dataset)

    answers: dict[str, dict[str, object]] = _read_jsonl(
        source_dir / "answers.jsonl", task_ids
    )
    if _contains_sensitive_data({"run": manifest, "answers": list(answers.values())}):
        raise ExchangeError(
            "Import refused: possible credentials or machine-local paths were found."
        )
    store = RunStore(
        root / "runs" if runs_root is None else runs_root,
        task_ids,
    )
    local_run: RunHandle = store.open_or_create(
        identity_fields,
        dataset,
        provenance,
        source="imported",
        source_run_id=run_id,
    )
    for task in tasks:
        record: dict[str, object] | None = answers.get(task.task_id)
        if record is not None and store.read_answer(local_run, task.task_id) is None:
            store.save_answer(local_run, record)

    verdict_dir: Path = source_dir / "verdicts"
    if verdict_dir.exists():
        for folder in verdict_dir.iterdir():
            metadata_path: Path = folder / "verdict.json"
            records_path: Path = folder / "verdicts.jsonl"
            if not metadata_path.is_file() or not records_path.is_file():
                raise ExchangeError(f"Incomplete verdict folder {folder.name}.")
            metadata: dict[str, object] = _read_object(metadata_path)
            fields: object = metadata.get("fields")
            digest: object = metadata.get("hash")
            if (
                metadata.get("format") != "eaas-humaneval-verdicts"
                or metadata.get("version") != 1
                or not isinstance(fields, dict)
                or not isinstance(digest, str)
                or canonical_hash(fields) != digest
                or metadata.get("short") != digest[:12]
                or folder.name != digest[:12]
                or fields.get("generation_identity") != identity_hash
            ):
                raise ExchangeError(f"Invalid verdict identity in {metadata_path}.")
            records: dict[str, dict[str, object]] = _read_jsonl(records_path, task_ids)
            if _contains_sensitive_data(
                {"verdict": metadata, "records": list(records.values())}
            ):
                raise ExchangeError(
                    "Import refused: possible credentials or machine-local paths "
                    "were found."
                )
            for record in records.values():
                store.save_verdict(local_run, fields, record)
    return local_run


def _read_jsonl(path: Path, task_ids: Sequence[str]) -> dict[str, dict[str, object]]:
    try:
        lines: list[str] = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ExchangeError(f"Could not read {path}: {error}") from error
    records: dict[str, dict[str, object]] = {}
    allowed: set[str] = set(task_ids)
    for number, line in enumerate(lines, start=1):
        try:
            value: object = json.loads(line)
        except json.JSONDecodeError as error:
            raise ExchangeError(f"{path}:{number} is invalid JSON.") from error
        if not isinstance(value, dict):
            raise ExchangeError(f"{path}:{number} is not a JSON object.")
        task_id: object = value.get("task_id")
        if (
            not isinstance(task_id, str)
            or _TASK_ID.fullmatch(task_id) is None
            or task_id not in allowed
            or task_id in records
        ):
            raise ExchangeError(f"{path}:{number} has an invalid or repeated task ID.")
        records[task_id] = value
    return records


def _read_object(path: Path) -> dict[str, object]:
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExchangeError(f"Could not read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ExchangeError(f"{path} must contain a JSON object.")
    return value


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    try:
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        raise ExchangeError(f"Could not write {path.name}: {error}") from error


def _write_jsonl(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    try:
        content: str = "".join(
            json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            for record in records
        )
        path.write_text(content, encoding="utf-8")
    except (OSError, TypeError, ValueError) as error:
        raise ExchangeError(f"Could not write {path.name}: {error}") from error


def _contains_sensitive_data(value: object) -> bool:
    if isinstance(value, dict):
        return any(
            key.lower() in _SENSITIVE_KEY or _contains_sensitive_data(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_sensitive_data(item) for item in value)
    return isinstance(value, str) and (
        _SECRET.search(value) is not None or _LOCAL_PATH.search(value) is not None
    )


def _verify_dataset(root: Path, dataset: Mapping[str, object]) -> None:
    try:
        manifest: dict[str, object] = tomllib.loads(
            (root / "sources.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ExchangeError(f"Could not read sources.toml: {error}") from error
    humanevalplus: object = manifest.get("humanevalplus")
    if not isinstance(humanevalplus, dict):
        raise ExchangeError("sources.toml has no humanevalplus table.")
    files: object = humanevalplus.get("files")
    if not isinstance(files, list):
        raise ExchangeError("sources.toml has no HumanEval+ files list.")
    pinned: dict[str, object] | None = next(
        (
            entry
            for entry in files
            if isinstance(entry, dict) and entry.get("file") == "HumanEvalPlus.jsonl.gz"
        ),
        None,
    )
    if pinned is None or (
        dataset.get("name") != "HumanEval+"
        or dataset.get("release") != humanevalplus.get("release")
        or dataset.get("file") != "HumanEvalPlus.jsonl.gz"
        or dataset.get("sha256") != pinned.get("sha256")
    ):
        raise ExchangeError("The exchange run uses a different HumanEval+ dataset.")

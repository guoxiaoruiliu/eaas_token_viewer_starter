"""Load and verify the pinned HumanEval+ task and oracle files."""

import gzip
import hashlib
import json
import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

_TASK_ID: Final[re.Pattern[str]] = re.compile(r"^HumanEval/(\d+)$")


class DatasetError(Exception):
    """The pinned task data is missing, invalid or inconsistent."""


@dataclass(frozen=True)
class Task:
    """One task and its two executable test programs."""

    task_id: str
    prompt: str
    entry_point: str
    canonical_solution: str
    base_test: str
    plus_test: str
    prompt_sha256: str


def load_tasks(backend_root: Path | None = None) -> tuple[Task, ...]:
    """Load both oracle test programs after verifying the pinned gzip files."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    downloads: Path = root / "downloads"
    try:
        manifest: dict[str, object] = tomllib.loads(
            (root / "sources.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise DatasetError(f"Could not read sources.toml: {error}") from error

    plus_entries: dict[str, dict[str, object]] = {}
    for entry in _manifest_files(manifest):
        name: object = entry.get("file")
        if isinstance(name, str):
            plus_entries[name] = entry

    base_name: str = "HumanEvalPlus.jsonl.gz"
    extended_name: str = "HumanEvalPlus-OriginFmt.jsonl.gz"
    base_records: dict[str, dict[str, object]] = _read_gzip_jsonl(
        downloads, plus_entries.get(base_name), base_name
    )
    extended_records: dict[str, dict[str, object]] = _read_gzip_jsonl(
        downloads, plus_entries.get(extended_name), extended_name
    )
    if base_records.keys() != extended_records.keys():
        raise DatasetError("The base and plus datasets have different task IDs.")
    if len(base_records) != 164:
        raise DatasetError(f"Expected 164 HumanEval+ tasks, found {len(base_records)}.")

    tasks: list[Task] = []
    for task_id in sorted(base_records, key=_task_number):
        base: dict[str, object] = base_records[task_id]
        extended: dict[str, object] = extended_records[task_id]
        prompt: str = _required_string(base, "prompt", task_id)
        if extended.get("prompt") != prompt:
            raise DatasetError(f"{task_id} has different prompts between datasets.")
        entry_point: str = _required_string(base, "entry_point", task_id)
        canonical: str = _required_string(base, "canonical_solution", task_id)
        base_test: str = _required_string(base, "test", task_id)
        plus_test: str = _required_string(extended, "test", task_id)
        tasks.append(
            Task(
                task_id=task_id,
                prompt=prompt,
                entry_point=entry_point,
                canonical_solution=canonical,
                base_test=base_test,
                plus_test=plus_test,
                prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            )
        )
    return tuple(tasks)


def _manifest_files(manifest: Mapping[str, object]) -> Iterator[dict[str, object]]:
    """Yield the HumanEval+ archive descriptions from sources.toml."""
    dataset: object = manifest.get("humanevalplus")
    if not isinstance(dataset, dict):
        raise DatasetError("sources.toml has no humanevalplus table.")
    entries: object = dataset.get("files")
    if not isinstance(entries, list):
        raise DatasetError("sources.toml has no HumanEval+ files list.")
    for entry in entries:
        if not isinstance(entry, dict):
            raise DatasetError("A HumanEval+ file entry is not a table.")
        yield entry


def _read_gzip_jsonl(
    downloads: Path,
    description: dict[str, object] | None,
    expected_name: str,
) -> dict[str, dict[str, object]]:
    """Verify one compressed source and parse its JSONL records."""
    if description is None:
        raise DatasetError(f"sources.toml does not pin {expected_name}.")
    name: object = description.get("file")
    byte_count: object = description.get("bytes")
    expected_hash: object = description.get("sha256")
    if (
        not isinstance(name, str)
        or type(byte_count) is not int
        or not isinstance(expected_hash, str)
    ):
        raise DatasetError(f"sources.toml has invalid metadata for {expected_name}.")
    path: Path = downloads / name
    try:
        content: bytes = path.read_bytes()
    except OSError as error:
        raise DatasetError(f"Could not read {path}: {error}") from error
    actual_hash: str = hashlib.sha256(content).hexdigest()
    if len(content) != byte_count or actual_hash != expected_hash:
        raise DatasetError(
            f"{name} failed its pinned size or SHA-256 check; do not use it."
        )

    records: dict[str, dict[str, object]] = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                value: object = json.loads(line)
                if not isinstance(value, dict):
                    raise DatasetError(f"{name}:{line_number} is not a JSON object.")
                task_id: object = value.get("task_id")
                if not isinstance(task_id, str) or _TASK_ID.fullmatch(task_id) is None:
                    raise DatasetError(f"{name}:{line_number} has an invalid task ID.")
                if task_id in records:
                    raise DatasetError(f"{name} repeats task {task_id}.")
                records[task_id] = value
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetError(f"Could not parse {name}: {error}") from error
    return records


def _required_string(record: Mapping[str, object], field: str, task_id: str) -> str:
    value: object = record.get(field)
    if not isinstance(value, str):
        raise DatasetError(f"{task_id} has no string field {field!r}.")
    return value


def _task_number(task_id: str) -> int:
    match = _TASK_ID.fullmatch(task_id)
    if match is None:
        raise DatasetError(f"Invalid HumanEval task ID {task_id!r}.")
    return int(match.group(1))

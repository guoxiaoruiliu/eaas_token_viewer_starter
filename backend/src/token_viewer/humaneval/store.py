"""Persistent, resumable HumanEval runs with atomic per-answer updates."""

import hashlib
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

_FORMAT: Final[str] = "eaas-humaneval-run"
_VERSION: Final[int] = 1
_STATUSES: Final[tuple[str, ...]] = ("ok", "length", "empty", "error", "missing")


class StoreError(Exception):
    """A run could not be read or written without losing data."""


@dataclass(frozen=True)
class RunHandle:
    """A selected run directory and its stable generation identity."""

    path: Path
    run_id: str
    identity_hash: str


def canonical_hash(fields: Mapping[str, object]) -> str:
    """Hash the canonical JSON representation used for generation identity."""
    try:
        canonical: str = json.dumps(
            fields,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise StoreError(f"Generation identity is not valid JSON: {error}") from error
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunStore:
    """Read, resume and write per-task records under one local store folder."""

    def __init__(self, root: Path, task_ids: Sequence[str]) -> None:
        """Create a store facade; this does not create files until a run starts."""
        self.root: Path = root
        self._task_ids: tuple[str, ...] = tuple(task_ids)
        if len(set(self._task_ids)) != len(self._task_ids):
            raise StoreError("Task IDs must be unique.")

    def open_or_create(
        self,
        identity_fields: Mapping[str, object],
        dataset: Mapping[str, object],
        provenance: Mapping[str, object],
        *,
        source: str = "generated",
        repeat: bool = False,
        source_run_id: str | None = None,
    ) -> RunHandle:
        """Resume the newest run for an identity, unless a deliberate repeat."""
        identity: str = canonical_hash(identity_fields)
        if not repeat:
            existing_runs: list[Path] = self._existing_runs(identity)
            if source_run_id is not None:
                for existing_path in reversed(existing_runs):
                    existing_manifest: dict[str, object] = self._read_json_object(
                        existing_path / "run.json"
                    )
                    if existing_manifest.get("origin_run_id") == source_run_id:
                        self._refresh(existing_path)
                        return RunHandle(
                            existing_path,
                            self._read_run_id(existing_path),
                            identity,
                        )
            elif existing_runs:
                latest_path: Path = existing_runs[-1]
                self._refresh(latest_path)
                return RunHandle(latest_path, self._read_run_id(latest_path), identity)

        run_id: str = (
            datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
            + "-"
            + uuid.uuid4().hex[:8]
        )
        path: Path = self.root / identity[:12] / run_id
        try:
            (path / "answers").mkdir(parents=True, exist_ok=False)
        except OSError as error:
            message: str = f"Could not create run directory {path}: {error}"
            raise StoreError(message) from error
        now: str = datetime.now().astimezone().isoformat()
        run_manifest: dict[str, object] = {
            "format": _FORMAT,
            "version": _VERSION,
            "run_id": run_id,
            "source": source,
            "created": now,
            "updated": now,
            "generation_identity": {
                "hash": identity,
                "short": identity[:12],
                "fields": dict(identity_fields),
            },
            "dataset": dict(dataset),
            "tasks": {
                "total": len(self._task_ids),
                "answered": 0,
                "status": {status: 0 for status in _STATUSES},
            },
            "provenance": dict(provenance),
            "tool": {"name": "eaas-humaneval", "version": "0.1.0"},
        }
        if source_run_id is not None:
            run_manifest["origin_run_id"] = source_run_id
        self._atomic_json(path / "run.json", run_manifest)
        return RunHandle(path, run_id, identity)

    def read_run(self, run: RunHandle) -> dict[str, object]:
        """Read the run manifest and reconcile counts from durable answers."""
        self._refresh(run.path)
        return self._read_json_object(run.path / "run.json")

    def read_answer(self, run: RunHandle, task_id: str) -> dict[str, object] | None:
        """Read one answer, returning None when that task has not been stored."""
        self._validate_task_id(task_id)
        path: Path = self._answer_path(run.path, task_id)
        if not path.exists():
            return None
        value: dict[str, object] = self._read_json_object(path)
        if value.get("task_id") != task_id:
            raise StoreError(f"Stored answer path does not match {task_id}.")
        return value

    def read_answers(self, run: RunHandle) -> dict[str, dict[str, object]]:
        """Read all valid task records in a run."""
        answers: dict[str, dict[str, object]] = {}
        answer_dir: Path = run.path / "answers"
        if not answer_dir.exists():
            return answers
        for path in answer_dir.glob("*.json"):
            record: dict[str, object] = self._read_json_object(path)
            task_id: object = record.get("task_id")
            if not isinstance(task_id, str):
                raise StoreError(f"{path} has no task_id.")
            self._validate_task_id(task_id)
            if task_id in answers:
                raise StoreError(f"The run stores {task_id} more than once.")
            answers[task_id] = record
        return answers

    def save_answer(self, run: RunHandle, record: Mapping[str, object]) -> None:
        """Atomically replace one task answer and then refresh run counts."""
        task_id: object = record.get("task_id")
        if not isinstance(task_id, str):
            raise StoreError("An answer record needs a string task_id.")
        self._validate_task_id(task_id)
        self._atomic_json(self._answer_path(run.path, task_id), dict(record))
        self._refresh(run.path)

    def update_provenance(
        self, run: RunHandle, provenance: Mapping[str, object]
    ) -> None:
        """Replace measured provenance without bypassing atomic manifest writes."""
        manifest: dict[str, object] = self._read_json_object(run.path / "run.json")
        manifest["provenance"] = dict(provenance)
        manifest["updated"] = datetime.now().astimezone().isoformat()
        self._atomic_json(run.path / "run.json", manifest)

    def answer_path(self, run: RunHandle, task_id: str) -> Path:
        """Return the deterministic path for one task's durable answer."""
        self._validate_task_id(task_id)
        return self._answer_path(run.path, task_id)

    def read_verdicts(
        self, run: RunHandle, identity_fields: Mapping[str, object]
    ) -> dict[str, dict[str, object]]:
        """Read verdict records cached under one complete verdict identity."""
        identity: str = canonical_hash(identity_fields)
        directory: Path = run.path / "verdicts" / identity[:12]
        metadata_path: Path = directory / "verdict.json"
        if not metadata_path.exists():
            return {}
        metadata: dict[str, object] = self._read_json_object(metadata_path)
        if metadata.get("hash") != identity or metadata.get("fields") != dict(
            identity_fields
        ):
            raise StoreError(f"{metadata_path} has a different verdict identity.")
        records: dict[str, dict[str, object]] = {}
        records_dir: Path = directory / "records"
        if not records_dir.exists():
            return records
        for path in records_dir.glob("*.json"):
            record: dict[str, object] = self._read_json_object(path)
            task_id: object = record.get("task_id")
            if not isinstance(task_id, str):
                raise StoreError(f"{path} has no task_id.")
            self._validate_task_id(task_id)
            if task_id in records:
                raise StoreError(f"The verdict cache repeats {task_id}.")
            records[task_id] = record
        return records

    def save_verdict(
        self,
        run: RunHandle,
        identity_fields: Mapping[str, object],
        record: Mapping[str, object],
    ) -> None:
        """Atomically store one verdict under its versioned identity."""
        identity: str = canonical_hash(identity_fields)
        if identity_fields.get("generation_identity") != run.identity_hash:
            raise StoreError("Verdict identity does not belong to this generation run.")
        task_id: object = record.get("task_id")
        if not isinstance(task_id, str):
            raise StoreError("A verdict record needs a string task_id.")
        self._validate_task_id(task_id)
        directory: Path = run.path / "verdicts" / identity[:12]
        records_dir: Path = directory / "records"
        try:
            records_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise StoreError(f"Could not create verdict directory: {error}") from error
        metadata_path: Path = directory / "verdict.json"
        if metadata_path.exists():
            metadata: dict[str, object] = self._read_json_object(metadata_path)
            if metadata.get("hash") != identity or metadata.get("fields") != dict(
                identity_fields
            ):
                raise StoreError("Verdict directory contains a different identity.")
        else:
            self._atomic_json(
                metadata_path,
                {
                    "format": "eaas-humaneval-verdicts",
                    "version": 1,
                    "hash": identity,
                    "short": identity[:12],
                    "fields": dict(identity_fields),
                },
            )
        self._atomic_json(self._record_path(records_dir, task_id), dict(record))

    def _existing_runs(self, identity: str) -> list[Path]:
        """Find runs whose full identity matches, newest path last."""
        parent: Path = self.root / identity[:12]
        if not parent.exists():
            return []
        found: list[tuple[str, Path]] = []
        for path in parent.iterdir():
            manifest_path: Path = path / "run.json"
            if not manifest_path.is_file():
                continue
            manifest: dict[str, object] = self._read_json_object(manifest_path)
            generation: object = manifest.get("generation_identity")
            if not isinstance(generation, dict) or generation.get("hash") != identity:
                continue
            created: object = manifest.get("created")
            found.append((created if isinstance(created, str) else "", path))
        return [path for _, path in sorted(found)]

    def _refresh(self, run_path: Path) -> None:
        """Recompute counts so a crash between writes is safely recoverable."""
        manifest: dict[str, object] = self._read_json_object(run_path / "run.json")
        answers: dict[str, dict[str, object]] = {}
        answer_dir: Path = run_path / "answers"
        if answer_dir.exists():
            for answer_path in answer_dir.glob("*.json"):
                record: dict[str, object] = self._read_json_object(answer_path)
                task_id: object = record.get("task_id")
                if not isinstance(task_id, str):
                    raise StoreError(f"{answer_path} has no task_id.")
                self._validate_task_id(task_id)
                answers[task_id] = record

        statuses: dict[str, int] = {status: 0 for status in _STATUSES}
        for record in answers.values():
            final: object = record.get("final")
            status: object = final.get("status") if isinstance(final, dict) else None
            if not isinstance(status, str) or status not in statuses:
                raise StoreError("An answer has an unknown final status.")
            statuses[status] += 1
        if not isinstance(manifest.get("tasks"), dict):
            raise StoreError("The run manifest has no task counts.")
        statuses["missing"] = len(self._task_ids) - len(answers)
        answered: int = sum(statuses[status] for status in ("ok", "length", "empty"))
        manifest["tasks"] = {
            "total": len(self._task_ids),
            "answered": answered,
            "status": statuses,
        }
        manifest["updated"] = datetime.now().astimezone().isoformat()
        self._atomic_json(run_path / "run.json", manifest)

    def _validate_task_id(self, task_id: str) -> None:
        if task_id not in self._task_ids:
            raise StoreError(f"The dataset has no task {task_id!r}.")

    @staticmethod
    def _answer_path(run_path: Path, task_id: str) -> Path:
        return RunStore._record_path(run_path / "answers", task_id)

    @staticmethod
    def _record_path(directory: Path, task_id: str) -> Path:
        return directory / f"{task_id.replace('/', '__')}.json"

    @staticmethod
    def _read_run_id(run_path: Path) -> str:
        manifest: dict[str, object] = RunStore._read_json_object(run_path / "run.json")
        run_id: object = manifest.get("run_id")
        if not isinstance(run_id, str):
            raise StoreError(f"{run_path} has no run_id.")
        return run_id

    @staticmethod
    def _read_json_object(path: Path) -> dict[str, object]:
        try:
            value: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StoreError(f"Could not read {path}: {error}") from error
        if not isinstance(value, dict):
            raise StoreError(f"{path} must contain a JSON object.")
        return value

    @staticmethod
    def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
        try:
            rendered: str = json.dumps(
                value, ensure_ascii=False, indent=2, allow_nan=False
            )
        except (TypeError, ValueError) as error:
            raise StoreError(f"Could not serialize {path}: {error}") from error
        temporary: Path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(rendered + "\n", encoding="utf-8")
        except OSError as error:
            message: str = f"Could not write temporary file for {path}: {error}"
            raise StoreError(message) from error
        try:
            for attempt in range(5):
                try:
                    temporary.replace(path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except OSError as error:
            raise StoreError(f"Could not atomically replace {path}: {error}") from error
        finally:
            if temporary.exists():
                temporary.unlink()

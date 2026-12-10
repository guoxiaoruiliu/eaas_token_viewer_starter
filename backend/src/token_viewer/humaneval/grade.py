"""Grade stored answers with versioned, resumable base and plus verdicts."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.extract import EXTRACTOR_VERSION, extract_code
from token_viewer.humaneval.runner import (
    RUNNER_VERSION,
    CodeRunner,
    RunnerEnvironment,
    RunnerError,
)
from token_viewer.humaneval.store import RunHandle, RunStore, canonical_hash
from token_viewer.humaneval.vocabulary import Oracle

_ORACLES: Final[tuple[Oracle, ...]] = ("base", "plus")
_PLUS_EXCLUDED_TASK: Final[str] = "HumanEval/32"


class GradeError(Exception):
    """A stored run could not be graded as requested."""


@dataclass(frozen=True)
class GradeSummary:
    """New and reused verdict counts for one oracle."""

    oracle: Oracle
    identity: str
    graded: int
    tests_run: int
    cached: int
    passed: int
    failed: int
    excluded: int
    not_graded: int


def grade_run(
    backend_root: Path | None,
    run: RunHandle,
    *,
    runs_root: Path | None = None,
    task_ids: Sequence[str] | None = None,
    oracles: Sequence[Oracle] = _ORACLES,
    timeout_seconds: float = 30.0,
) -> tuple[GradeSummary, ...]:
    """Grade or resume requested tasks, one runner child per answer and oracle."""
    root: Path = (
        Path(__file__).resolve().parents[3]
        if backend_root is None
        else backend_root.resolve()
    )
    if not oracles or any(oracle not in _ORACLES for oracle in oracles):
        raise GradeError("Choose base, plus, or both oracles.")
    if len(set(oracles)) != len(oracles):
        raise GradeError("An oracle may be selected only once.")
    if timeout_seconds <= 0:
        raise GradeError("The grading time limit must be greater than zero.")
    tasks: tuple[Task, ...] = load_tasks(root)
    by_id: dict[str, Task] = {task.task_id: task for task in tasks}
    selected: tuple[Task, ...] = _select_tasks(tasks, task_ids)
    store = RunStore(
        root / "runs" if runs_root is None else runs_root,
        tuple(by_id),
    )
    run_manifest: dict[str, object] = store.read_run(run)
    generation: object = run_manifest.get("generation_identity")
    if not isinstance(generation, dict) or generation.get("hash") != run.identity_hash:
        raise GradeError("Run handle does not match the stored generation identity.")
    answers: dict[str, dict[str, object]] = store.read_answers(run)
    runner = CodeRunner(root.parent)
    try:
        environment: RunnerEnvironment = runner.environment()
    except RunnerError as error:
        raise GradeError(str(error)) from error

    summaries: list[GradeSummary] = []
    for oracle in oracles:
        fields: dict[str, object] = _verdict_identity(
            run, tasks, oracle, timeout_seconds, environment
        )
        identity: str = canonical_hash(fields)
        cached_records: dict[str, dict[str, object]] = store.read_verdicts(run, fields)
        graded: int = 0
        tests_run: int = 0
        cached: int = 0
        for task in selected:
            answer: dict[str, object] | None = answers.get(task.task_id)
            final: object = answer.get("final") if answer is not None else None
            answer_status: object = (
                final.get("status") if isinstance(final, dict) else "missing"
            )
            previous: dict[str, object] | None = cached_records.get(task.task_id)
            if previous is not None and _cache_matches_answer(
                previous, answer, task, oracle, answer_status
            ):
                cached += 1
                continue

            record: dict[str, object]
            if oracle == "plus" and task.task_id == _PLUS_EXCLUDED_TASK:
                record = _record(
                    task,
                    oracle,
                    None,
                    "excluded",
                    "excluded",
                    0.0,
                    "HumanEval/32 is excluded from the plus denominator.",
                    timeout_seconds,
                    environment,
                )
            elif answer is None or answer_status in ("error", "missing"):
                record = _record(
                    task,
                    oracle,
                    None,
                    "not_graded",
                    None,
                    0.0,
                    "No final answer is stored for this task.",
                    timeout_seconds,
                    environment,
                )
            else:
                content: object = (
                    final.get("content") if isinstance(final, dict) else None
                )
                code: str | None = (
                    extract_code(content, task.entry_point)
                    if isinstance(content, str)
                    else None
                )
                if code is None:
                    cause: str = "cut_off" if answer_status == "length" else "no_code"
                    detail: str = (
                        "The answer was cut off before extractable code."
                        if cause == "cut_off"
                        else "Extraction found no code defining the task entry point."
                    )
                    record = _record(
                        task,
                        oracle,
                        None,
                        "failed",
                        cause,
                        0.0,
                        detail,
                        timeout_seconds,
                        environment,
                    )
                else:
                    test_programs: tuple[str, ...] = _oracle_test_programs(task, oracle)
                    verdict = runner.grade(
                        code,
                        test_programs,
                        task.entry_point,
                        timeout_seconds=timeout_seconds,
                    )
                    tests_run += 1
                    record = _record(
                        task,
                        oracle,
                        code,
                        verdict.status,
                        verdict.cause,
                        verdict.seconds,
                        verdict.detail,
                        timeout_seconds,
                        environment,
                    )
            store.save_verdict(run, fields, record)
            cached_records[task.task_id] = record
            graded += 1
        summaries.append(
            _summary(
                oracle,
                identity,
                graded,
                tests_run,
                cached,
                {
                    task.task_id: cached_records[task.task_id]
                    for task in selected
                    if task.task_id in cached_records
                },
            )
        )
    return tuple(summaries)


def _cache_matches_answer(   # reuse verdict if answer is one of those
    previous: dict[str, object],
    answer: dict[str, object] | None,
    task: Task,
    oracle: Oracle,
    answer_status: object,
) -> bool:
    if previous.get("status") == "not_graded":
        return answer_status in ("error", "missing")
    if oracle == "plus" and task.task_id == _PLUS_EXCLUDED_TASK:
        return previous.get("status") == "excluded"
    if answer is None or answer_status in ("error", "missing"):
        return False
    final: object = answer.get("final")
    content: object = final.get("content") if isinstance(final, dict) else None
    code: str | None = (
        extract_code(content, task.entry_point) if isinstance(content, str) else None
    )
    code_bytes: bytes = b"" if code is None else code.encode("utf-8")
    return previous.get("code_sha256") == hashlib.sha256(code_bytes).hexdigest()


def _verdict_identity(
    run: RunHandle,
    tasks: Sequence[Task],
    oracle: Oracle,
    timeout_seconds: float,
    environment: RunnerEnvironment,
) -> dict[str, object]:
    digest = hashlib.sha256()
    for task in tasks:
        digest.update(task.task_id.encode("utf-8"))
        digest.update(b"\0")
        for test_program in _oracle_test_programs(task, oracle):
            digest.update(hashlib.sha256(test_program.encode("utf-8")).digest())
    return {
        "generation_identity": run.identity_hash,
        "oracle": oracle,
        "test_programs_sha256": digest.hexdigest(),
        "extractor_version": EXTRACTOR_VERSION,
        "runner_version": RUNNER_VERSION,
        "time_limit_seconds": timeout_seconds,
        "python": environment.python,
        "numpy": environment.numpy,
    }


def _oracle_test_programs(task: Task, oracle: Oracle) -> tuple[str, ...]:
    if oracle == "base":
        return (task.base_test,)
    return (task.base_test, task.plus_test)


def _record(
    task: Task,
    oracle: Oracle,
    code: str | None,
    status: str,
    cause: str | None,
    seconds: float,
    detail: str,
    timeout_seconds: float,
    environment: RunnerEnvironment,
) -> dict[str, object]:
    code_bytes: bytes = b"" if code is None else code.encode("utf-8")
    return {
        "task_id": task.task_id,
        "oracle": oracle,
        "code_sha256": hashlib.sha256(code_bytes).hexdigest(),
        "code": code,
        "status": status,
        "cause": cause,
        "seconds": seconds,
        "limit_seconds": timeout_seconds,
        "runner": (
            f"{RUNNER_VERSION}; Python {environment.python}; numpy {environment.numpy}"
        ),
        "detail": detail,
    }


def _summary(
    oracle: Oracle,
    identity: str,
    graded: int,
    tests_run: int,
    cached: int,
    records: dict[str, dict[str, object]],
) -> GradeSummary:
    counts: dict[str, int] = {
        "passed": 0,
        "failed": 0,
        "excluded": 0,
        "not_graded": 0,
    }
    for record in records.values():
        status: object = record.get("status")
        if isinstance(status, str) and status in counts:
            counts[status] += 1
    return GradeSummary(
        oracle,
        identity,
        graded,
        tests_run,
        cached,
        counts["passed"],
        counts["failed"],
        counts["excluded"],
        counts["not_graded"],
    )


def _select_tasks(
    tasks: Sequence[Task], task_ids: Sequence[str] | None
) -> tuple[Task, ...]:
    if task_ids is None:
        return tuple(tasks)
    wanted: set[str] = set(task_ids)
    if len(wanted) != len(task_ids):
        raise GradeError("Task list contains duplicate task IDs.")
    known: dict[str, Task] = {task.task_id: task for task in tasks}
    unknown: set[str] = wanted.difference(known)
    if unknown:
        raise GradeError(f"Unknown task IDs: {', '.join(sorted(unknown))}.")
    return tuple(task for task in tasks if task.task_id in wanted)

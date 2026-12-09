"""Execute one submitted program and one HumanEval test file."""

import json
import sys
from pathlib import Path
from typing import Final

_RESULTS: Final[frozenset[str]] = frozenset(
    {
        "passed",
        "assertion_failed",
        "runtime_error",
        "syntax_error",
        "missing_entry_point",
        "recursion_error",
        "import_error",
        "environment_error",
        "test_load_error",
    }
)


def _failure(error: BaseException, phase: str) -> tuple[str, str]:
    """Map a child exception to the assignment's stable cause vocabulary."""
    if isinstance(error, AssertionError) and phase == "test-run":
        return "assertion_failed", "A test assertion failed."
    if isinstance(error, MemoryError):
        return "memory_error", "The runner process ran out of memory."
    if isinstance(error, RecursionError):
        return "recursion_error", "The recursion limit was reached."
    if isinstance(error, ModuleNotFoundError):
        if error.name == "numpy":
            return "environment_error", "The runner environment is missing numpy."
        if phase == "answer":
            return "import_error", f"Module not found: {error.name}."
    if isinstance(error, ImportError) and phase == "answer":
        return "import_error", f"Could not import a module: {type(error).__name__}."
    if isinstance(error, SyntaxError):
        if phase == "answer":
            return "syntax_error", f"Answer syntax error: {error.msg}."
        return "test_load_error", f"Test syntax error: {error.msg}."
    if phase == "test-load":
        return "test_load_error", f"Could not load tests: {type(error).__name__}."
    return "runtime_error", f"Answer raised {type(error).__name__}."


def grade(input_path: Path, result_path: Path) -> None:
    """Execute answer and tests, then write one compact result record."""
    try:
        payload: object = json.loads(input_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        code: object = payload.get("code")
        test_programs: object = payload.get("test_programs")
        entry_point: object = payload.get("entry_point")
        if (
            not isinstance(code, str)
            or not isinstance(test_programs, list)
            or not all(isinstance(item, str) for item in test_programs)
            or not isinstance(entry_point, str)
        ):
            raise ValueError("input fields must be strings")
    except (OSError, json.JSONDecodeError, ValueError) as error:
        _write_result(result_path, "failed", "no_result", type(error).__name__)
        return

    namespace: dict[str, object] = {"__name__": "__humaneval_submission__"}
    try:
        answer: object = compile(code, "<answer>", "exec")
        exec(answer, namespace)  # noqa: S102  # submitted code runs in this child only
    except BaseException as error:
        cause, detail = _failure(error, "answer")
        _write_result(result_path, "failed", cause, detail)
        return

    candidate: object = namespace.get(entry_point)
    if not callable(candidate):
        _write_result(
            result_path,
            "failed",
            "missing_entry_point",
            f"No callable named {entry_point}.",
        )
        return

    try:
        for index, test_program in enumerate(test_programs):
            test_namespace: dict[str, object] = dict(namespace)
            tests: object = compile(test_program, f"<tests-{index}>", "exec")
            exec(tests, test_namespace)  # noqa: S102  # pinned tests run in this child
            check: object = test_namespace.get("check")
            if not callable(check):
                raise TypeError("test program has no callable check")
            try:
                check(candidate)
            except BaseException as error:
                cause, detail = _failure(error, "test-run")
                _write_result(result_path, "failed", cause, detail)
                return
    except BaseException as error:
        cause, detail = _failure(error, "test-load")
        _write_result(result_path, "failed", cause, detail)
        return

    _write_result(result_path, "passed", "passed", "All tests passed.")


def _write_result(path: Path, status: str, cause: str, detail: str) -> None:
    if cause not in _RESULTS:
        cause = "no_result"
    payload: dict[str, str] = {
        "status": status,
        "cause": cause,
        "detail": detail,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: grade_child.py INPUT_JSON RESULT_JSON")
    grade(Path(sys.argv[1]), Path(sys.argv[2]))

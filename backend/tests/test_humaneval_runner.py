"""Each grading uses the isolated runner interpreter and a fresh child process."""

from pathlib import Path

import pytest

from token_viewer.humaneval.runner import CodeRunner, RunnerError


@pytest.fixture
def runner() -> CodeRunner:
    return CodeRunner()


def test_reference_answer_passes_base_and_plus(runner: CodeRunner) -> None:
    prompt: str = "def add(a, b):\n"
    code: str = prompt + "    return a + b\n"
    base: str = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
    plus: str = (
        "import numpy as np\n"
        "def check(candidate):\n"
        "    assert candidate(2, 3) == 5\n"
        "    assert np.allclose([candidate(1, 1)], [2])\n"
    )

    assert runner.grade(code, base, "add").cause == "passed"
    assert runner.grade(code, plus, "add").cause == "passed"
    assert runner.grade(code, (base, plus), "add").cause == "passed"


def test_combined_oracle_does_not_skip_failed_base_tests(runner: CodeRunner) -> None:
    code: str = "def answer():\n    return 0\n"
    base: str = "def check(candidate):\n    assert candidate() == 1\n"
    plus: str = "def check(candidate):\n    assert candidate() == 0\n"

    verdict = runner.grade(code, (base, plus), "answer")

    assert (verdict.status, verdict.cause) == ("failed", "assertion_failed")


def test_runner_classifies_missing_function_and_syntax_error(
    runner: CodeRunner,
) -> None:
    test: str = "def check(candidate):\n    assert candidate() == 1\n"

    missing = runner.grade("value = 1\n", test, "answer")
    syntax = runner.grade("def answer(:\n    pass\n", test, "answer")

    assert (missing.status, missing.cause) == ("failed", "missing_entry_point")
    assert (syntax.status, syntax.cause) == ("failed", "syntax_error")


def test_runner_enforces_the_timeout(runner: CodeRunner) -> None:
    code: str = "import time\ndef answer():\n    time.sleep(2)\n"
    test: str = "def check(candidate):\n    candidate()\n"

    verdict = runner.grade(code, test, "answer", timeout_seconds=0.1)

    assert (verdict.status, verdict.cause) == ("failed", "timeout")


def test_runner_refuses_non_positive_timeout() -> None:
    runner = CodeRunner()

    with pytest.raises(ValueError, match="greater than zero"):
        runner.grade("", "", "answer", timeout_seconds=0)


def test_runner_requires_locked_environment(tmp_path: Path) -> None:
    with pytest.raises(RunnerError, match="uv sync"):
        CodeRunner(tmp_path)


def test_runner_child_environment_does_not_inherit_provider_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    child_environment = CodeRunner._child_environment()

    assert "NVIDIA_API_KEY" not in child_environment
    assert "OPENROUTER_API_KEY" not in child_environment

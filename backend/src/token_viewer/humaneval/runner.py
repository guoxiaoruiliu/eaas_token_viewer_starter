"""Run one answer against one oracle in the separate runner environment."""

import json
import os
import subprocess
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeGuard

from token_viewer.humaneval.vocabulary import OWNER, Cause, VerdictStatus

RUNNER_VERSION: Final[str] = "runner-v2"
_VERSION_PROBE: Final[str] = (
    "import json,sys,numpy; "
    "print(json.dumps({'python':sys.version.split()[0],'numpy':numpy.__version__}))"
)


@dataclass(frozen=True)
class Verdict:
    """The result of one isolated answer/oracle process."""

    status: VerdictStatus
    cause: Cause
    seconds: float
    detail: str


@dataclass(frozen=True)
class RunnerEnvironment:
    """The versions reported by the pinned runner interpreter."""

    python: str
    numpy: str


class RunnerError(Exception):
    """The requested runner environment or child script is unavailable."""


class CodeRunner:
    """Launch the locked runner interpreter directly, once per verdict."""

    def __init__(self, repository_root: Path | None = None) -> None:
        """Locate the repository's dedicated runner environment and script."""
        self.repository_root: Path = (
            Path(__file__).resolve().parents[4]
            if repository_root is None
            else repository_root.resolve()
        )
        runner_dir: Path = self.repository_root / "runner"
        interpreter: Path = (
            runner_dir / ".venv" / "Scripts" / "python.exe"
            if os.name == "nt"
            else runner_dir / ".venv" / "bin" / "python"
        )
        if not interpreter.is_file():
            raise RunnerError(
                f"Runner interpreter not found at {interpreter}; "
                "run `uv sync` in runner/."
            )
        child_script: Path = runner_dir / "grade_child.py"
        if not child_script.is_file():
            raise RunnerError(f"Runner child script not found at {child_script}.")
        self.interpreter: Path = interpreter
        self.child_script: Path = child_script

    def environment(self) -> RunnerEnvironment:
        """Read the exact Python and numpy versions used by grading children."""
        command: list[str] = [str(self.interpreter), "-c", _VERSION_PROBE]
        try:
            process: subprocess.CompletedProcess[str] = subprocess.run(  # noqa: S603  # fixed runner interpreter/probe; no shell
                command,
                cwd=self.repository_root,
                env=self._child_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            message: str = f"Could not inspect runner environment: {error}"
            raise RunnerError(message) from error
        if process.returncode != 0:
            raise RunnerError(
                "Runner version probe failed; install its locked environment."
            )
        try:
            value: object = json.loads(process.stdout)
        except json.JSONDecodeError as error:
            raise RunnerError("Runner version probe returned invalid JSON.") from error
        if not isinstance(value, dict):
            raise RunnerError("Runner version probe returned a non-object.")
        python: object = value.get("python")
        numpy: object = value.get("numpy")
        if not isinstance(python, str) or not isinstance(numpy, str):
            raise RunnerError("Runner version probe omitted Python or numpy.")
        return RunnerEnvironment(python, numpy)

    def grade(
        self,
        code: str,
        test_program: str | Sequence[str],
        entry_point: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> Verdict:
        """Grade code in a fresh temporary folder with no provider credentials."""
        if timeout_seconds <= 0:
            raise ValueError("The grading time limit must be greater than zero.")
        started: float = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="humaneval-") as directory:
            working_dir: Path = Path(directory)
            input_path: Path = working_dir / "case.json"
            result_path: Path = working_dir / f"result-{uuid.uuid4().hex}.json"
            test_programs: list[str] = (
                [test_program] if isinstance(test_program, str) else list(test_program)
            )
            self._write_input(
                input_path,
                {
                    "code": code,
                    "test_programs": test_programs,
                    "entry_point": entry_point,
                },
            )
            command: list[str] = [
                str(self.interpreter),
                str(self.child_script),
                str(input_path),
                str(result_path),
            ]
            try:
                # The runner interpreter and script are fixed; no shell is used.
                process: subprocess.CompletedProcess[str] = subprocess.run(  # noqa: S603  # fixed interpreter/script; no shell
                    command,
                    cwd=working_dir,
                    env=self._child_environment(),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                seconds: float = time.monotonic() - started
                return Verdict(
                    "failed",
                    "timeout",
                    seconds,
                    f"Child exceeded the {timeout_seconds:g}s time limit.",
                )
            except OSError as error:
                raise RunnerError(f"Could not start runner child: {error}") from error

            if not result_path.is_file():
                detail: str = (
                    f"Child ended with exit code {process.returncode} and no result."
                )
                return Verdict(
                    "failed", "no_result", time.monotonic() - started, detail
                )
            try:
                value: object = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise RunnerError(f"Could not read child result: {error}") from error
            if not isinstance(value, dict):
                raise RunnerError("The runner child returned a non-object result.")
            status: object = value.get("status")
            cause: object = value.get("cause")
            detail_value: object = value.get("detail")
            if (
                not _is_verdict_status(status)
                or not _is_cause(cause)
                or not isinstance(detail_value, str)
            ):
                raise RunnerError("The runner child returned an invalid verdict.")
            return Verdict(
                status,
                cause,
                time.monotonic() - started,
                self._safe_detail(detail_value, working_dir),
            )

    @staticmethod
    def _write_input(path: Path, payload: dict[str, object]) -> None:
        try:
            path.write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as error:
            raise RunnerError(f"Could not prepare grading input: {error}") from error

    @staticmethod
    def _child_environment() -> dict[str, str]:
        """Pass only operating-system variables needed to start Python."""
        allowed: tuple[str, ...] = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
        environment: dict[str, str] = {
            key: value for key, value in os.environ.items() if key in allowed
        }
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        return environment

    @staticmethod
    def _safe_detail(detail: str, working_dir: Path) -> str:
        """Remove machine-local paths and keep verdict details compact."""
        sanitized: str = detail.replace(str(working_dir), "<temporary-directory>")
        return sanitized.replace("\r", " ").replace("\n", " ")[:500]


def _is_verdict_status(value: object) -> TypeGuard[VerdictStatus]:
    return value in ("passed", "failed")


def _is_cause(value: object) -> TypeGuard[Cause]:
    return isinstance(value, str) and value in OWNER

"""The echo generation is deterministic, resumable and offline."""

from pathlib import Path

from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.generate import generate_echo
from token_viewer.humaneval.store import RunStore

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def test_echo_resumes_after_partial_generation_and_never_repeats_answers(
    tmp_path: Path,
) -> None:
    runs_root: Path = tmp_path / "runs"
    first = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=3)
    resumed = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=3)
    completed = generate_echo(BACKEND_ROOT, runs_root=runs_root)
    tasks = load_tasks(BACKEND_ROOT)
    store = RunStore(runs_root, [task.task_id for task in tasks])
    manifest = store.read_run(completed.run)
    counts: object = manifest["tasks"]
    assert isinstance(counts, dict)
    first_answer = store.read_answer(completed.run, "HumanEval/0")
    assert first_answer is not None
    request: object = first_answer["request"]
    assert isinstance(request, dict)
    messages: object = request["messages"]
    assert isinstance(messages, list)
    message: object = messages[0]
    assert isinstance(message, dict)
    assert message["content"] == (
        "Complete the following Python function. Reply with the complete function "
        "in one Python code block.\n\n```python\n" + tasks[0].prompt + "```"
    )

    assert first.written == 3
    assert resumed.written == 0
    assert resumed.reused == 3
    assert resumed.run.run_id == first.run.run_id
    assert completed.written == 161
    assert counts["answered"] == 164
    assert len(store.read_answers(completed.run)) == 164


def test_echo_repeat_creates_an_independent_run(tmp_path: Path) -> None:
    runs_root: Path = tmp_path / "runs"

    first = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    repeated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1, repeat=True)

    assert repeated.run.run_id != first.run.run_id
    assert repeated.written == 1

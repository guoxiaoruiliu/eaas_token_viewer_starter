"""Grading caches final verdicts and refreshes answers that were missing."""

from pathlib import Path

from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.generate import generate_echo
from token_viewer.humaneval.grade import grade_run
from token_viewer.humaneval.store import RunStore

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def test_echo_task_passes_both_oracles_and_second_grade_is_cached(
    tmp_path: Path,
) -> None:
    runs_root: Path = tmp_path / "runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)

    first = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/0"],
    )
    second = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/0"],
    )

    assert [(item.oracle, item.passed, item.tests_run) for item in first] == [
        ("base", 1, 1),
        ("plus", 1, 1),
    ]
    assert [(item.oracle, item.cached, item.tests_run) for item in second] == [
        ("base", 1, 0),
        ("plus", 1, 0),
    ]


def test_missing_answer_is_regraded_when_generation_resumes(tmp_path: Path) -> None:
    runs_root: Path = tmp_path / "runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    other: str = "HumanEval/1"
    missing = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=[other],
        oracles=["base"],
    )[0]
    assert missing.not_graded == 1

    generate_echo(BACKEND_ROOT, task_ids=[other], runs_root=runs_root)

    graded = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=[other],
        oracles=["base"],
    )[0]

    assert graded.graded == 1
    assert graded.tests_run == 1


def test_changed_answer_does_not_reuse_its_old_verdict(tmp_path: Path) -> None:
    runs_root: Path = tmp_path / "runs"
    tasks = load_tasks(BACKEND_ROOT)
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=1)
    store = RunStore(runs_root, [task.task_id for task in tasks])

    grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/0"],
        oracles=["base"],
    )
    answer = store.read_answer(generated.run, "HumanEval/0")
    assert answer is not None
    final = answer["final"]
    assert isinstance(final, dict)
    final["content"] = "def has_close_elements(numbers, threshold):\n    return False\n"
    store.save_answer(generated.run, answer)

    refreshed = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/0"],
        oracles=["base"],
    )[0]

    assert refreshed.tests_run == 1
    assert refreshed.cached == 0
    assert refreshed.failed == 1


def test_plus_excludes_humaneval_32_without_starting_runner(tmp_path: Path) -> None:
    runs_root: Path = tmp_path / "runs"
    generated = generate_echo(BACKEND_ROOT, runs_root=runs_root, limit=33)

    summary = grade_run(
        BACKEND_ROOT,
        generated.run,
        runs_root=runs_root,
        task_ids=["HumanEval/32"],
        oracles=["plus"],
    )[0]

    assert summary.excluded == 1
    assert summary.tests_run == 0

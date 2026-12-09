"""Registry-backed provider runs persist and resume HTTP attempt records."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from token_viewer.humaneval import generate as generation
from token_viewer.humaneval.data import Task, load_tasks
from token_viewer.humaneval.generate import generate_experiment
from token_viewer.humaneval.provider import ProviderCompletion
from token_viewer.humaneval.store import RunStore

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def _completion(
    status: str,
    *,
    rate_limited: bool = False,
    retry_after: str | None = None,
    reported_model: str | None = None,
) -> ProviderCompletion:
    return ProviderCompletion(
        request={"model": "nvidia/nemotron-3.5-lightning-30b-a3b"},
        attempt={
            "n": 1,
            "status": "failed" if status == "error" else "answered",
            "http_status": 429 if rate_limited else 200,
            "retry_after": retry_after,
            "response": {"status": status},
        },
        final={
            "status": status,
            "content": "def f():\n    return 1\n" if status == "ok" else None,
            "reasoning": None,
            "reasoning_field": None,
            "finish_reason": "stop" if status == "ok" else None,
            "usage": None,
            "reported_model": reported_model,
            "reported_provider": "NVIDIA" if reported_model else None,
        },
        rate_limited=rate_limited,
        retry_after=retry_after,
    )


def test_provider_generation_stops_on_429_then_resumes_with_attempt_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks: tuple[Task, ...] = load_tasks(BACKEND_ROOT)
    remaining = [
        _completion("error", rate_limited=True, retry_after="30"),
        _completion("ok", reported_model="served/model"),
        _completion("ok", reported_model="served/model"),
    ]
    requested: list[str] = []

    def fake_key(root: Path, route: str) -> str:
        assert root == BACKEND_ROOT
        assert route == "nvidia_build"
        return "local-test-key"

    def fake_complete(
        task: Task, entry: Mapping[str, object], api_key: str
    ) -> ProviderCompletion:
        assert entry["route"] == "nvidia_build"
        assert api_key == "local-test-key"
        requested.append(task.task_id)
        return remaining.pop(0)

    monkeypatch.setattr(generation, "load_api_key", fake_key)
    monkeypatch.setattr(generation, "complete_task", fake_complete)
    runs_root: Path = tmp_path / "runs"
    ids: list[str] = ["HumanEval/0", "HumanEval/1"]

    limited = generate_experiment(
        "nemotron-nvidia-build-greedy",
        BACKEND_ROOT,
        ids,
        runs_root=runs_root,
    )
    resumed = generate_experiment(
        "nemotron-nvidia-build-greedy",
        BACKEND_ROOT,
        ids,
        runs_root=runs_root,
    )
    store = RunStore(runs_root, [task.task_id for task in tasks])
    first_answer = store.read_answer(resumed.run, ids[0])
    second_answer = store.read_answer(resumed.run, ids[1])

    assert limited.rate_limited
    assert limited.retry_after == "30"
    assert limited.written == 1
    assert resumed.run.run_id == limited.run.run_id
    assert resumed.written == 2
    assert requested == [ids[0], ids[0], ids[1]]
    assert first_answer is not None
    first_attempts = first_answer["attempts"]
    assert isinstance(first_attempts, list)
    assert [attempt["n"] for attempt in first_attempts] == [1, 2]
    assert second_answer is not None
    second_attempts = second_answer["attempts"]
    assert isinstance(second_attempts, list)
    assert len(second_attempts) == 1
    manifest = store.read_run(resumed.run)
    provenance = manifest["provenance"]
    assert isinstance(provenance, dict)
    measured = provenance["measured"]
    assert isinstance(measured, dict)
    assert measured["reported"] == [
        {"provider": "NVIDIA", "model": "served/model", "answers": 2}
    ]

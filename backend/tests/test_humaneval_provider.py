"""Provider requests retain measured results without leaking API keys."""

import json
from pathlib import Path

import pytest
import requests

from token_viewer.humaneval.data import load_tasks
from token_viewer.humaneval.provider import (
    ProviderError,
    complete_task,
    load_api_key,
)

BACKEND_ROOT: Path = Path(__file__).resolve().parents[1]


def _response(
    status: int,
    body: object,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers.update({} if headers is None else headers)
    response._content = json.dumps(body).encode("utf-8")
    return response


def _entry(route: str = "nvidia_build") -> dict[str, object]:
    return {
        "route": route,
        "model": "test/model",
        "thinking": "off",
        "sampling": {"temperature": 0.0, "max_tokens": 64},
    }


def test_provider_sends_declared_sampling_and_records_measured_response() -> None:
    task = load_tasks(BACKEND_ROOT)[0]
    calls: list[dict[str, object]] = []
    long_content: str = (
        "```python\n" + task.canonical_solution + "```\n" + ("# extra\n" * 200)
    )

    def requester(url: str, **kwargs: object) -> requests.Response:
        calls.append({"url": url, **kwargs})
        return _response(
            200,
            {
                "model": "served/model",
                "provider": "NVIDIA",
                "choices": [
                    {
                        "message": {
                            "content": long_content,
                            "reasoning_content": "brief",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12},
            },
        )

    completion = complete_task(task, _entry(), "test-key", requester=requester)

    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert call["timeout"] == 60.0
    headers = call["headers"]
    body = call["json"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer test-key"
    assert isinstance(body, dict)
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 64
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert completion.final["status"] == "ok"
    assert completion.final["content"] == long_content
    assert completion.final["reported_model"] == "served/model"
    assert completion.final["reported_provider"] == "NVIDIA"
    assert completion.attempt["http_status"] == 200


def test_provider_records_rate_limit_and_redacts_key_from_response() -> None:
    task = load_tasks(BACKEND_ROOT)[0]

    completion = complete_task(
        task,
        _entry(),
        "test-key",
        requester=lambda *_args, **_kwargs: _response(
            429,
            {"error": {"message": "blocked test-key"}},
            {"Retry-After": "30", "NVCF-REQID": "request-123"},
        ),
    )

    assert completion.rate_limited
    assert completion.retry_after == "30"
    assert completion.final["status"] == "error"
    assert completion.attempt["retry_after"] == "30"
    assert completion.attempt["request_id"] == "request-123"
    assert "test-key" not in str(completion.attempt)
    assert "test-key" not in str(completion.final)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (202, {"status": "accepted"}),
        (200, {"choices": []}),
    ],
)
def test_provider_marks_async_or_malformed_responses_as_errors(
    status: int, body: object
) -> None:
    task = load_tasks(BACKEND_ROOT)[0]

    completion = complete_task(
        task,
        _entry(),
        "test-key",
        requester=lambda *_args, **_kwargs: _response(status, body),
    )

    assert completion.final["status"] == "error"
    assert completion.attempt["status"] == "failed"


def test_openrouter_unavailable_thinking_is_not_sent() -> None:
    task = load_tasks(BACKEND_ROOT)[0]
    entry: dict[str, object] = _entry("openrouter")
    entry["thinking"] = "unavailable"
    entry["routing"] = {"order": ["test/provider"], "allow_fallbacks": False}
    request_body: dict[str, object] = {}

    def requester(_url: str, **kwargs: object) -> requests.Response:
        body: object = kwargs["json"]
        assert isinstance(body, dict)
        request_body.update(body)
        return _response(
            200,
            {"choices": [{"message": {"content": "answer"}}]},
        )

    complete_task(task, entry, "test-key", requester=requester)

    assert "reasoning" not in request_body
    assert request_body["provider"] == entry["routing"]


def test_load_api_key_reads_only_the_requested_local_env_key(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "NVIDIA_API_KEY=local-test-key\nOTHER_VALUE=ignored\n",
        encoding="utf-8",
    )

    assert load_api_key(tmp_path, "nvidia_build") == "local-test-key"


def test_load_api_key_reports_missing_configuration(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="NVIDIA_API_KEY"):
        load_api_key(tmp_path, "nvidia_build")

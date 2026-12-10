"""HTTP clients for the configured HumanEval model routes."""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import requests
from dotenv import dotenv_values

from token_viewer.humaneval.data import Task
from token_viewer.humaneval.prompt import format_prompt

_TIMEOUT_SECONDS: Final[float] = 60.0
_ROUTES: Final[dict[str, tuple[str, str, str]]] = {
    "nvidia_build": (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "NVIDIA_API_KEY",
        "NVIDIA Build",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
        "OpenRouter",
    ),
}


class ProviderError(Exception):
    """A provider configuration or response prevents generation."""


@dataclass(frozen=True)
class ProviderCompletion:
    """One HTTP request, its attempt record and normalized answer fields."""

    request: dict[str, object]
    attempt: dict[str, object]
    final: dict[str, object]
    rate_limited: bool
    retry_after: str | None


def load_api_key(backend_root: Path, route: str) -> str:
    """Read a route key from the ignored local .env without logging it."""
    config: tuple[str, str, str] | None = _ROUTES.get(route)
    if config is None:
        raise ProviderError(f"Unsupported provider route {route!r}.")
    key_name: str = config[1]
    values: dict[str, str | None] = dotenv_values(backend_root / ".env")
    key: str | None = values.get(key_name)
    if key is None or not key.strip():
        raise ProviderError(
            f"Set {key_name} in backend/.env before generating this experiment."
        )
    return key.strip()


def complete_task(
    task: Task,
    entry: Mapping[str, object],
    api_key: str,
    *,
    requester: Callable[..., requests.Response] | None = None,
) -> ProviderCompletion:
    """Make one request with automatic and task-level retries disabled."""
    route: object = entry.get("route")
    model: object = entry.get("model")
    if not isinstance(route, str) or route not in _ROUTES:
        raise ProviderError("The registry entry has an unsupported provider route.")
    if not isinstance(model, str) or not model:
        raise ProviderError("The registry entry has no model id.")
    url: str = _ROUTES[route][0]
    request_body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": format_prompt(task.prompt)}],
    }
    sampling: object = entry.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ProviderError("The registry sampling fields must be a table.")
    request_body.update(sampling)
    thinking: object = entry.get("thinking")
    if thinking not in ("on", "off", "unavailable"):
        raise ProviderError("The registry entry has an invalid thinking setting.")
    if thinking != "unavailable" and route == "nvidia_build":
        request_body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}  # format for dif providers
    elif thinking != "unavailable":
        request_body["reasoning"] = {"enabled": thinking == "on"}
    if route == "openrouter":
        routing: object = entry.get("routing")
        if routing is not None:
            request_body["provider"] = routing

    post: Callable[..., requests.Response] = (
        requests.post if requester is None else requester
    )
    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    started: float = time.monotonic()
    sent_at: str = datetime.now().astimezone().isoformat()
    response: requests.Response | None = None
    response_body: object = None
    error_text: str | None = None
    status_code: int | None = None
    retry_after: str | None = None
    request_id: str | None = None
    try:
        response = post(
            url,
            headers=headers,
            json=request_body,
            timeout=_TIMEOUT_SECONDS,
        )
        status_code = response.status_code
        retry_after = response.headers.get("Retry-After")
        request_id = response.headers.get("NVCF-REQID")
        try:
            response_body = response.json()
        except requests.JSONDecodeError:
            response_body = response.text
        response_body = _redact_value(response_body, api_key)
        if status_code == 202:
            error_text = (
                "Provider accepted the request but returned 202; "
                "request polling is not implemented."
            )
        elif status_code != 200:
            error_text = f"Provider returned HTTP {status_code}."
        elif not isinstance(response_body, dict):
            error_text = "Provider returned a non-object response."
        elif "error" in response_body:
            error_text = _message(response_body.get("error"))
    except requests.Timeout:
        error_text = "Provider request timed out."
    except requests.RequestException as error:
        error_text = f"Provider request failed: {type(error).__name__}."

    elapsed: float = time.monotonic() - started
    choice: dict[str, object] | None = None
    message: dict[str, object] | None = None
    if error_text is None:
        choices: object = (
            response_body.get("choices") if isinstance(response_body, dict) else None
        )
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            error_text = "Provider response has no chat completion choice."
        else:
            choice = choices[0]
            if "error" in choice:
                error_text = _message(choice.get("error"))
            else:
                message_value: object = choice.get("message")
                if not isinstance(message_value, dict):
                    error_text = "Provider response has no message object."
                else:
                    message = message_value

    if error_text is None and message is not None:
        content_value: object = message.get("content")
        if content_value is not None and not isinstance(content_value, str):
            error_text = "Provider message content is not text."

    if error_text is None and response_body is not None and message is not None:
        content_value = message.get("content")
        content: str | None = content_value if isinstance(content_value, str) else None
        finish_reason: object = (
            choice.get("finish_reason") if choice is not None else None
        )
        if finish_reason == "length":
            final_status: str = "length"
        elif content is None or not content.strip():
            final_status = "empty"
        else:
            final_status = "ok"
        usage: object = (
            response_body.get("usage") if isinstance(response_body, dict) else None
        )
        reasoning_obj: object = (
            message.get("reasoning_content")
            if route == "nvidia_build"
            else message.get("reasoning")
        )
        reported_model: object = (
            response_body.get("model") if isinstance(response_body, dict) else None
        )
        reported_provider: object = (
            response_body.get("provider") if isinstance(response_body, dict) else None
        )
        final: dict[str, object] = {
            "status": final_status,
            "content": content,
            "reasoning": reasoning_obj if isinstance(reasoning_obj, str) else None,
            "reasoning_field": (
                "reasoning_content"
                if route == "nvidia_build" and isinstance(reasoning_obj, str)
                else "reasoning"
                if isinstance(reasoning_obj, str)
                else None
            ),
            "finish_reason": (
                finish_reason if isinstance(finish_reason, str) else None
            ),
            "usage": usage if isinstance(usage, dict) else None,
            "reported_model": (
                reported_model if isinstance(reported_model, str) else None
            ),
            "reported_provider": (
                reported_provider if isinstance(reported_provider, str) else None
            ),
        }
        attempt_status: str = "answered"
    else:
        final = {
            "status": "error",
            "content": None,
            "reasoning": None,
            "reasoning_field": None,
            "finish_reason": None,
            "usage": None,
            "reported_model": None,
            "reported_provider": None,
        }
        attempt_status = "failed"

    attempt: dict[str, object] = {
        "n": 1,
        "sent_at": sent_at,
        "http_status": status_code,
        "request_id": request_id,
        "status": attempt_status,
        "retry_after": retry_after,
        "seconds": elapsed,
        "error": None if error_text is None else _redact(error_text, api_key),
        "response": response_body,
    }
    return ProviderCompletion(
        request=request_body,
        attempt=attempt,
        final=final,
        rate_limited=status_code == 429,
        retry_after=retry_after,
    )


def _message(value: object) -> str:
    if isinstance(value, dict):
        message: object = value.get("message")
        return message if isinstance(message, str) else "Provider returned an error."
    return value if isinstance(value, str) else "Provider returned an error."


def _redact(text: str, api_key: str) -> str:
    return text.replace(api_key, "<redacted>")[:1000]


def _redact_value(value: object, api_key: str) -> object:
    if isinstance(value, str):
        return value.replace(api_key, "<redacted>")
    if isinstance(value, list):
        return [_redact_value(item, api_key) for item in value]
    if isinstance(value, dict):
        return {
            (
                key.replace(api_key, "<redacted>") if isinstance(key, str) else key
            ): _redact_value(item, api_key)
            for key, item in value.items()
        }
    return value

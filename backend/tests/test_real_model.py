"""Offline tests for the real token-viewer model and controller."""

import json
from collections.abc import Mapping
from typing import Any

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from token_viewer.controller import CommandError
from token_viewer.model import ModelError, RealModel
from token_viewer.real_controller import RealController
from token_viewer.view_models import Message, ViewModel


def small_tokenizer() -> PreTrainedTokenizerFast:
    """Build a tiny local tokenizer with the same API as a fast HF tokenizer."""
    unknown_token: str = "[UNK]"  # noqa: S105 - tokenizer fixture's unknown token
    vocabulary: dict[str, int] = {
        unknown_token: 0,
        "user": 1,
        "assistant": 2,
        "Explain": 3,
        "tokenization": 4,
        "in": 5,
        "one": 6,
        "sentence": 7,
        ".": 8,
        "Hello": 9,
        "A": 10,
        "B": 11,
    }
    backend: Tokenizer = Tokenizer(
        models.WordLevel(vocabulary, unk_token=unknown_token)
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer: PreTrainedTokenizerFast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=unknown_token,
    )  # type: ignore[no-untyped-call]
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                AddedToken("<|im_start|>", special=True),
                AddedToken("<|im_end|>", special=True),
                AddedToken("<|assistant|>", special=True),
            ]
        }
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}"
        "<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    return tokenizer


def load_with_small_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[RealModel, PreTrainedTokenizerFast, dict[str, Any]]:
    """Load the model through its public method without network access."""
    tokenizer: PreTrainedTokenizerFast = small_tokenizer()
    call: dict[str, Any] = {}

    def loader(*args: object, **kwargs: object) -> TokenizersBackend:
        call["args"] = args
        call["kwargs"] = kwargs
        return tokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(loader))
    model: RealModel = RealModel()
    model.load_model("example/tokenizer", "0123456789abcdef")
    return model, tokenizer, call


def nested_record(record: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Return one metadata object after checking its JSON shape."""
    value: object = record[key]
    assert isinstance(value, dict)
    return value


def test_load_uses_pinned_fast_tokenizer_and_the_actual_chat_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, call = load_with_small_tokenizer(monkeypatch)

    assert call["args"] == ("example/tokenizer",)
    assert call["kwargs"] == {
        "revision": "0123456789abcdef",
        "use_fast": True,
        "token": False,
    }
    assert model.repository == "example/tokenizer"
    assert model.revision == "0123456789abcdef"
    assert model.current_view == "chat"
    assert model.text() == (
        "<|im_start|>user\nExplain tokenization in one sentence."
        "<|im_end|>\n<|assistant|>"
    )
    assert model.template_kwargs == {"enable_thinking": False}
    assert model.tokens()[0].special


def test_token_text_and_offsets_slice_unicode_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = load_with_small_tokenizer(monkeypatch)
    model.set_messages([("user", "A😀B")])
    model.select_view("text")

    text: str = model.text()
    tokens = model.tokens()
    assert any(token.text == "😀" for token in tokens)
    assert all(text[token.start : token.end] == token.text for token in tokens)
    assert all(0 <= token.start <= token.end <= len(text) for token in tokens)


def test_capture_exposes_answer_reasoning_and_reported_vs_local_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = load_with_small_tokenizer(monkeypatch)
    capture: dict[str, object] = {
        "waited_seconds": 2.5,
        "request": {
            "url": "https://integrate.api.nvidia.com/v1/chat/completions",
            "body": {
                "model": "requested-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        },
        "response": {
            "status_code": 200,
            "elapsed_seconds": 2.4,
            "body": {
                "model": "reported-model",
                "choices": [
                    {
                        "message": {
                            "content": "Hello",
                            "reasoning_content": "thinking",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1},
            },
        },
    }
    model.load_capture("sample.json", json.dumps(capture))
    details: dict[str, object] = model.capture_metadata()
    provider: Mapping[str, object] = nested_record(details, "provider")
    requested: Mapping[str, object] = nested_record(details, "requested_model")
    reported: Mapping[str, object] = nested_record(details, "reported_model")
    status: Mapping[str, object] = nested_record(details, "http_status")
    finish: Mapping[str, object] = nested_record(details, "finish_reason")
    prompt_tokens: Mapping[str, object] = nested_record(details, "prompt_tokens")

    assert model.capture is not None
    assert model.capture.answer == "Hello"
    assert model.capture.reasoning == "thinking"
    assert model.capture.name == "sample.json"
    assert "capture-answer" in {key for key, _ in model.views()}
    assert "capture-reasoning" in {key for key, _ in model.views()}
    assert provider["value"] == "integrate.api.nvidia.com"
    assert requested["value"] == "requested-model"
    assert reported["value"] == "reported-model"
    assert status["value"] == 200
    assert finish["value"] == "stop"
    assert prompt_tokens["provider_reported"] == 9
    assert isinstance(prompt_tokens["local_reconstruction"], int)
    assert isinstance(prompt_tokens["local_reconstruction_note"], str)
    assert "not a provider measurement" in prompt_tokens["local_reconstruction_note"]


def test_non_json_http_response_body_is_still_a_valid_capture() -> None:
    model: RealModel = RealModel()
    capture: str = json.dumps(
        {
            "request": None,
            "response": {
                "status_code": 502,
                "body": "temporary gateway error",
            },
            "error": None,
        }
    )

    model.load_capture("error.json", capture)

    assert model.capture is not None
    assert model.capture.answer is None
    status: Mapping[str, object] = nested_record(
        model.capture_metadata(), "http_status"
    )
    assert status["value"] == 502


def test_bad_capture_and_invalid_commands_do_not_change_model_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = load_with_small_tokenizer(monkeypatch)
    controller: RealController = RealController(model)
    before: ViewModel = controller.view_model()

    with pytest.raises(ModelError, match="valid JSON"):
        model.load_capture("bad.json", "{")
    with pytest.raises(ModelError, match="There is no view"):
        model.select_view("missing")
    with pytest.raises(ModelError, match="There is no token"):
        model.select_token(100)

    assert controller.view_model() == before


def test_controller_converts_model_refusal_to_command_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _, _ = load_with_small_tokenizer(monkeypatch)
    controller: RealController = RealController(model)

    with pytest.raises(CommandError, match="There is no view"):
        controller.select_view("missing")
    shown: ViewModel = controller.set_messages([Message(role="user", content="Hello")])
    selected: ViewModel = controller.select_token(0)

    assert [(message.role, message.content) for message in shown.messages] == [
        ("user", "Hello")
    ]
    assert selected.selected is not None
    assert selected.selected.index == 0
    updated: ViewModel = controller.set_messages(
        [Message(role="user", content="A different input")]
    )
    assert updated.selected is None
    assert updated.tokenizer is not None
    assert updated.tokenizer.chat_template_kwargs == {"enable_thinking": False}

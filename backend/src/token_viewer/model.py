"""The tokenizer state and operations behind the token viewer."""

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

from huggingface_hub.errors import HfHubHTTPError
from jinja2.exceptions import TemplateError
from transformers import AutoTokenizer
from transformers.tokenization_utils_tokenizers import TokenizersBackend

_DEFAULT_MESSAGES: Final[tuple[tuple[str, str], ...]] = (
    ("user", "Explain tokenization in one sentence."),
)
_TEMPLATE_KWARGS: Final[dict[str, object]] = {"enable_thinking": False}


class ModelError(Exception):
    """An operation the model cannot carry out without changing its state."""


@dataclass(frozen=True)
class TokenData:
    """One token, with offsets measured in Python string indices."""

    id: int
    piece: str
    text: str
    start: int
    end: int
    special: bool


@dataclass(frozen=True)
class _TokenSequence:
    """Text and tokens for one selectable view."""

    title: str
    text: str
    tokens: tuple[TokenData, ...]


@dataclass(frozen=True)
class _Capture:
    """The useful, credential-free parts of a response capture."""

    name: str
    answer: str | None
    reasoning: str | None
    requested_model: str | None
    reported_model: str | None
    provider: str | None
    http_status: int | None
    finish_reason: str | None
    usage: dict[str, object] | None
    waited_seconds: float | None
    response_elapsed_seconds: float | None
    reported_prompt_tokens: int | None
    request_messages: tuple[tuple[str, str], ...] | None
    template_kwargs: dict[str, object] | None


class RealModel:
    """Loads tokenizer assets, renders chats and owns the displayed state."""

    def __init__(self) -> None:
        """Start with the course request and no downloaded tokenizer."""
        self._repository: str | None = None
        self._revision: str | None = None
        self._tokenizer: TokenizersBackend | None = None
        self._messages: tuple[tuple[str, str], ...] = _DEFAULT_MESSAGES
        self._sequences: dict[str, _TokenSequence] = {
            "chat": _TokenSequence("Chat, after the model's template", "", ()),
            "text": _TokenSequence("Text alone", "", ()),
        }
        self._current_view: str = "chat"
        self._selected: int | None = None
        self._capture: _Capture | None = None

    @property
    def repository(self) -> str | None:
        """Return the loaded Hugging Face repository, if any."""
        return self._repository

    @property
    def revision(self) -> str | None:
        """Return the loaded revision, if any."""
        return self._revision

    @property
    def messages(self) -> tuple[tuple[str, str], ...]:
        """Return the messages currently shown."""
        return self._messages

    @property
    def current_view(self) -> str:
        """Return the key of the selected token sequence."""
        return self._current_view

    @property
    def selected(self) -> int | None:
        """Return the selected token index, if any."""
        return self._selected

    @property
    def capture(self) -> _Capture | None:
        """Return the currently loaded capture, if any."""
        return self._capture

    @property
    def template_kwargs(self) -> dict[str, object]:
        """Return a copy of the chat-template switches used by this model."""
        return dict(_TEMPLATE_KWARGS)

    def load_model(self, repository: str, revision: str) -> None:
        """Load tokenizer files at a specific revision, without loading weights."""
        if not repository.strip() or not revision.strip():
            raise ModelError("Give both a repository and a revision.")

        try:
            loaded: object = AutoTokenizer.from_pretrained(
                repository,
                revision=revision,
                use_fast=True,
                token=False,
            )
        except (HfHubHTTPError, OSError, ValueError) as error:
            raise ModelError(
                f"Could not load tokenizer {repository}@{revision}: {error}"
            ) from error

        if not isinstance(loaded, TokenizersBackend):
            raise ModelError("The repository did not provide a fast tokenizer.")
        tokenizer: TokenizersBackend = loaded
        if not tokenizer.is_fast:
            raise ModelError("This tokenizer cannot provide token offsets.")

        sequences: dict[str, _TokenSequence] = self._build_sequences(
            tokenizer, self._messages, self._capture
        )
        self._tokenizer = tokenizer
        self._repository = repository
        self._revision = revision
        self._sequences = sequences
        self._selected = None
        if self._current_view not in sequences:
            self._current_view = "chat"

    def set_messages(self, messages: list[tuple[str, str]]) -> None:
        """Replace the chat and compute its views before changing state."""
        if not messages:
            raise ModelError("Give at least one message.")
        if any(not role.strip() for role, _ in messages):
            raise ModelError("Every message needs a non-empty role.")

        new_messages: tuple[tuple[str, str], ...] = tuple(messages)
        sequences: dict[str, _TokenSequence] = self._build_sequences(
            self._tokenizer, new_messages, self._capture
        )
        self._messages = new_messages
        self._sequences = sequences
        self._selected = None

    def load_capture(self, name: str, content: str) -> None:
        """Read a key-free capture and add its answer and reasoning as views."""
        capture: _Capture = self._parse_capture(name, content)
        sequences: dict[str, _TokenSequence] = self._build_sequences(
            self._tokenizer, self._messages, capture
        )
        self._capture = capture
        self._sequences = sequences
        self._selected = None
        if self._current_view not in sequences:
            self._current_view = "chat"

    def select_view(self, key: str) -> None:
        """Select a known token sequence and clear the old selection."""
        if key not in self._sequences:
            raise ModelError(f"There is no view {key!r}.")
        self._current_view = key
        self._selected = None

    def select_token(self, index: int) -> None:
        """Select a token in the current sequence."""
        tokens: tuple[TokenData, ...] = self._sequences[self._current_view].tokens
        if not 0 <= index < len(tokens):
            raise ModelError(
                f"There is no token {index}: this view has {len(tokens)}, "
                "numbered from 0."
            )
        self._selected = index

    def views(self) -> list[tuple[str, str]]:
        """Return the keys and titles of all selectable sequences."""
        return [(key, sequence.title) for key, sequence in self._sequences.items()]

    def text(self) -> str:
        """Return the text of the selected sequence."""
        return self._sequences[self._current_view].text

    def tokens(self) -> tuple[TokenData, ...]:
        """Return the tokens of the selected sequence."""
        return self._sequences[self._current_view].tokens

    def capture_metadata(self) -> dict[str, object]:
        """Return reported capture fields and label local reconstructions."""
        capture: _Capture | None = self._capture
        if capture is None:
            return {}

        local_prompt_tokens: int | None = None
        local_prompt_note: str
        if self._tokenizer is None:
            local_prompt_note = "Load a tokenizer to reconstruct the prompt."
        elif capture.request_messages is None:
            local_prompt_note = "The capture did not record request messages."
        else:
            template_kwargs: dict[str, object] = (
                capture.template_kwargs
                if capture.template_kwargs is not None
                else self.template_kwargs
            )
            try:
                prompt: str = self._render_chat(
                    self._tokenizer, capture.request_messages, template_kwargs
                )
                local_prompt_tokens = len(self._encode(self._tokenizer, prompt))
                local_prompt_note = (
                    "Locally reconstructed with the currently loaded tokenizer; "
                    "not a provider measurement."
                )
            except ModelError as error:
                local_prompt_note = f"Local reconstruction unavailable: {error}"

        return {
            "requested_model": {
                "value": capture.requested_model,
                "source": "recorded request body",
            },
            "reported_model": {
                "value": capture.reported_model,
                "source": "provider response body",
            },
            "provider": {
                "value": capture.provider,
                "source": "hostname parsed from the recorded request URL",
            },
            "http_status": {
                "value": capture.http_status,
                "source": "HTTP response",
            },
            "finish_reason": {
                "value": capture.finish_reason,
                "source": "provider response body",
            },
            "usage": {
                "value": capture.usage,
                "source": "provider response body",
            },
            "elapsed_seconds": {
                "request_total": capture.waited_seconds,
                "response": capture.response_elapsed_seconds,
                "source": "measured locally by the capture program",
            },
            "prompt_tokens": {
                "provider_reported": capture.reported_prompt_tokens,
                "local_reconstruction": local_prompt_tokens,
                "local_reconstruction_note": local_prompt_note,
            },
        }

    def _build_sequences(
        self,
        tokenizer: TokenizersBackend | None,
        messages: tuple[tuple[str, str], ...],
        capture: _Capture | None,
    ) -> dict[str, _TokenSequence]:
        """Build every view in temporary state before a command commits it."""
        plain_text: str = "\n".join(content for _, content in messages)
        if tokenizer is None:
            chat_text = ""
            chat_tokens: tuple[TokenData, ...] = ()
            plain_tokens: tuple[TokenData, ...] = ()
        else:
            chat_text = self._render_chat(tokenizer, messages, self.template_kwargs)
            chat_tokens = self._encode(tokenizer, chat_text)
            plain_tokens = self._encode(tokenizer, plain_text)

        sequences: dict[str, _TokenSequence] = {
            "chat": _TokenSequence(
                "Chat, after the model's template", chat_text, chat_tokens
            ),
            "text": _TokenSequence("Text alone", plain_text, plain_tokens),
        }
        if capture is not None:
            if capture.answer is not None:
                sequences["capture-answer"] = self._make_text_sequence(
                    tokenizer,
                    "Answer (re-tokenized)",
                    capture.answer,
                )
            if capture.reasoning is not None:
                sequences["capture-reasoning"] = self._make_text_sequence(
                    tokenizer,
                    "Reasoning (re-tokenized)",
                    capture.reasoning,
                )
        return sequences

    def _make_text_sequence(
        self,
        tokenizer: TokenizersBackend | None,
        title: str,
        text: str,
    ) -> _TokenSequence:
        """Create a plain-text view, tokenized when a model is loaded."""
        tokens: tuple[TokenData, ...] = (
            () if tokenizer is None else self._encode(tokenizer, text)
        )
        return _TokenSequence(title, text, tokens)

    @staticmethod
    def _render_chat(
        tokenizer: TokenizersBackend,
        messages: tuple[tuple[str, str], ...],
        template_kwargs: Mapping[str, object],
    ) -> str:
        """Render messages with the repository's Jinja chat template."""
        conversation: list[dict[str, str]] = [
            {"role": role, "content": content} for role, content in messages
        ]
        try:
            renderer: Callable[..., object] = tokenizer.apply_chat_template
            text: object = renderer(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
                **dict(template_kwargs),
            )
        except (ValueError, TemplateError) as error:
            raise ModelError(
                f"Could not render the model's chat template: {error}"
            ) from error
        if not isinstance(text, str):
            raise ModelError("The chat template did not return text.")
        return text

    @staticmethod
    def _encode(tokenizer: TokenizersBackend, text: str) -> tuple[TokenData, ...]:
        """Encode without adding markers a second time and preserve offsets."""
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        raw_ids: object = encoded.get("input_ids")
        raw_offsets: object = encoded.get("offset_mapping")
        if not isinstance(raw_ids, list) or not isinstance(raw_offsets, list):
            raise ModelError("The tokenizer did not return token IDs and offsets.")

        ids: list[int] = []
        for token_id in raw_ids:
            if type(token_id) is not int:
                raise ModelError("The tokenizer returned a non-integer token ID.")
            ids.append(token_id)

        offsets: list[tuple[int, int]] = []
        for pair in raw_offsets:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ModelError("The tokenizer returned an invalid token offset.")
            start, end = pair
            if type(start) is not int or type(end) is not int:
                raise ModelError("The tokenizer returned a non-integer token offset.")
            if not 0 <= start <= end <= len(text):
                raise ModelError("The tokenizer returned an offset outside the text.")
            offsets.append((start, end))

        raw_pieces: object = tokenizer.convert_ids_to_tokens(ids)
        if not isinstance(raw_pieces, list) or not all(
            isinstance(piece, str) for piece in raw_pieces
        ):
            raise ModelError("The tokenizer did not return vocabulary entries.")
        if not len(ids) == len(offsets) == len(raw_pieces):
            raise ModelError("The tokenizer returned mismatched token data.")

        special_ids: set[int] = set(tokenizer.all_special_ids)
        special_ids.update(
            token_id
            for token_id, added_token in tokenizer.added_tokens_decoder.items()
            if added_token.special
        )
        tokens: list[TokenData] = []
        for token_id, piece, (start, end) in zip(ids, raw_pieces, offsets, strict=True):
            tokens.append(
                TokenData(
                    id=token_id,
                    piece=piece,
                    text=text[start:end],
                    start=start,
                    end=end,
                    special=token_id in special_ids,
                )
            )
        return tuple(tokens)

    @classmethod
    def _parse_capture(cls, name: str, content: str) -> _Capture:
        """Validate the capture structure and retain only display-safe fields."""
        try:
            parsed: object = json.loads(content)
        except json.JSONDecodeError as error:
            raise ModelError(f"The capture is not valid JSON: {error.msg}.") from error
        cls._validate_json_value(parsed)
        root: Mapping[str, object] = cls._require_mapping(parsed, "capture")

        request: Mapping[str, object] | None = cls._optional_mapping(
            root.get("request"), "request"
        )
        request_body: Mapping[str, object] | None = (
            None
            if request is None
            else cls._optional_mapping(request.get("body"), "request body")
        )
        response: Mapping[str, object] | None = cls._optional_mapping(
            root.get("response"), "response"
        )
        response_body_value: object = None if response is None else response.get("body")
        response_body: Mapping[str, object] | None = (
            response_body_value if isinstance(response_body_value, dict) else None
        )

        choices: object = (
            None if response_body is None else response_body.get("choices")
        )
        choice: Mapping[str, object] | None = None
        if isinstance(choices, list) and choices:
            choice = cls._optional_mapping(choices[0], "first response choice")
        message: Mapping[str, object] | None = (
            None
            if choice is None
            else cls._optional_mapping(choice.get("message"), "message")
        )
        answer: str | None = (
            None if message is None else cls._optional_string(message.get("content"))
        )
        reasoning: str | None = None
        if message is not None:
            reasoning = cls._optional_string(message.get("reasoning_content"))
            if reasoning is None:
                reasoning = cls._optional_string(message.get("reasoning"))

        usage: dict[str, object] | None = (
            None
            if response_body is None
            else cls._copy_optional_mapping(response_body.get("usage"), "usage")
        )
        request_messages: tuple[tuple[str, str], ...] | None = (
            None
            if request_body is None
            else cls._capture_messages(request_body.get("messages"))
        )
        template_kwargs: dict[str, object] | None = (
            None
            if request_body is None
            else cls._copy_optional_mapping(
                request_body.get("chat_template_kwargs"), "chat_template_kwargs"
            )
        )
        reported_prompt_tokens: int | None = None
        if usage is not None:
            prompt_tokens: object = usage.get("prompt_tokens")
            if type(prompt_tokens) is int:
                reported_prompt_tokens = prompt_tokens

        request_url: str | None = (
            None if request is None else cls._optional_string(request.get("url"))
        )
        provider: str | None = (
            None if request_url is None else urlsplit(request_url).hostname
        )

        return _Capture(
            name=name,
            answer=answer,
            reasoning=reasoning,
            requested_model=(
                None
                if request_body is None
                else cls._optional_string(request_body.get("model"))
            ),
            reported_model=(
                None
                if response_body is None
                else cls._optional_string(response_body.get("model"))
            ),
            provider=provider,
            http_status=(
                None
                if response is None
                else cls._optional_int(response.get("status_code"))
            ),
            finish_reason=(
                None
                if choice is None
                else cls._optional_string(choice.get("finish_reason"))
            ),
            usage=usage,
            waited_seconds=cls._optional_float(root.get("waited_seconds")),
            response_elapsed_seconds=(
                None
                if response is None
                else cls._optional_float(response.get("elapsed_seconds"))
            ),
            reported_prompt_tokens=reported_prompt_tokens,
            request_messages=request_messages,
            template_kwargs=template_kwargs,
        )

    @classmethod
    def _capture_messages(cls, value: object) -> tuple[tuple[str, str], ...] | None:
        """Return captured role/content pairs when the request recorded them."""
        if not isinstance(value, list):
            return None
        messages: list[tuple[str, str]] = []
        for item in value:
            message: Mapping[str, object] | None = cls._optional_mapping(
                item, "request message"
            )
            if message is None:
                return None
            role: str | None = cls._optional_string(message.get("role"))
            content: str | None = cls._optional_string(message.get("content"))
            if role is None or content is None:
                return None
            messages.append((role, content))
        return tuple(messages) if messages else None

    @classmethod
    def _validate_json_value(cls, value: object) -> None:
        """Reject JSON values Python cannot safely return as UTF-8 JSON."""
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ModelError(
                    "The capture contains invalid Unicode text."
                ) from error
        elif isinstance(value, float) and not math.isfinite(value):
            raise ModelError("The capture contains a non-finite number.")
        elif isinstance(value, list):
            for item in value:
                cls._validate_json_value(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ModelError("The capture contains an invalid object key.")
                cls._validate_json_value(key)
                cls._validate_json_value(item)

    @staticmethod
    def _require_mapping(value: object, label: str) -> Mapping[str, object]:
        if not isinstance(value, dict):
            raise ModelError(f"The capture's {label} must be a JSON object.")
        return value

    @classmethod
    def _optional_mapping(
        cls, value: object, label: str
    ) -> Mapping[str, object] | None:
        if value is None:
            return None
        return cls._require_mapping(value, label)

    @classmethod
    def _copy_optional_mapping(
        cls, value: object, label: str
    ) -> dict[str, object] | None:
        mapping: Mapping[str, object] | None = cls._optional_mapping(value, label)
        return None if mapping is None else dict(mapping)

    @staticmethod
    def _optional_string(value: object) -> str | None:
        return value if isinstance(value, str) else None

    @staticmethod
    def _optional_int(value: object) -> int | None:
        return value if type(value) is int else None

    @staticmethod
    def _optional_float(value: object) -> float | None:
        if isinstance(value, float):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        return None

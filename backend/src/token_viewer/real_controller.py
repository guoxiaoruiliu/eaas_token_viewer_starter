"""The real controller that translates view commands into model operations."""

from collections.abc import Callable

from token_viewer.controller import CommandError, Controller
from token_viewer.model import ModelError, RealModel, TokenData
from token_viewer.view_models import (
    CaptureView,
    Message,
    TokenizerView,
    TokenView,
    ViewModel,
    ViewOption,
)


class RealController(Controller):
    """Carries out commands on a real tokenizer model and builds view-models."""

    def __init__(self, model: RealModel | None = None) -> None:
        """Create an unloaded model; network access waits for load_model."""
        self._model: RealModel = RealModel() if model is None else model

    def view_model(self) -> ViewModel:
        """Build the page's plain-data contract from current model state."""
        model: RealModel = self._model
        tokens: list[TokenView] = [
            self._token_view(index, token) for index, token in enumerate(model.tokens())
        ]
        selected: TokenView | None = (
            None if model.selected is None else tokens[model.selected]
        )
        capture: CaptureView | None = None
        if model.capture is not None:
            capture = CaptureView(
                name=model.capture.name,
                answer=model.capture.answer,
                reasoning=model.capture.reasoning,
                metadata=model.capture_metadata(),
            )

        tokenizer_view: TokenizerView | None = None
        if model.repository is not None and model.revision is not None:
            tokenizer_view = TokenizerView(
                repository=model.repository,
                revision=model.revision,
                chat_template_kwargs=model.template_kwargs,
            )

        return ViewModel(
            tokenizer=tokenizer_view,
            notice=(
                None
                if tokenizer_view is not None
                else "Load a Hugging Face tokenizer to see real tokens."
            ),
            messages=[
                Message(role=role, content=content) for role, content in model.messages
            ],
            views=[ViewOption(key=key, title=title) for key, title in model.views()],
            current_view=model.current_view,
            text=model.text(),
            tokens=tokens,
            selected=selected,
            capture=capture,
        )

    def load_model(self, repository: str, revision: str) -> ViewModel:
        """Load tokenizer files and render the current messages."""
        return self._carry_out(lambda: self._model.load_model(repository, revision))

    def set_messages(self, messages: list[Message]) -> ViewModel:
        """Pass role/content pairs to the domain model."""
        pairs: list[tuple[str, str]] = [
            (message.role, message.content) for message in messages
        ]
        return self._carry_out(lambda: self._model.set_messages(pairs))

    def load_capture(self, name: str, content: str) -> ViewModel:
        """Parse a provider capture and make its texts selectable."""
        return self._carry_out(lambda: self._model.load_capture(name, content))

    def select_view(self, key: str) -> ViewModel:
        """Select a token sequence."""
        return self._carry_out(lambda: self._model.select_view(key))

    def select_token(self, index: int) -> ViewModel:
        """Select a token from the current sequence."""
        return self._carry_out(lambda: self._model.select_token(index))

    @staticmethod
    def _token_view(index: int, token: TokenData) -> TokenView:
        """Adapt model token data to the API's display type."""
        return TokenView(
            index=index,
            id=token.id,
            piece=token.piece,
            text=token.text,
            start=token.start,
            end=token.end,
            special=token.special,
        )

    def _carry_out(self, operation: Callable[[], None]) -> ViewModel:
        """Translate an expected model refusal into the API's 400 contract."""
        try:
            operation()
        except ModelError as refusal:
            raise CommandError(str(refusal)) from refusal
        return self.view_model()

"""A small terminal view that uses the same controller as the browser."""

import argparse
import io
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from token_viewer.controller import CommandError, Controller
from token_viewer.view_models import Message, ViewModel
from token_viewer.wiring import build_controller

_REPOSITORY: str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
_REVISION: str = "bee7596271d1495f6992ae224aefde4410e816b8"


def main() -> None:
    """Load a tokenizer, show its tokens and allow view/token selection."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Inspect the tokens produced by a Hugging Face chat tokenizer."
    )
    parser.add_argument("--repository", default=_REPOSITORY)
    parser.add_argument("--revision", default=_REVISION)
    parser.add_argument(
        "--messages",
        type=Path,
        help="UTF-8 JSON file containing a list of role/content messages.",
    )
    parser.add_argument(
        "--capture",
        type=Path,
        help="Optional key-free JSON capture to tokenize its answer and reasoning.",
    )
    arguments: argparse.Namespace = parser.parse_args()

    controller = build_controller()
    try:
        view_model: ViewModel = controller.load_model(
            arguments.repository, arguments.revision
        )
        if arguments.messages is not None:
            messages: list[Message] = _read_messages(parser, arguments.messages)
            view_model = controller.set_messages(messages)
        if arguments.capture is not None:
            view_model = controller.load_capture(
                arguments.capture.name,
                _read_utf8(parser, arguments.capture),
            )
        _show(view_model)
        _interact(controller)
    except CommandError as error:
        parser.exit(2, f"token-viewer: {error}\n")


def _read_messages(parser: argparse.ArgumentParser, path: Path) -> list[Message]:
    """Read and validate the same role/content contract used by the API."""
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"Could not read messages from {path}: {error}")
    if not isinstance(value, list):
        parser.error("The messages file must contain a JSON array.")
    try:
        return [Message.model_validate(item) for item in value]
    except ValidationError as error:
        parser.error(f"The messages file does not match the message contract: {error}")


def _read_utf8(parser: argparse.ArgumentParser, path: Path) -> str:
    """Read an optional input file without hiding filesystem or encoding errors."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        parser.error(f"Could not read {path}: {error}")


def _show(view_model: ViewModel) -> None:
    """Draw the current view-model without adding domain behavior."""
    tokenizer = view_model.tokenizer
    if tokenizer is None:
        raise RuntimeError("The controller returned a view-model without a tokenizer.")
    print(f"\n{tokenizer.repository} · revision {tokenizer.revision}")
    print(f"View: {view_model.current_view}; {len(view_model.tokens)} tokens")
    print(f"Text: {view_model.text!r}\n")
    print("Index    ID  Special  Piece                         Text")
    for token in view_model.tokens:
        marker: str = "yes" if token.special else ""
        print(
            f"{token.index:>5} {token.id:>6} {marker:>8}  "
            f"{token.piece!r:<28} {token.text!r} "
            f"[{token.start}:{token.end}]"
        )
    if view_model.selected is not None:
        print(f"\nSelected token: {view_model.selected.model_dump_json()}")
    if view_model.capture is not None:
        print(f"\nCapture: {view_model.capture.name}")
        print(json.dumps(view_model.capture.metadata, indent=2, ensure_ascii=False))


def _interact(controller: Controller) -> None:
    """Offer the same view and token selection commands as the browser."""
    while True:
        command = input("\n[v]iew, [s]elect token, [q]uit: ").strip().lower()
        if command in {"q", "quit"}:
            return
        if command in {"v", "view"}:
            _choose_view(controller)
        elif command in {"s", "select"}:
            _choose_token(controller)
        else:
            print("Choose v, s or q.")


def _choose_view(controller: Controller) -> None:
    """Print available view choices and send one selection command."""
    view_model: ViewModel = controller.view_model()
    for index, option in enumerate(view_model.views):
        print(f"{index}: {option.title} ({option.key})")
    choice: str = input("View number: ").strip()
    try:
        option_index: int = int(choice)
        option = view_model.views[option_index]
    except (ValueError, IndexError):
        print("That is not a view number in the list.")
        return
    try:
        _show(controller.select_view(option.key))
    except CommandError as error:
        print(f"Command refused: {error}")


def _choose_token(controller: Controller) -> None:
    """Send a token selection command and redraw the resulting view-model."""
    choice: str = input("Token index: ").strip()
    try:
        index: int = int(choice)
    except ValueError:
        print("Enter an integer token index.")
        return
    try:
        _show(controller.select_token(index))
    except CommandError as error:
        print(f"Command refused: {error}")

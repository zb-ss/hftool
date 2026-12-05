"""ConfirmScreen — small yes/no modal used before destructive actions."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


class ConfirmScreen(ModalScreen[bool]):
    """Modal asking the user to confirm an action.

    Dismisses with ``True`` when confirmed and ``False`` on cancel/escape.
    The cancel button has initial focus so a stray Enter never confirms.
    """

    BINDINGS = [
        Binding("escape", "answer_no", "Cancel"),
        Binding("n", "answer_no", "No"),
        Binding("y", "answer_yes", "Yes"),
    ]

    DEFAULT_CSS = """
    ConfirmScreen {
        align: center middle;
    }
    #confirm-dialog {
        width: 70;
        height: auto;
        border: round $accent;
        border-title-color: $text;
        border-title-style: bold;
        background: $surface;
        padding: 1 2;
    }
    #confirm-message {
        height: auto;
        margin: 0 0 1 0;
    }
    #confirm-buttons {
        height: auto;
        align: right middle;
    }
    #confirm-buttons > Button {
        margin: 0 0 0 1;
    }
    """

    def __init__(
        self,
        title: str,
        message: str,
        confirm_label: str = "Confirm",
        cancel_label: str = "Cancel",
        destructive: bool = False,
    ) -> None:
        super().__init__()
        self._title = title
        self._message = message
        self._confirm_label = confirm_label
        self._cancel_label = cancel_label
        self._destructive = destructive

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield Static(self._message, id="confirm-message")
            with Horizontal(id="confirm-buttons"):
                yield Button(self._cancel_label, id="confirm-no")
                yield Button(
                    self._confirm_label,
                    id="confirm-yes",
                    variant="error" if self._destructive else "primary",
                )

    def on_mount(self) -> None:
        self.query_one("#confirm-dialog").border_title = self._title
        self.query_one("#confirm-no", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "confirm-yes")

    def action_answer_yes(self) -> None:
        self.dismiss(True)

    def action_answer_no(self) -> None:
        self.dismiss(False)

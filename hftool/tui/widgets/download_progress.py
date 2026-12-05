"""DownloadProgress — hidden-by-default label + progress bar for downloads."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Label, ProgressBar

_GB = 1024 ** 3
_MB = 1024 ** 2


def format_size(num_bytes: int) -> str:
    """Format bytes as GB above 1 GB, MB otherwise."""
    if num_bytes >= _GB:
        return f"{num_bytes / _GB:.2f} GB"
    return f"{num_bytes / _MB:.1f} MB"


class DownloadProgress(Vertical):
    """Download progress display. All methods must run on the UI thread."""

    DEFAULT_CSS = """
    DownloadProgress {
        height: auto;
        padding: 0 1;
    }
    DownloadProgress > Label {
        height: 1;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.display = False
        self._label = ""
        self._active = False

    def compose(self) -> ComposeResult:
        yield Label("", id="dl-label")
        yield ProgressBar(total=None, show_eta=True, id="dl-bar")

    @property
    def active(self) -> bool:
        return self._active

    def start(self, label: str, total_bytes: int = 0) -> None:
        """Show the widget and reset the bar (indeterminate when total is 0)."""
        self._label = label
        self._active = True
        self.query_one("#dl-label", Label).update(label)
        self.query_one("#dl-bar", ProgressBar).update(
            total=total_bytes if total_bytes > 0 else None, progress=0,
        )
        self.display = True

    def advance_to(self, done_bytes: int, total_bytes: int) -> None:
        """Update bar and label with the current byte counts."""
        bar = self.query_one("#dl-bar", ProgressBar)
        if total_bytes > 0:
            bar.update(total=total_bytes, progress=min(done_bytes, total_bytes))
            text = f"{self._label} - {format_size(done_bytes)} / {format_size(total_bytes)}"
        else:
            text = f"{self._label} - {format_size(done_bytes)}"
        self.query_one("#dl-label", Label).update(text)

    def finish(self) -> None:
        """Hide the widget."""
        self._active = False
        self.display = False

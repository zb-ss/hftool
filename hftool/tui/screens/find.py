"""Find screen — search the Hugging Face Hub and install non-catalog models."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    LoadingIndicator,
    Select,
    Static,
    Switch,
)

from hftool.tui.widgets.download_progress import DownloadProgress

FIT_LABELS = {
    "single_gpu": "one GPU",
    "multi_gpu": "across GPUs",
    "cpu_offload": "needs CPU offload",
    "unknown": "?",
    "no_gpu": "no GPU",
}

_ANY = ""


def format_estimate(value: Optional[float]) -> str:
    """Format an estimated GB figure; '?' when unknown."""
    return f"~{value:.1f} GB" if value is not None else "?"


def _selected_value(select: Select) -> Optional[str]:
    """Return the selected string value, or None for blank / 'any'."""
    value = select.value
    if isinstance(value, str) and value != _ANY:
        return value
    return None


class InstallModelScreen(ModalScreen[Optional[Tuple[str, bool]]]):
    """Confirm installing a Hub model and choose its task.

    Dismisses with (task, allow_pickle) or None. A repository without safetensors
    weights is refused unless the pickle override switch is on.
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    DEFAULT_CSS = """
    InstallModelScreen {
        align: center middle;
    }
    #install-dialog {
        width: 80;
        height: auto;
        border: round $accent;
        border-title-color: $text;
        border-title-style: bold;
        background: $surface;
        padding: 1 2;
    }
    #install-dialog > Static {
        height: auto;
        margin: 0 0 1 0;
    }
    #install-warning {
        color: $warning;
    }
    #install-note {
        color: $text-muted;
    }
    #install-pickle-warning {
        color: $error;
    }
    #install-pickle-row {
        height: auto;
        margin: 0 0 1 0;
    }
    #install-buttons {
        height: auto;
        align: right middle;
    }
    #install-buttons > Button {
        margin: 0 0 0 1;
    }
    """

    def __init__(self, hub_model: Any) -> None:
        super().__init__()
        self._hub_model = hub_model

    def compose(self) -> ComposeResult:
        model = self._hub_model
        fit = FIT_LABELS.get(model.fit, "?")
        size = format_estimate(model.size_gb)
        with Vertical(id="install-dialog"):
            yield Static(
                f"[bold]{model.repo_id}[/bold]\n"
                f"Download size: {size}\n"
                f"Licence: {model.license or 'unknown'}\n"
                f"Estimated VRAM: {format_estimate(model.estimated_vram_gb)}  ({fit})",
                id="install-info",
            )
            if model.gated:
                yield Static(
                    "Requires accepting the licence on the Hub and an HF_TOKEN.",
                    id="install-warning",
                )
            yield from self._task_and_pickle_widgets()
            yield Static(
                "Hub models are not verified by hftool. They may not run with the built-in "
                "pipelines, and weights that are not safetensors can execute code when loaded.",
                id="install-note",
            )
            with Horizontal(id="install-buttons"):
                yield Button("Cancel", id="install-cancel")
                yield Button("Install", id="install-confirm", variant="primary")

    def _task_and_pickle_widgets(self) -> ComposeResult:
        from hftool.core.registry import TASK_REGISTRY

        options = [(name, name) for name in sorted(TASK_REGISTRY)]
        preselected = self._hub_model.task if self._hub_model.task in TASK_REGISTRY else Select.NULL
        if self._lacks_safetensors():
            yield Static(
                "This repository has no safetensors weights. Pickle weights execute code "
                "when loaded, so the install is refused unless you allow it below.",
                id="install-pickle-warning",
            )
            with Horizontal(id="install-pickle-row"):
                yield Switch(id="install-allow-pickle")
                yield Label("Allow pickle weights (unsafe)")
        yield Select(
            options,
            prompt="Choose a task",
            value=preselected,
            allow_blank=True,
            id="install-task",
        )

    def on_mount(self) -> None:
        self.query_one("#install-dialog").border_title = "Install from the Hub"
        self._sync_install_button()

    def _lacks_safetensors(self) -> bool:
        return getattr(self._hub_model, "has_safetensors", None) is False

    def _pickle_allowed(self) -> bool:
        if not self._lacks_safetensors():
            return False
        return bool(self.query_one("#install-allow-pickle", Switch).value)

    def _chosen_task(self) -> Optional[str]:
        return _selected_value(self.query_one("#install-task", Select))

    def _sync_install_button(self) -> None:
        blocked = self._lacks_safetensors() and not self._pickle_allowed()
        self.query_one("#install-confirm", Button).disabled = self._chosen_task() is None or blocked

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "install-task":
            self._sync_install_button()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        if event.switch.id == "install-allow-pickle":
            self._sync_install_button()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "install-confirm":
            task = self._chosen_task()
            self.dismiss((task, self._pickle_allowed()) if task else None)
        elif event.button.id == "install-cancel":
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HubSearchScreen(Screen):
    """Search the live Hub and install results as custom models."""

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("i", "install", "Install"),
    ]

    DEFAULT_CSS = """
    HubSearchScreen {
        layout: vertical;
    }
    #find-content {
        padding: 1 2;
        height: 1fr;
    }
    #find-controls {
        height: auto;
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 0 1;
    }
    #find-controls > Input, #find-controls > Select {
        width: 1fr;
    }
    #find-max-size {
        max-width: 14;
    }
    #find-fits-label {
        padding: 1 1 0 1;
        width: auto;
    }
    #find-results {
        height: 1fr;
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
    }
    #find-results:focus {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #find-loading {
        height: 1;
        display: none;
    }
    #find-status {
        height: auto;
        color: $text-muted;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._installing = False
        self._busy = 0
        self._models: dict[str, Any] = {}

    def compose(self) -> ComposeResult:
        from hftool.core.config import get_runtime_setting
        from hftool.core.hub import hub_tags_for_task
        from hftool.core.registry import TASK_REGISTRY

        tasks = [name for name in sorted(TASK_REGISTRY) if hub_tags_for_task(name)]
        task_options = [("Any task", _ANY)] + [(name, name) for name in tasks]
        licenses = list(get_runtime_setting("hub", "license_filters") or [])
        license_options = [("Any licence", _ANY)] + [(name, name) for name in licenses]

        yield Header()
        with Vertical(id="find-content"):
            with Horizontal(id="find-controls"):
                yield Input(placeholder="Search the Hugging Face Hub", id="find-query")
                yield Select(task_options, value=_ANY, allow_blank=False, id="find-task")
                yield Select(license_options, value=_ANY, allow_blank=False, id="find-license")
                yield Input(placeholder="Max GB", id="find-max-size")
                yield Label("Fits my VRAM", id="find-fits-label")
                yield Switch(id="find-fits")
                yield Button("Search", id="find-search", variant="primary")
            yield LoadingIndicator(id="find-loading")
            yield Static("", id="find-status")
            yield DataTable(id="find-results", cursor_type="row")
            yield DownloadProgress(id="find-progress")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#find-controls").border_title = "Search"
        table = self.query_one("#find-results", DataTable)
        table.border_title = "Results"
        table.zebra_stripes = True
        table.add_columns(
            "Repository", "Task", "Size", "Est. VRAM", "Fit", "Licence", "Downloads", "Installed",
        )
        self.query_one("#find-query", Input).focus()

    # -- busy indicator -------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self._busy = max(0, self._busy + (1 if busy else -1))
        self.query_one("#find-loading", LoadingIndicator).display = self._busy > 0

    # -- search ---------------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "find-query":
            self.action_search()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "find-search":
            self.action_search()

    def action_search(self) -> None:
        raw_size = self.query_one("#find-max-size", Input).value.strip()
        max_size: Optional[float] = None
        if raw_size:
            try:
                max_size = float(raw_size)
            except ValueError:
                self.notify("Max size must be a number of GB", severity="error")
                return
            if max_size <= 0:
                self.notify("Max size must be a number of GB", severity="error")
                return
        self._set_busy(True)
        self.query_one("#find-status", Static).update("Searching...")
        self._search(
            self.query_one("#find-query", Input).value.strip(),
            _selected_value(self.query_one("#find-task", Select)),
            _selected_value(self.query_one("#find-license", Select)),
            max_size,
            bool(self.query_one("#find-fits", Switch).value),
        )

    @work(thread=True, exclusive=True, group="find-search")
    def _search(
        self,
        query: str,
        task: Optional[str],
        license_name: Optional[str],
        max_size: Optional[float],
        fits_only: bool,
    ) -> None:
        try:
            from hftool.core.hub import search_hub

            results = search_hub(
                query=query,
                task=task,
                license=license_name,
                max_size_gb=max_size,
                fits_vram_only=fits_only,
            )
        except Exception as error:  # HFToolError and unexpected failures are both shown to the user
            self.app.call_from_thread(self._show_error, str(error))
            return
        self.app.call_from_thread(self._show_results, results)

    def _show_error(self, message: str) -> None:
        self._set_busy(False)
        self.query_one("#find-status", Static).update(f"[red]{_escape(message)}[/red]")

    def _installed_label(self, repo_id: str, revision: Optional[str]) -> str:
        try:
            from hftool.core.download import get_download_status

            status = get_download_status(repo_id, revision)
        except Exception:
            return "?"
        return "yes" if status == "downloaded" else "no"

    def _show_results(self, results: list) -> None:
        self._set_busy(False)
        table = self.query_one("#find-results", DataTable)
        table.clear()
        self._models = {}
        for model in results:
            self._models[model.repo_id] = model
            table.add_row(
                model.repo_id,
                model.task or model.pipeline_tag or "?",
                format_estimate(model.size_gb),
                format_estimate(model.estimated_vram_gb),
                FIT_LABELS.get(model.fit, "?"),
                model.license or "unknown",
                f"{model.downloads:,}",
                self._installed_label(model.repo_id, model.sha),
                key=model.repo_id,
            )
        status = self.query_one("#find-status", Static)
        status.update(f"{len(results)} models" if results else "No models match these filters.")
        if results:
            table.focus()

    # -- install --------------------------------------------------------

    def _selected_repo(self) -> Optional[str]:
        table = self.query_one("#find-results", DataTable)
        if table.row_count == 0:
            return None
        try:
            row_key, _ = table.coordinate_to_cell_key(table.cursor_coordinate)
        except Exception:
            return None
        return str(row_key.value)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_install()

    def action_install(self) -> None:
        if self._installing:
            self.notify("An install is already running", severity="warning")
            return
        repo_id = self._selected_repo()
        if repo_id is None:
            self.notify("No model selected", severity="warning")
            return
        self._installing = True
        self._set_busy(True)
        self._lookup_model(repo_id)

    @work(thread=True, group="find-lookup")
    def _lookup_model(self, repo_id: str) -> None:
        try:
            from hftool.core.hub import get_hub_model

            hub_model = get_hub_model(repo_id)
        except Exception as error:
            self.app.call_from_thread(self._lookup_failed, str(error))
            return
        self.app.call_from_thread(self._confirm_install, hub_model)

    def _lookup_failed(self, message: str) -> None:
        self._installing = False
        self._set_busy(False)
        self.notify(f"Lookup failed: {message}", severity="error")

    def _confirm_install(self, hub_model: Any) -> None:
        self._set_busy(False)

        def _on_result(choice: Optional[Tuple[str, bool]]) -> None:
            if choice is None:
                self._installing = False
                return
            self._start_install(hub_model, choice[0], choice[1])

        self.app.push_screen(InstallModelScreen(hub_model), _on_result)

    def _start_install(self, hub_model: Any, task: str, allow_pickle: bool = False) -> None:
        try:
            from hftool.core.custom_models import add_custom_model

            if allow_pickle:
                add_custom_model(hub_model, task, allow_pickle=True)
            else:
                add_custom_model(hub_model, task)
        except Exception as error:
            self._installing = False
            self.notify(f"Could not register model: {error}", severity="error")
            return
        total = int((hub_model.size_gb or 0) * (1024 ** 3))
        self.query_one("#find-progress", DownloadProgress).start(f"Downloading {hub_model.repo_id}", total)
        self._download(hub_model, task, allow_pickle)

    @work(thread=True, group="find-download")
    def _download(self, hub_model: Any, task: str, allow_pickle: bool = False) -> None:
        progress = self.query_one("#find-progress", DownloadProgress)

        def _report(done: int, total: int) -> None:
            self.app.call_from_thread(progress.advance_to, done, total)

        try:
            from hftool.core.download import download_model_with_progress
            from hftool.core.hub import hub_ignore_patterns

            download_model_with_progress(
                repo_id=hub_model.repo_id,
                size_gb=hub_model.size_gb or 0.0,
                revision=hub_model.sha,
                ignore_patterns=hub_ignore_patterns(hub_model.has_safetensors, allow_pickle),
                progress_callback=_report,
            )
        except Exception as error:
            try:
                from hftool.core.custom_models import remove_custom_model

                remove_custom_model(hub_model.repo_id)
            except Exception:
                pass
            self.app.call_from_thread(self._install_failed, hub_model.repo_id, str(error))
            return
        self.app.call_from_thread(self._install_done, hub_model, task)

    def _install_failed(self, repo_id: str, message: str) -> None:
        self._installing = False
        self.query_one("#find-progress", DownloadProgress).finish()
        self.notify(f"Install of {repo_id} failed: {message}", severity="error")

    def _install_done(self, hub_model: Any, task: str) -> None:
        self._installing = False
        self.query_one("#find-progress", DownloadProgress).finish()
        self.notify(f"Installed {hub_model.repo_id} for {task}. Open the task from Home to run it.")
        table = self.query_one("#find-results", DataTable)
        try:
            column = list(table.columns.keys())[-1]
            table.update_cell(hub_model.repo_id, column, self._installed_label(hub_model.repo_id, hub_model.sha))
        except Exception:
            pass

    def action_back(self) -> None:
        self.app.pop_screen()


def _escape(text: str) -> str:
    """Escape Rich markup brackets in user-visible error text."""
    return text.replace("[", "\\[")

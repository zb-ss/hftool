"""ModelBrowserScreen — browse, download, and delete models across all tasks."""

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, LoadingIndicator, Static

from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.tui.widgets.download_progress import DownloadProgress


class ModelBrowserScreen(Screen):
    """Browse all models across all tasks."""

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("d", "download", "Download"),
        Binding("x", "delete", "Delete"),
        Binding("r", "refresh", "Refresh"),
        Binding("u", "check_updates", "Check updates"),
        Binding("a", "apply_update", "Update"),
    ]

    DEFAULT_CSS = """
    ModelBrowserScreen {
        layout: vertical;
    }
    #models-content {
        padding: 1 2;
        height: 1fr;
    }
    #all-models-table {
        height: 1fr;
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
    }
    #all-models-table:focus {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #models-loading {
        height: 1;
    }
    #models-footer-info {
        height: auto;
        padding: 1 0;
        color: $text-muted;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Update statuses by row key; empty until a check ran.
        self._update_statuses: dict = {}

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="models-content"):
            yield from self._body_widgets()
        yield Footer()

    @staticmethod
    def _body_widgets() -> ComposeResult:
        yield DataTable(id="all-models-table")
        loading = LoadingIndicator(id="models-loading")
        loading.display = False  # shown only while an update check runs
        yield loading
        yield DownloadProgress(id="models-download-progress")
        yield Static("", id="models-footer-info")

    def on_mount(self) -> None:
        self.query_one("#all-models-table").border_title = "Models"
        self._load_all_models()

    def _load_all_models(self) -> None:
        table = self.query_one("#all-models-table", DataTable)
        table.clear(columns=True)
        table.cursor_type = "row"
        table.zebra_stripes = True
        table.add_columns("Task", "Model", "Use", "VRAM", "Catalog", "Local", "License", "Update")

        try:
            from hftool.core.models import get_all_models
            from hftool.core.download import get_model_download_status

            total_downloaded = 0

            for task_name, models in get_all_models().items():
                for short_name, info in models.items():
                    status = get_model_download_status(info)
                    status_display = {
                        "downloaded": "[green]✓ Downloaded[/green]",
                        "partial": "[yellow]~ Partial[/yellow]",
                    }.get(status, "[dim]Not downloaded[/dim]")

                    if status == "downloaded":
                        total_downloaded += 1

                    default_tag = " [cyan]★[/cyan]" if info.is_default else ""
                    table.add_row(
                        task_name,
                        f"{short_name}{default_tag}",
                        info.use_case or "—",
                        f"{info.min_vram_gb:g}+ GB" if info.min_vram_gb is not None else "—",
                        info.status_label,
                        status_display,
                        info.license or "unknown",
                        self._update_label(f"{task_name}/{short_name}"),
                        key=f"{task_name}/{short_name}",
                    )

            footer = self.query_one("#models-footer-info", Static)
            footer.update(
                f"  {total_downloaded} downloaded  ·  Disk: {self._disk_usage_label()}  ·  "
                f"[bold]d[/bold] download  ·  [bold]x[/bold] delete  ·  [bold]r[/bold] refresh  ·  "
                f"[bold]u[/bold] check updates  ·  [bold]a[/bold] update"
            )

        except Exception as e:
            self.notify(f"Error loading models: {e}", severity="error")

    @staticmethod
    def _disk_usage_label() -> str:
        from hftool.core.download import get_models_disk_usage

        try:
            return get_models_disk_usage().get("total_str", "0 B")
        except Exception:
            return "?"

    def _update_label(self, row_key: str) -> str:
        status = self._update_statuses.get(row_key)
        if status is None:
            return ""
        if status.state == "current":
            return "current (pinned)" if status.pinned else "current"
        if status.state == "update_available":
            return "[yellow]update[/yellow]"
        if status.state == "unknown":
            return "unknown"
        return "[red]error[/red]"

    def _get_selected_model(self) -> tuple[str, str] | None:
        table = self.query_one("#all-models-table", DataTable)
        if table.row_count == 0:
            return None
        try:
            row_key, _ = table.coordinate_to_cell_key(table.cursor_coordinate)
            key = str(row_key.value)
            if "/" in key:
                task_name, short_name = key.split("/", 1)
                return task_name, short_name
        except Exception:
            pass
        return None

    def _selected_or_warn(self) -> tuple[str, str] | None:
        selected = self._get_selected_model()
        if not selected:
            self.notify("No model selected", severity="warning")
        return selected

    def _download_running(self) -> bool:
        if self.query_one("#models-download-progress", DownloadProgress).active:
            self.notify("A download is already running", severity="warning")
            return True
        return False

    def action_download(self) -> None:
        selected = self._selected_or_warn()
        if not selected or self._download_running():
            return
        task_name, short_name = selected
        self.notify(f"Downloading {short_name}...")
        self._download_model(task_name, short_name)

    def _progress_reporter(self, progress: DownloadProgress):
        """A byte-count callback that updates the progress widget from a worker thread."""

        def report_progress(done: int, total: int) -> None:
            try:
                self.app.call_from_thread(progress.advance_to, done, total)
            except Exception:
                pass  # Progress display is best effort; never abort the transfer.

        return report_progress

    def _fetch_model_files(self, info, short_name: str, progress: DownloadProgress) -> None:
        from hftool.core.download import download_model_file_with_progress, download_model_with_progress

        self.app.call_from_thread(progress.start, f"Downloading {short_name}", int(info.size_gb * 1024 ** 3))
        download_model_with_progress(
            repo_id=info.repo_id,
            size_gb=info.size_gb,
            pip_dependencies=info.pip_dependencies if info.pip_dependencies else None,
            # Same pin and filters as `hftool download`, so the model is marked complete.
            revision=info.revision,
            ignore_patterns=info.ignore_patterns,
            progress_callback=self._progress_reporter(progress),
        )
        if info.adapter:
            download_model_file_with_progress(
                repo_id=info.adapter.repo_id,
                filename=info.adapter.weight_name,
                size_gb=info.adapter.size_gb,
                revision=info.adapter.revision,
            )

    @work(thread=True)
    def _download_model(self, task_name: str, short_name: str) -> None:
        progress = self.query_one("#models-download-progress", DownloadProgress)
        try:
            from hftool.core.models import get_model_info

            self._fetch_model_files(get_model_info(task_name, short_name), short_name, progress)
            self.app.call_from_thread(self.notify, f"Downloaded {short_name}")
            self.app.call_from_thread(self._load_all_models)
        except Exception as e:
            self.app.call_from_thread(self.notify, f"Download failed: {e}", severity="error")
        finally:
            self.app.call_from_thread(progress.finish)

    def action_delete(self) -> None:
        selected = self._selected_or_warn()
        if selected:
            self._confirm_delete(*selected)

    def _confirm_delete(self, task_name: str, short_name: str) -> None:
        from hftool.core.download import get_model_download_status
        from hftool.core.models import get_model_info

        info = get_model_info(task_name, short_name)
        if get_model_download_status(info) == "not downloaded":
            self.notify("Model is not on disk", severity="warning")
            return

        message = f"Delete {short_name} ({info.size_str}) from disk? This cannot be undone."
        if self._is_custom(info.repo_id):
            message += " It will also be removed from your model list."

        def on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self._delete_model(task_name, short_name)

        self.app.push_screen(
            ConfirmScreen(
                title="Delete model",
                message=message,
                confirm_label="Delete",
                destructive=True,
            ),
            on_confirm,
        )

    @work(thread=True)
    def _delete_model(self, task_name: str, short_name: str) -> None:
        try:
            self._remove_model_files(task_name, short_name)
            self.app.call_from_thread(self._load_all_models)
        except Exception as e:
            self.app.call_from_thread(self.notify, f"Delete failed: {e}", severity="error")

    def _remove_model_files(self, task_name: str, short_name: str) -> None:
        from hftool.core.models import get_model_info
        from hftool.core.download import delete_model
        from hftool.core.custom_models import is_custom_model, remove_custom_model

        info = get_model_info(task_name, short_name)
        was_custom = is_custom_model(info.repo_id)
        if delete_model(info.repo_id):
            if was_custom:
                remove_custom_model(info.repo_id)
            self._update_statuses.pop(f"{task_name}/{short_name}", None)
            self.app.call_from_thread(self.notify, f"Deleted {short_name}")
        else:
            self.app.call_from_thread(self.notify, "Model not found on disk", severity="warning")

    @staticmethod
    def _is_custom(repo_id: str) -> bool:
        from hftool.core.custom_models import is_custom_model

        return is_custom_model(repo_id)

    def action_check_updates(self) -> None:
        loading = self.query_one("#models-loading")
        if loading.display:
            self.notify("An update check is already running", severity="warning")
            return
        loading.display = True
        self._check_updates()

    @work(thread=True, exclusive=True, group="update-check")
    def _check_updates(self) -> None:
        try:
            from hftool.core import updates

            statuses = updates.check_model_updates()
            self.app.call_from_thread(self._apply_check_results, statuses)
        except Exception as e:
            self.app.call_from_thread(self.notify, f"Update check failed: {e}", severity="error")
        finally:
            self.app.call_from_thread(self._hide_loading)

    def _hide_loading(self) -> None:
        self.query_one("#models-loading").display = False

    def _apply_check_results(self, statuses: list) -> None:
        self._update_statuses = {f"{s.task}/{s.key}": s for s in statuses}
        self._load_all_models()
        from hftool.core import updates

        summary = updates.summarize_update_check(statuses)
        self.notify(summary.message, severity=summary.severity)

    def action_apply_update(self) -> None:
        selected = self._selected_or_warn()
        if not selected:
            return
        task_name, short_name = selected
        key = f"{task_name}/{short_name}"
        status = self._update_statuses.get(key)
        if status is None or status.state not in ("update_available", "unknown"):
            self.notify("No update available for this model (press u to check)", severity="warning")
            return
        if self._download_running():
            return
        installed = (status.installed_revision or "unknown")[:8]
        target = (status.target_revision or "unknown")[:8]

        def on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self._update_model(status)

        self.app.push_screen(
            ConfirmScreen(
                title="Update model",
                message=f"Update {key} from {installed} to {target}? Only changed files are downloaded.",
                confirm_label="Update",
            ),
            on_confirm,
        )

    @work(thread=True, group="model-update")
    def _update_model(self, status) -> None:
        progress = self.query_one("#models-download-progress", DownloadProgress)
        try:
            from hftool.core import updates

            self.app.call_from_thread(progress.start, f"Updating {status.key}", 0)
            updates.apply_model_update(status, progress_callback=self._progress_reporter(progress))
            self.app.call_from_thread(self.notify, f"Updated {status.key}")
            self.app.call_from_thread(self.action_check_updates)
        except Exception as e:
            self.app.call_from_thread(self.notify, f"Update failed: {e}", severity="error")
        finally:
            self.app.call_from_thread(progress.finish)

    def action_refresh(self) -> None:
        self._load_all_models()
        self.notify("Refreshed")

    def action_back(self) -> None:
        self.app.pop_screen()

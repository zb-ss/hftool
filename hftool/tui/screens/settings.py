"""SettingsScreen — device, GPU, paths configuration."""

import os
from typing import Any, Dict, Optional

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Input, Label, Select, Static

from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.utils.docker import IMAGE_UPDATE_EXIT_CODE

_OPTIONS = {
    "#device-select": ("auto", "cuda", "mps", "cpu"),
    "#dtype-select": ("auto", "bfloat16", "float16", "float32"),
    "#auto-download-select": ("ask", "yes", "no"),
}


class SettingsScreen(Screen):
    """View and edit hftool settings."""

    _help_texts = {
        "#device-help": "GPU acceleration backend",
        "#dtype-help": "Data type for model weights",
        "#models-dir-help": "Where downloaded models are stored",
        "#auto-download-help": "Whether to auto-download models",
    }

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("ctrl+s", "save", "Save"),
    ]

    DEFAULT_CSS = """
    SettingsScreen {
        layout: vertical;
    }
    #settings-content {
        padding: 1 2;
        height: 1fr;
    }
    #settings-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        height: auto;
    }
    #settings-section:focus-within, #image-section:focus-within {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #image-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        margin: 1 0 0 0;
        height: auto;
    }
    .settings-note {
        color: $text-muted;
        margin: 1 0;
    }
    """

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="settings-content"):
            with Vertical(id="settings-section"):
                yield from self._settings_fields()
            yield from self._image_section()
            yield Static("", id="settings-note", classes="settings-note")
        yield Footer()

    def _help_label(self, name: str) -> ComposeResult:
        yield Label(self._help_texts[f"#{name}-help"], classes="field-help", id=f"{name}-help")

    def _select_field(self, label: str, name: str, default: str) -> ComposeResult:
        yield Label(label, classes="field-label")
        options = [(option, option) for option in _OPTIONS[f"#{name}-select"]]
        yield Select(options, value=default, allow_blank=False, id=f"{name}-select")
        yield from self._help_label(name)

    def _settings_fields(self) -> ComposeResult:
        yield from self._select_field("Device:", "device", "auto")
        yield from self._select_field("Default dtype:", "dtype", "auto")
        yield Label("Models directory:", classes="field-label")
        yield Input(id="models-dir")
        yield from self._help_label("models-dir")
        yield from self._select_field("Auto-download:", "auto-download", "ask")
        yield Button("Save", id="save-settings", variant="success")

    @staticmethod
    def _image_section() -> ComposeResult:
        if not os.environ.get("HFTOOL_IN_DOCKER"):
            return
        with Vertical(id="image-section") as section:
            section.border_title = "Docker image"
            yield Static(os.environ.get("HFTOOL_DOCKER_IMAGE", "unknown"), id="docker-image-name")
            yield Button("Update image", id="update-image")

    def on_mount(self) -> None:
        self.query_one("#settings-section").border_title = "Settings"
        self._load_settings()

    def _load_settings(self) -> None:
        from hftool.core.config import Config

        defaults = Config.get().get_user_config().get("defaults", {})
        self._load_selects(defaults if isinstance(defaults, dict) else {})
        self._load_models_dir(defaults if isinstance(defaults, dict) else {})
        self._show_config_note()

    def _load_selects(self, defaults: Dict[str, Any]) -> None:
        self._set_select("#device-select", "HFTOOL_DEVICE", "#device-help", defaults.get("device"), "auto")
        self._set_select("#dtype-select", "HFTOOL_DTYPE", "#dtype-help", defaults.get("dtype"), "auto")
        auto_dl = defaults.get("auto_download")
        config_auto = "yes" if auto_dl is True else "no" if auto_dl is False else "ask"
        self._set_select(
            "#auto-download-select", "HFTOOL_AUTO_DOWNLOAD", "#auto-download-help", config_auto, "ask"
        )

    def _show_config_note(self) -> None:
        from hftool.core.config import get_user_config_path

        self.query_one("#settings-note", Static).update(
            f"  Saved to {get_user_config_path()}. "
            "HFTOOL_* environment variables and ./.hftool/config.toml override these values."
        )

    @staticmethod
    def _normalise_env(env_name: str, raw: str) -> str:
        value = raw.strip().lower()
        if env_name == "HFTOOL_AUTO_DOWNLOAD":
            if value in ("1", "true", "yes"):
                return "yes"
            if value in ("0", "false", "no"):
                return "no"
            return "ask"
        return value

    def _set_select(
        self, widget_id: str, env_name: str, help_id: str, config_value: Optional[str], fallback: str
    ) -> None:
        select = self.query_one(widget_id, Select)
        env_raw = os.environ.get(env_name)
        value = self._normalise_env(env_name, env_raw) if env_raw else config_value
        select.value = value if value in _OPTIONS[widget_id] else fallback
        if env_raw:
            select.disabled = True
            self._note_override(help_id, env_name)

    def _note_override(self, help_id: str, env_name: str) -> None:
        self.query_one(help_id, Label).update(
            f"{self._help_texts[help_id]} (set by the environment variable {env_name})"
        )

    def _load_models_dir(self, defaults: Dict[str, Any]) -> None:
        field = self.query_one("#models-dir", Input)
        if os.environ.get("HFTOOL_IN_DOCKER"):
            configured = defaults.get("models_dir")
            field.value = (
                os.environ.get("HFTOOL_HOST_MODELS_DIR")
                or (configured if isinstance(configured, str) and configured else None)
                or "~/.hftool/models"
            )
            self.query_one("#models-dir-help", Label).update("Host path. Applies the next time hftool starts.")
            return

        try:
            from hftool.core.download import get_models_dir

            field.value = str(get_models_dir())
        except Exception:
            field.value = "~/.hftool/models"
        if os.environ.get("HFTOOL_MODELS_DIR"):
            field.disabled = True
            self._note_override("#models-dir-help", "HFTOOL_MODELS_DIR")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save-settings":
            event.stop()
            self.action_save()
        elif event.button.id == "update-image":
            event.stop()
            self._request_image_update()

    def _request_image_update(self) -> None:
        features = os.environ.get("HFTOOL_LAUNCHER_FEATURES", "")
        if "image-update" not in features:
            self.notify("Run `hftool docker update` on the host to update the image.", timeout=10)
            return

        def _on_answer(confirmed: Optional[bool]) -> None:
            if confirmed:
                self.app.exit(return_code=IMAGE_UPDATE_EXIT_CODE)

        self.app.push_screen(
            ConfirmScreen(
                title="Update Docker image",
                message="hftool will close, download the newest image and start again. "
                "A running task will be stopped.",
                confirm_label="Update",
            ),
            _on_answer,
        )

    def _collect_values(self) -> Dict[str, Any]:
        """Build the [defaults] update from the enabled fields only."""
        values: Dict[str, Any] = {}
        for widget_id, key in (("#device-select", "device"), ("#dtype-select", "dtype")):
            widget = self.query_one(widget_id, Select)
            if not widget.disabled:
                # Select.BLANK is not the blank sentinel in Textual 8 (Select.NULL is); the
                # selects disallow blanks, and anything that is not a string means "auto".
                is_text = isinstance(widget.value, str) and widget.value != "auto"
                values[key] = widget.value if is_text else None

        auto = self.query_one("#auto-download-select", Select)
        if not auto.disabled:
            values["auto_download"] = {"yes": True, "no": False}.get(auto.value)

        models_dir = self.query_one("#models-dir", Input)
        if not models_dir.disabled:
            text = models_dir.value.strip()
            if text and not text.startswith(("/", "~")):
                raise ValueError("Models directory must be an absolute path (start with / or ~)")
            values["models_dir"] = text or None
        return values

    def action_save(self) -> None:
        try:
            values = self._collect_values()
        except ValueError as e:
            self.notify(str(e), severity="error")
            return
        try:
            from hftool.core.config import save_user_config

            path = save_user_config("defaults", values)
        except Exception as e:
            self.notify(f"Could not save settings: {e}", severity="error")
            return
        self.notify(f"Settings saved to {path}")

    def action_back(self) -> None:
        self.app.pop_screen()

"""TaskScreen — model selection, input, parameters, and generate button."""

import json
import os
from typing import Any, Dict, Optional

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static, TextArea

from hftool.core.config import Config, get_runtime_setting
from hftool.tui.widgets.confirm import ConfirmScreen
from hftool.tui.widgets.file_browser import FilePickerScreen
from hftool.tui.widgets.model_table import ModelTable


class TaskScreen(Screen):
    """Configure and launch a task."""

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("ctrl+g", "generate", "Generate"),
    ]

    DEFAULT_CSS = """
    TaskScreen {
        layout: vertical;
    }
    #task-config {
        padding: 1 2;
        height: 1fr;
    }
    #model-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 0 1 0;
        height: auto;
    }
    #model-section:focus-within {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #input-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 0 1 0;
        height: auto;
    }
    #input-section:focus-within {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #params-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 0 1 0;
        height: auto;
    }
    #params-section:focus-within {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #options-section {
        border: round $accent 40%;
        border-title-color: $text-muted;
        border-title-style: bold;
        padding: 1 2;
        margin: 0 0 1 0;
        height: auto;
    }
    #options-section:focus-within {
        border: round $accent 100%;
        border-title-color: $text;
    }
    #model-options {
        height: auto;
    }
    .option-row {
        height: auto;
    }
    .option-row > Label {
        width: 28;
        padding: 1 1 0 0;
    }
    .option-row > Input {
        width: 1fr;
    }
    #prompt-input {
        height: 5;
    }
    #params-row {
        height: auto;
    }
    #params-row > Input {
        width: 1fr;
        margin: 0 1 0 0;
    }
    #model-details {
        height: auto;
        min-height: 4;
        padding: 1 0 0 0;
        color: $text-muted;
    }
    .file-row {
        height: auto;
    }
    .file-row > Input {
        width: 1fr;
    }
    .file-row > Button {
        width: 12;
        margin: 0 0 0 1;
    }
    #generate-btn {
        dock: bottom;
        width: 100%;
        margin: 1 0 0 0;
    }
    """

    def __init__(self, task_name: str):
        super().__init__()
        self._task_name = task_name

    # Option state: rebound (never mutated) when the highlighted model changes.
    _option_defaults: Dict[str, Any] = {}
    _option_schema: Dict[str, Any] = {}
    _options_model: Optional[str] = None

    _SECTION_TITLES = {
        "#model-section": "Model",
        "#input-section": "Input",
        "#params-section": "Parameters",
        "#options-section": "Model options",
    }

    @property
    def _input_type(self) -> str:
        return self._resolve_input_type(self._task_name)

    @staticmethod
    def _resolve_input_type(task_name: str) -> str:
        try:
            from hftool.core.registry import TASK_ALIASES, get_task_config

            return get_task_config(TASK_ALIASES.get(task_name, task_name)).input_type or "text"
        except Exception:
            return "text"

    def _input_widgets(self) -> ComposeResult:
        if self._input_type in ("image", "audio", "video"):
            with Horizontal(classes="file-row"):
                yield Input(placeholder=f"Input {self._input_type} file", id="input-file")
                yield Button("Browse", id="browse-input")
        if self._input_type in ("text", "image"):
            yield TextArea(id="prompt-input")

    @staticmethod
    def _params_widgets() -> ComposeResult:
        with Horizontal(classes="file-row"):
            yield Input(placeholder="Output path (auto if empty)", id="output-path")
            yield Button("Browse", id="browse-output")
        with Horizontal(id="params-row"):
            yield Input(placeholder="Seed", id="param-seed")
            yield Input(placeholder="Device", id="param-device", value="auto")
            yield Input(placeholder="GPU: auto, all, 0…", id="param-gpu", value="auto")
            yield Input(placeholder="Dtype", id="param-dtype")

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="task-config"):
            yield Label(f"[bold]{self._task_name}[/bold]", classes="section-title")

            with Vertical(id="model-section"):
                yield ModelTable(self._task_name, id="model-table")
                yield Static("", id="model-details")

            with Vertical(id="input-section"):
                yield from self._input_widgets()

            yield Vertical(Vertical(id="model-options"), id="options-section")

            with Vertical(id="params-section"):
                yield from self._params_widgets()

            yield Button("Generate", variant="success", id="generate-btn")
        yield Footer()

    def on_mount(self) -> None:
        for selector, title in self._SECTION_TITLES.items():
            self.query_one(selector).border_title = title
        self.call_after_refresh(self._update_model_details)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Keep operational model information visible while browsing."""
        if event.data_table.id == "model-table":
            self._update_model_details()

    def _update_model_details(self) -> None:
        table = self.query_one("#model-table", ModelTable)
        details = self.query_one("#model-details", Static)
        info = table.get_selected_info()
        self._rebuild_model_options(table.get_selected_model() if info else None, info)
        if info is None:
            details.update("Select a model to see runtime requirements.")
            return
        settings = ", ".join(f"{key}={value}" for key, value in info.inference_defaults.items())
        profile = f" · profile: {info.profile}" if info.profile else ""
        commercial = (
            "commercial use allowed" if info.commercial_use else "non-commercial"
            if info.commercial_use is not None else "commercial terms unknown"
        )
        details.update(
            f"[bold]{info.name}[/bold] · {info.size_str} download{profile}\n"
            f"{info.description}\n"
            f"VRAM min/recommended: {info.min_vram_gb or '?'} / "
            f"{info.recommended_vram_gb or '?'} GB · {info.dtype or 'auto'} · "
            f"{info.license or 'unknown license'} ({commercial})\n"
            f"Defaults: {settings or 'pipeline defaults'}"
        )

    def _rebuild_model_options(self, model_key: Optional[str], info) -> None:
        """Rebuild the option inputs when the highlighted model changes."""
        if model_key is not None and model_key == self._options_model:
            return
        self._options_model = model_key
        container = self.query_one("#model-options", Vertical)
        container.remove_children()
        defaults = {}
        if info is not None:
            defaults = {
                key: value for key, value in info.inference_defaults.items()
                if type(value) in (int, float, str, bool)
            }
        self._option_defaults = defaults
        self._option_schema = dict(info.option_schema) if info is not None else {}
        if not defaults:
            container.mount(Static("This model has no adjustable options."))
            return
        for key, value in defaults.items():
            spec = self._option_schema.get(key)
            label = (spec.label if spec and spec.label else key)
            if spec and spec.choices:
                choices = list(spec.choices)
                if value not in choices:
                    choices.insert(0, value)
                widget = Select(
                    [(str(choice), choice) for choice in choices],
                    value=value, allow_blank=False, name=key, classes="model-option",
                )
            else:
                widget = Input(value=str(value), name=key, classes="model-option")
            container.mount(Horizontal(Label(label), widget, classes="option-row"))

    @staticmethod
    def _parse_option(text: str, default: Any) -> Any:
        if isinstance(default, bool):
            lowered = text.lower()
            if lowered in ("true", "1", "yes"):
                return True
            if lowered in ("false", "0", "no"):
                return False
            raise ValueError(text)
        return type(default)(text)

    def _collect_options(self) -> Optional[Dict[str, Any]]:
        """Return changed option values, or None after notifying a parse error."""
        changed: Dict[str, Any] = {}
        for widget in self.query(".model-option"):
            key = widget.name
            if key not in self._option_defaults:
                continue
            default = self._option_defaults[key]
            if isinstance(widget, Select):
                value = widget.value
            else:
                text = widget.value.strip()
                if not text:
                    continue
                try:
                    value = self._parse_option(text, default)
                except ValueError:
                    self.notify(f"{key} must be a {type(default).__name__}", severity="error")
                    return None
            spec = self._option_schema.get(key)
            error = spec.validate(key, value) if spec else None
            if error:
                self.notify(error, severity="error")
                return None
            if value != default:
                changed[key] = value
        return changed

    def _open_input_picker(self) -> None:
        extensions = (get_runtime_setting("tui", "input_extensions") or {}).get(self._input_type)

        def on_selected(path: str) -> None:
            if path:
                self.query_one("#input-file", Input).value = path

        self.app.push_screen(
            FilePickerScreen(title=f"Select input {self._input_type}", extensions=extensions),
            on_selected,
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handler = {
            "generate-btn": self._launch_generation,
            "browse-input": self._open_input_picker,
            "browse-output": self._open_output_picker,
        }.get(event.button.id)
        if handler:
            handler()

    def _open_output_picker(self) -> None:
        def on_selected(path: str) -> None:
            if path:
                self.query_one("#output-path", Input).value = path

        self.app.push_screen(FilePickerScreen(title="Select Output Location"), on_selected)

    def action_generate(self) -> None:
        self._launch_generation()

    def action_back(self) -> None:
        self.app.pop_screen()

    def _build_input_data(self, prompt: str) -> Optional[str]:
        """Validate the input widgets and return the request input, or None after notifying."""
        if self._input_type == "text":
            if not prompt:
                self.notify("Please enter input text", severity="error")
                return None
            return prompt
        path = self.query_one("#input-file", Input).value.strip()
        if not path:
            self.notify(f"Please select an input {self._input_type} file", severity="error")
            return None
        if not os.path.isfile(path):
            self.notify(f"Input file not found: {path}", severity="error")
            return None
        if self._is_image_to_video():
            return self._image_to_video_input(path, prompt)
        if self._input_type == "image" and prompt:
            return json.dumps({"image": path, "prompt": prompt})
        return path

    def _is_image_to_video(self) -> bool:
        from hftool.core.registry import TASK_ALIASES

        return TASK_ALIASES.get(self._task_name, self._task_name) == "image-to-video"

    def _image_to_video_input(self, path: str, prompt: str) -> Optional[str]:
        """Apply the image-to-video handler's input rule before any download starts."""
        from hftool.tasks.text_to_video import ImageToVideoTask

        payload = {"image": path, "prompt": prompt}
        try:
            _, checked_prompt = ImageToVideoTask._split_image_prompt(payload)
        except ValueError as error:
            self.notify(str(error), severity="error")
            return None
        if not str(checked_prompt).strip():
            self.notify("Image-to-video needs a prompt describing the motion", severity="error")
            return None
        return json.dumps(payload)

    def _build_request(self):
        """Read every widget into a TaskRequest, or return None after notifying about bad input."""
        from hftool.core.executor import TaskRequest

        prompt_areas = self.query("#prompt-input")
        prompt = prompt_areas.first(TextArea).text.strip() if prompt_areas else ""
        input_data = self._build_input_data(prompt)
        if input_data is None:
            return None
        extra_kwargs = self._collect_options()
        if extra_kwargs is None:
            return None
        seed_str = self.query_one("#param-seed", Input).value.strip()
        try:
            seed = int(seed_str) if seed_str else None
        except ValueError:
            self.notify("Seed must be a number", severity="error")
            return None
        return TaskRequest(
            task_name=self._task_name,
            model=self.query_one("#model-table", ModelTable).get_selected_model(),
            input_data=input_data,
            extra_kwargs=extra_kwargs,
            output_path=self.query_one("#output-path", Input).value.strip() or None,
            device=self.query_one("#param-device", Input).value.strip() or "auto",
            gpu=self.query_one("#param-gpu", Input).value.strip() or "auto",
            dtype=self.query_one("#param-dtype", Input).value.strip() or None,
            seed=seed,
        )

    def _launch_generation(self) -> None:
        """Gather parameters and push GenerationScreen."""
        from hftool.core.executor import preview_task

        request = self._build_request()
        if request is None:
            return
        try:
            preview = preview_task(request)
        except Exception as error:
            self.notify(f"Preflight failed: {error}", severity="error")
            return
        if preview.gpu_adequate is False:
            self.notify(
                f"Insufficient live GPU headroom. {preview.gpu_message}",
                severity="error",
                timeout=10,
            )
            return
        self.notify(preview.gpu_message, timeout=6)
        self._start_or_confirm_download(request, preview)

    def _start_or_confirm_download(self, request, preview) -> None:
        """Start generation, asking first when the model must be downloaded."""
        from hftool.tui.screens.generation import GenerationScreen

        if preview.download_status == "downloaded":
            self.app.push_screen(GenerationScreen(request))
            return

        auto = Config.get().get_value("auto_download", default=None, user_only=True)
        if auto is True:
            request.auto_download = True
            self.app.push_screen(GenerationScreen(request))
            return
        if auto is False:
            self.notify("Model is not downloaded. Download it from the Models screen.", severity="error")
            return

        self._confirm_download(request, preview)

    def _confirm_download(self, request, preview) -> None:
        from hftool.tui.screens.generation import GenerationScreen

        def on_confirmed(confirmed: Optional[bool]) -> None:
            if confirmed:
                request.auto_download = True
                self.app.push_screen(GenerationScreen(request))

        self.app.push_screen(
            ConfirmScreen(
                title="Download model",
                message=(
                    f"{preview.model_name} is not downloaded "
                    f"({preview.total_download_gb:.1f} GB). Download it now?"
                ),
                confirm_label="Download",
            ),
            on_confirmed,
        )

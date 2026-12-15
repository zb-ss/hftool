"""Speech-to-text task handler.

Supports Whisper and other ASR models via transformers.
"""

import os
from typing import Any, Dict, Optional
from hftool.tasks.base import BaseTask, AudioInputMixin, consume_seed
from hftool.io.output_handler import save_text
from hftool.utils.errors import HFToolError


class SpeechToTextTask(AudioInputMixin, BaseTask):
    """Handler for speech-to-text (ASR) using transformers.
    
    Supported models:
    - Whisper (openai/whisper-large-v3, whisper-medium, whisper-small)
    - And other ASR models compatible with transformers pipeline
    
    Note: Step-Audio-R1 requires custom vLLM backend and is documented
    as "advanced/experimental" in the README.
    """
    
    # Model-specific default configurations
    MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
        "whisper-large-v3": {
            "chunk_length_s": 30,
            "batch_size": 24,
        },
        "whisper-large": {
            "chunk_length_s": 30,
            "batch_size": 16,
        },
        "whisper-medium": {
            "chunk_length_s": 30,
            "batch_size": 16,
        },
        "whisper-small": {
            "chunk_length_s": 30,
            "batch_size": 16,
        },
    }

    # Options users pass after `--` arrive with the inference kwargs but belong to save_output
    SAVE_TIME_OPTIONS = ("format",)
    # Transcript formats save_output can write
    OUTPUT_FORMATS = ("text", "json", "srt")
    # Output extensions that select a format when none is requested explicitly
    EXTENSION_FORMATS: Dict[str, str] = {".srt": "srt", ".json": "json"}
    # Whisper gives no end time when the audio stops mid-segment; same fallback the voiceover task uses
    SRT_MISSING_END_SECONDS = 5.0

    def __init__(self, device: str = "auto", dtype: Optional[str] = None):
        super().__init__(device, dtype)
        self._model_name: Optional[str] = None

    def _resolve_output_format(self, requested: Any, output_path: Optional[str]) -> str:
        """Pick the transcript format: an explicit value wins, else the output extension, else text."""
        if requested is not None:
            name = str(requested).strip().lower()
            if name not in self.OUTPUT_FORMATS:
                raise HFToolError(
                    f"Unknown transcript format: {requested!r}",
                    suggestion=(
                        "Use text, json or srt (for example: -- --format srt), "
                        "or name the output file .srt or .json."
                    ),
                )
            return name
        extension = os.path.splitext(output_path or "")[1].lower()
        return self.EXTENSION_FORMATS.get(extension, "text")

    def execute(
        self,
        model: str,
        input_data: Any,
        output_path: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """Run the pipeline, moving save-time options out of the inference kwargs."""
        infer_kwargs = dict(kwargs.pop("infer_kwargs", None) or {})
        save_kwargs = dict(kwargs.pop("save_kwargs", None) or {})
        for key in self.SAVE_TIME_OPTIONS:
            # Command-line values (kwargs) win over catalog defaults (infer_kwargs).
            for source in (infer_kwargs, kwargs):
                if key in source:
                    save_kwargs[key] = source.pop(key)
        output_format = self._resolve_output_format(save_kwargs.get("format"), output_path)
        save_kwargs["format"] = output_format
        # Judge the value the pipeline will get: a command-line value wins over a catalog default.
        effective_timestamps = kwargs.get("return_timestamps", infer_kwargs.get("return_timestamps", True))
        if output_format == "srt" and effective_timestamps is False:
            raise HFToolError(
                "SRT output needs timestamps, but return_timestamps is disabled.",
                suggestion="Remove --return_timestamps false, or choose --format text or json.",
            )
        # SRT cues need timestamps; an explicit user value (True, "word", ...) is kept.
        if output_format == "srt" and "return_timestamps" not in kwargs:
            infer_kwargs.setdefault("return_timestamps", True)
        return super().execute(
            model,
            input_data,
            output_path,
            infer_kwargs=infer_kwargs,
            save_kwargs=save_kwargs,
            **kwargs,
        )
    
    def _get_model_config(self, model: str) -> Dict[str, Any]:
        """Get default config for a specific model."""
        model_lower = model.lower()
        
        for key, config in self.MODEL_CONFIGS.items():
            if key.lower() in model_lower:
                return config.copy()
        
        return {"chunk_length_s": 30}
    
    def load_pipeline(self, model: str, **kwargs) -> Any:
        """Load an ASR pipeline.
        
        Args:
            model: HuggingFace model name or local path
            **kwargs: Additional arguments for loading
        
        Returns:
            Loaded transformers pipeline
        """
        from hftool.utils.deps import check_dependencies
        check_dependencies(["transformers", "torch"], extra="with_audio")
        
        from hftool.core.device import detect_device, get_optimal_dtype
        from transformers import pipeline
        import torch
        
        self._model_name = model
        
        # Determine device
        device = self.device if self.device != "auto" else detect_device()
        
        # Determine dtype
        if self.dtype:
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            dtype = dtype_map.get(self.dtype, torch.float16)
        else:
            dtype = get_optimal_dtype(device)
        
        # Load pipeline
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            torch_dtype=dtype,
            device=device if device != "mps" else "cpu",  # MPS support varies
            **kwargs
        )
        
        return pipe
    
    def get_default_kwargs(self) -> Dict[str, Any]:
        """Get default inference kwargs based on loaded model."""
        if self._model_name:
            return self._get_model_config(self._model_name)
        return {}
    
    def run_inference(self, pipeline: Any, audio_path: str, **kwargs) -> Dict[str, Any]:
        """Run ASR inference.
        
        Args:
            pipeline: Loaded ASR pipeline
            audio_path: Path to audio file
            **kwargs: Additional inference arguments
                - return_timestamps: Whether to return word/chunk timestamps
                - chunk_length_s: Chunk length for long audio
                - language: Force specific language
        
        Returns:
            Dict with 'text' key and optionally 'chunks' with timestamps
        """
        consume_seed(kwargs)
        # Get model-specific defaults and merge with kwargs
        defaults = self.get_default_kwargs()
        inference_kwargs = {**defaults, **kwargs}
        
        # Run inference
        result = pipeline(audio_path, **inference_kwargs)
        
        # Normalize output format
        if isinstance(result, str):
            return {"text": result}
        elif isinstance(result, dict):
            return result
        else:
            return {"text": str(result)}
    
    def save_output(self, result: Dict[str, Any], output_path: str, **kwargs) -> str:
        """Save transcription to file.
        
        Args:
            result: Transcription result dict
            output_path: Path to save transcription
            **kwargs: Additional save arguments
                - format: "text", "json" or "srt"; defaults to the format
                  implied by the output extension (.srt, .json), else "text"

        Returns:
            Path to saved file
        """
        import json

        output_format = self._resolve_output_format(kwargs.get("format"), output_path)

        if output_format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
        elif output_format == "srt":
            chunks = result.get("chunks")
            if chunks is None:
                raise HFToolError(
                    "The transcription has no timestamps, so SRT output cannot be written.",
                    suggestion="Do not disable --return_timestamps with --format srt, or choose --format text or json.",
                )
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(self._generate_srt(chunks))
        else:
            # Plain text
            text = result.get("text", str(result))
            return save_text(text, output_path)
        
        return output_path
    
    def _generate_srt(self, chunks: list) -> str:
        """Generate SRT subtitle format from timestamped chunks."""
        srt_lines = []
        cue_number = 0
        previous_end = 0.0

        for chunk in chunks:
            start, end = chunk.get("timestamp") or (None, None)
            if start is None and end is None:
                continue
            if start is None:
                start = previous_end
            if end is None:
                end = start + self.SRT_MISSING_END_SECONDS
            previous_end = end
            cue_number += 1

            text = chunk.get("text", "").strip()

            srt_lines.append(f"{cue_number}")
            srt_lines.append(f"{self._format_srt_time(start)} --> {self._format_srt_time(end)}")
            srt_lines.append(text)
            srt_lines.append("")
        
        return "\n".join(srt_lines)
    
    def _format_srt_time(self, seconds: float) -> str:
        """Format seconds to SRT timestamp format (HH:MM:SS,mmm)."""
        total_ms = int(round(seconds * 1000))
        total_secs, millis = divmod(total_ms, 1000)
        total_mins, secs = divmod(total_secs, 60)
        hours, minutes = divmod(total_mins, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def create_task(device: str = "auto", dtype: Optional[str] = None) -> SpeechToTextTask:
    """Factory function to create a SpeechToTextTask.
    
    Args:
        device: Device to run on ("auto", "cuda", "mps", "cpu")
        dtype: Data type ("bfloat16", "float16", "float32")
    
    Returns:
        Configured SpeechToTextTask instance
    """
    return SpeechToTextTask(device=device, dtype=dtype)

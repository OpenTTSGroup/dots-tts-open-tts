from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# SOAR gives the best voice-cloning quality among the basic TTS checkpoints.
_DEFAULT_MODEL = "dots-studio/dots.tts-soar"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=False,
        extra="ignore",
    )

    # --- Engine (DOTS_* prefix) ----------------------------------------------
    dots_model: Optional[str] = Field(
        default=None,
        description="HF repo id or local path; defaults to dots-studio/dots.tts-soar.",
    )
    dots_device: Literal["auto", "cuda", "cpu"] = "auto"
    dots_cuda_index: int = Field(default=0, ge=0)
    dots_dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    dots_optimize: bool = Field(
        default=False,
        description="torch.compile warmup for faster steady-state inference at the cost of a slower cold start.",
    )
    dots_max_generate_length: int = Field(
        default=500,
        ge=1,
        description="Maximum total audio patch count (prompt + generated).",
    )

    # Optional generation overrides. Leaving these unset lets the checkpoint
    # select its own sampling contract (required by fixed-step artifacts).
    dots_num_steps: Optional[int] = Field(default=None, ge=1, le=64)
    dots_guidance_scale: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    dots_speaker_scale: float = Field(default=1.5, ge=0.0, le=10.0)
    dots_ode_method: Optional[str] = Field(default=None)

    # --- Service-level (no prefix) -------------------------------------------
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    voices_dir: str = "/voices"
    max_input_chars: int = Field(default=8000, ge=1)
    default_response_format: Literal[
        "mp3", "opus", "aac", "flac", "wav", "pcm"
    ] = "mp3"
    max_concurrency: int = Field(default=1, ge=1)
    max_queue_size: int = Field(default=0, ge=0)
    queue_timeout: float = Field(default=0.0, ge=0.0)
    max_audio_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    cors_enabled: bool = False

    @property
    def voices_path(self) -> Path:
        return Path(self.voices_dir)

    @property
    def effective_model(self) -> str:
        return self.dots_model or _DEFAULT_MODEL


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

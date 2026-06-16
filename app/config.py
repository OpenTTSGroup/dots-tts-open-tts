from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# dots.tts ships three checkpoints; the SCA model gives the best voice cloning.
_DEFAULT_MODEL = "rednote-hilab/dots.tts-soar"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=False,
        extra="ignore",
    )

    # --- Engine (DOTS_* prefix) ----------------------------------------------
    dots_model: Optional[str] = Field(
        default=None,
        description="HF repo id or local path; defaults to rednote-hilab/dots.tts-soar.",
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

    # Default generation parameters (overridable per-request).
    dots_num_steps: int = Field(default=10, ge=1, le=64)
    dots_guidance_scale: float = Field(default=1.2, ge=0.0, le=10.0)
    dots_speaker_scale: float = Field(default=1.5, ge=0.0, le=10.0)
    dots_ode_method: str = Field(default="euler")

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

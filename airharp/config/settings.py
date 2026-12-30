"""All tunable values, validated by pydantic and overridable from the environment or a .env file.

Example: AIRHARP_CAMERA__INDEX=1 AIRHARP_SYNTH__DECAY=0.998 uv run main.py
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class CameraSettings(BaseModel):
    index: int = Field(0, ge=0)
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    mirror: bool = True


class TrackingSettings(BaseModel):
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    )
    model_path: Path = ROOT / "models" / "hand_landmarker.task"
    max_hands: int = Field(2, ge=2)
    detection_confidence: float = Field(0.5, ge=0, le=1)
    tracking_confidence: float = Field(0.5, ge=0, le=1)


class HarpSettings(BaseModel):
    scale: tuple[int, ...] = (0, 2, 3, 7, 8)
    note_count: int = Field(24, gt=0)
    base_frequency: float = Field(65.41, gt=0)
    pinch_start: float = Field(0.30, gt=0)
    pinch_release: float = Field(0.50, gt=0)
    release_delay: float = Field(0.25, ge=0)
    builder_hand: Literal["Left", "Right"] = "Right"
    min_length: float = Field(60.0, gt=0)
    min_speed: float = Field(150.0, ge=0)
    full_speed: float = Field(4000.0, gt=0)
    string_edge: float = Field(0.04, ge=0, lt=0.5)
    eraser_radius: float = Field(1.0, gt=0)

    @model_validator(mode="after")
    def check_pinch(self) -> Self:
        if self.pinch_release <= self.pinch_start:
            raise ValueError("pinch_release must be greater than pinch_start")
        return self


class SynthSettings(BaseModel):
    sample_rate: int = Field(44100, gt=0)
    decay: float = Field(0.996, gt=0, lt=1)
    silence: float = Field(1e-3, gt=0, lt=1)
    max_seconds: float = Field(4.0, gt=0)
    min_volume: float = Field(0.15, ge=0, le=1)
    block_size: int = Field(256, gt=0)


class ParticleSettings(BaseModel):
    capacity: int = Field(2500, gt=0)
    per_pluck: int = Field(220, ge=0)
    idle_rate: float = Field(6.0, ge=0)
    draft_rate: float = Field(120.0, ge=0)
    speed: float = Field(260.0, ge=0)
    gravity: float = Field(380.0)
    drag: float = Field(2.2, ge=0)
    lifetime: float = Field(1.1, gt=0)
    streak: float = Field(0.025, ge=0)


class DisplaySettings(BaseModel):
    show_hands: bool = True
    show_panel: bool = True
    show_menu: bool = True


class ComposerSettings(BaseModel):
    """The composer agent talks to any OpenAI-compatible API; it stays off until a model is set.

    Leave base_url empty for OpenAI itself, or point it at another server, such as Ollama at
    http://localhost:11434/v1. max_tokens and reasoning_effort are sent only when set, since
    not every server accepts them; lower effort makes reasoning models answer faster, and
    max_tokens leaves them room to reason or keeps requests under a provider's limits.
    """

    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    max_tokens: int | None = Field(None, gt=0)
    recent_notes: int = Field(32, gt=0)
    max_phrase_notes: int = Field(64, gt=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AIRHARP_",
        env_nested_delimiter="__",
        env_file=ROOT / ".env",
        extra="ignore",
    )

    camera: CameraSettings = CameraSettings()
    tracking: TrackingSettings = TrackingSettings()
    harp: HarpSettings = HarpSettings()
    synth: SynthSettings = SynthSettings()
    particles: ParticleSettings = ParticleSettings()
    display: DisplaySettings = DisplaySettings()
    composer: ComposerSettings = ComposerSettings()

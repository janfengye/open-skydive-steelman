from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dexter_client import MAX_POINTER_TIMEOUT_S, ServerAddress
from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.exceptions import SettingsError as EnvironmentReadError

from open_skydive.agent.model import RESERVED_MODEL_PARAMS
from open_skydive.voice.backends import SpeechBackend

OPENAI_SCHEMES = ("http", "https")
RISING_PAUSES = ("pause_snapshot_ms", "end_pause_ms")


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Timings:
    snapshot_interval_ms: int
    pause_snapshot_ms: int
    end_pause_ms: int
    observe_wait_ms: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        frozen=True,
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
    )

    openai_base_url: str
    openai_api_key: SecretStr
    compact_tokens: PositiveInt = 150_000
    keep_turns: PositiveInt = 4
    model_retries: NonNegativeInt = 2
    max_model_calls: PositiveInt = 2
    lookahead_steps: PositiveInt = 1
    openai_model: str
    openai_model_params: dict[str, Any] = {}
    dexter_server_url: str | None = None
    dexter_pointer_retries: int = Field(4, ge=0)
    dexter_idle_replays: int = Field(3, ge=0)
    dexter_idle_timeout_s: float = Field(0.5, gt=0, le=MAX_POINTER_TIMEOUT_S)
    dexter_pointer_timeout_s: float = Field(2.0, gt=0, le=MAX_POINTER_TIMEOUT_S)
    wait_still_s: float = Field(1.0, gt=0)
    dexter_api_key: SecretStr | None = None
    speech_backend: SpeechBackend = "parakeet"
    speech_model: str = "mlx-community/parakeet-tdt-0.6b-v2"
    listen_shortcut: str = "alt_r"
    snapshot_interval_ms: PositiveInt = 300
    pause_snapshot_ms: PositiveInt = 90
    end_pause_ms: PositiveInt = 700
    observe_wait_ms: PositiveInt = 50
    sessions_dir: Path = Path("tmp/sessions")
    session_idle_s: PositiveInt = 300

    @property
    def timings(self) -> Timings:
        return Timings(
            snapshot_interval_ms=self.snapshot_interval_ms,
            pause_snapshot_ms=self.pause_snapshot_ms,
            end_pause_ms=self.end_pause_ms,
            observe_wait_ms=self.observe_wait_ms,
        )

    @property
    def summary(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"openai_api_key", "dexter_api_key"})

    @classmethod
    def load(cls) -> "Settings":
        try:
            return cls()
        except ValidationError as error:
            raise SettingsError(describe_validation_error(error)) from None
        except EnvironmentReadError as error:
            raise SettingsError(describe_environment_error(error)) from None

    @field_validator("openai_base_url")
    @classmethod
    def require_http_url(cls, value: str) -> str:
        return require_url(value, OPENAI_SCHEMES)

    @field_validator("openai_model", "speech_model", "listen_shortcut")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @field_validator("openai_model_params")
    @classmethod
    def reject_reserved_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = [name for name in RESERVED_MODEL_PARAMS if name in value]
        if reserved:
            raise ValueError(f"must not hold {', '.join(reserved)}")
        return value

    @model_validator(mode="after")
    def require_rising_pauses(self) -> "Settings":
        values = [getattr(self, name) for name in RISING_PAUSES]
        if values != sorted(set(values)):
            raise ValueError(f"{', '.join(RISING_PAUSES)} must rise in this order")
        return self

    @model_validator(mode="after")
    def require_idle_within_timeout(self) -> "Settings":
        if self.dexter_idle_timeout_s > self.dexter_pointer_timeout_s:
            raise ValueError("dexter_idle_timeout_s must be at most dexter_pointer_timeout_s")
        return self

    @model_validator(mode="after")
    def require_dexter_address(self) -> "Settings":
        try:
            if self.dexter_address is None:
                return self
        except ValueError as error:
            raise ValueError(describe_address_error(str(self.dexter_server_url))) from error
        return self

    @property
    def dexter_address(self) -> ServerAddress | None:
        if self.dexter_server_url is None:
            return None
        key = self.dexter_api_key.get_secret_value() if self.dexter_api_key else None
        return ServerAddress(self.dexter_server_url, key)


def describe_address_error(url: str) -> str:
    scheme = urlsplit(url).scheme
    if scheme not in ("ws", "wss", "https"):
        return "dexter_server_url must start with ws://, wss:// or https://"
    if not urlsplit(url).hostname:
        return "dexter_server_url must name a host"
    return "dexter_api_key is required when dexter_server_url starts with https://"


def require_url(value: str, schemes: tuple[str, ...]) -> str:
    try:
        parts = urlsplit(value)
        hostname = parts.hostname
    except ValueError:
        raise ValueError("must be a valid URL") from None
    if parts.scheme not in schemes or not hostname:
        raise ValueError(f"must be a {' or '.join(schemes)} URL with a host")
    return value


def describe_validation_error(error: ValidationError) -> str:
    lines = []
    for item in error.errors(include_input=False, include_url=False):
        field = ".".join(str(part) for part in item["loc"])
        lines.append(f"{field}: {item['msg'].removeprefix('Value error, ')}")
    return "Invalid settings. " + "; ".join(lines)


def describe_environment_error(error: EnvironmentReadError) -> str:
    text = str(error)
    marker = 'field "'
    start = text.find(marker)
    if start < 0:
        return "Invalid settings. An environment value could not be parsed"
    name = text[start + len(marker) :].split('"', 1)[0]
    return f"Invalid settings. {name.lower()}: must be a JSON value"

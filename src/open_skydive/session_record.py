import dataclasses
import hashlib
import json
import logging
import os
import secrets
import threading
import time
import wave
from collections.abc import Callable
from contextvars import ContextVar
from enum import StrEnum
from pathlib import Path
from typing import Any

SUMMARY_FILE = "session.json"
EVENTS_FILE = "events.jsonl"
LOG_FILE = "app.log"
IMAGES_DIR = "images"
POINTER_DIR = "pointer_frames"
AUDIO_DIR = "audio"
IMAGE_NAME_CHARS = 16
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


class EventKind(StrEnum):
    UTTERANCE = "utterance"
    USER_MESSAGE = "user_message"
    USER_MESSAGE_REFUSED = "user_message_refused"
    TASK_OPEN = "task_open"
    TASK_RELEASED = "task_released"
    TASK_END = "task_end"
    DESKTOP_OPEN = "desktop_open"
    DESKTOP_READY = "desktop_ready"
    MESSAGE_ROUTED = "message_routed"
    OBSERVATION = "observation"
    MODEL_REQUEST = "model_request"
    MODEL_REPLY = "model_reply"
    MODEL_ERROR = "model_error"
    MODEL_CANCELLED = "model_cancelled"
    CALL_STARTED = "call_started"
    FIRST_ACTION = "first_action"
    PROPOSAL = "proposal"
    PLAN_CHANGED = "plan_changed"
    ACTION_PROGRESS = "action_progress"
    SCREEN_VERIFIED = "screen_verified"
    REPLY_PARSED = "reply_parsed"
    REPLY_INVALID = "reply_invalid"
    REPLY_REFUSED = "reply_refused"
    ACTIONS_APPLIED = "actions_applied"
    ACTIONS_STREAMED = "actions_streamed"
    CONFIRM_VERDICT = "confirm_verdict"
    VERDICT_READ = "verdict_read"
    TASK_EVENT = "task_event"


@dataclasses.dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None


@dataclasses.dataclass(frozen=True)
class SoundFormat:
    sample_rate: int
    sample_bytes: int


def encode_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot record a value of type {type(value).__name__}")


def add_reported(total: int | None, reported: int | None) -> int | None:
    if reported is None:
        return total
    return reported if total is None else total + reported


def new_session_name() -> str:
    return f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def write_json_atomically(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=encode_value))
    os.replace(temporary, path)


class SessionRecord:
    def __init__(self, folder: Path, summary: dict, clock: Callable[[], float]) -> None:
        folder.mkdir(parents=True)
        (folder / IMAGES_DIR).mkdir()
        (folder / AUDIO_DIR).mkdir()
        self.folder = folder
        self._clock = clock
        self._lock = threading.Lock()
        self._usage: dict[str, dict[str, int | None]] = {}
        self._summary = {**summary, "started_at": clock(), "ended_at": None, "usage": self._usage}
        write_json_atomically(folder / SUMMARY_FILE, self._summary)

    def event(self, kind: EventKind, **fields: Any) -> None:
        line = json.dumps({"t": self._clock(), "kind": kind, **fields}, default=encode_value)
        with self._lock, (self.folder / EVENTS_FILE).open("a") as events:
            events.write(line + "\n")

    def add_usage(self, purpose: str, usage: Usage) -> None:
        with self._lock:
            totals = self._usage.setdefault(
                purpose,
                {"requests": 0, **{field.name: None for field in dataclasses.fields(Usage)}},
            )
            totals["requests"] = add_reported(totals["requests"], 1)
            for field in dataclasses.fields(Usage):
                totals[field.name] = add_reported(totals[field.name], getattr(usage, field.name))
            write_json_atomically(self.folder / SUMMARY_FILE, self._summary)

    def image(self, jpeg: bytes) -> str:
        name = f"{hashlib.sha256(jpeg).hexdigest()[:IMAGE_NAME_CHARS]}.jpg"
        path = self.folder / IMAGES_DIR / name
        with self._lock:
            if not path.exists():
                path.write_bytes(jpeg)
        return f"{IMAGES_DIR}/{name}"

    def audio(self, utterance_id: int, pcm: bytes, sound_format: SoundFormat) -> str:
        name = f"{AUDIO_DIR}/utterance_{utterance_id}.wav"
        with self._lock, wave.open(str(self.folder / name), "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(sound_format.sample_bytes)
            sound.setframerate(sound_format.sample_rate)
            sound.writeframes(pcm)
        return name

    def close(self) -> None:
        with self._lock:
            self._summary["ended_at"] = self._clock()
            write_json_atomically(self.folder / SUMMARY_FILE, self._summary)


call_fields: ContextVar[dict] = ContextVar("call_fields")


@dataclasses.dataclass(frozen=True)
class TaskRecord:
    session: SessionRecord
    task_id: str

    def event(self, kind: EventKind, **fields: Any) -> None:
        self.session.event(kind, task=self.task_id, **(call_fields.get({}) | fields))

    def add_usage(self, purpose: str, usage: Usage) -> None:
        self.session.add_usage(purpose, usage)

    def image(self, jpeg: bytes) -> str:
        return self.session.image(jpeg)

    @property
    def pointer_dir(self) -> Path:
        return self.session.folder / POINTER_DIR / self.task_id


class Sequences:
    def __init__(
        self,
        sessions_dir: Path,
        idle_s: float,
        summary: dict,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sessions_dir = sessions_dir
        self._idle_s = idle_s
        self._summary = summary
        self._clock = clock
        self._current: SessionRecord | None = None
        self._log_handler: logging.Handler | None = None
        self._last_activity = 0.0

    def touch(self, *, busy: bool) -> SessionRecord:
        now = self._clock()
        if self._current is not None and not busy and now - self._last_activity > self._idle_s:
            self.close()
        if self._current is None:
            self._current = self._open()
        self._last_activity = now
        return self._current

    def close(self) -> None:
        if self._current is None:
            return
        record, self._current = self._current, None
        self._detach_log()
        record.close()

    def _open(self) -> SessionRecord:
        record = SessionRecord(self._sessions_dir / new_session_name(), self._summary, self._clock)
        handler = logging.FileHandler(record.folder / LOG_FILE)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logging.getLogger().addHandler(handler)
        self._log_handler = handler
        return record

    def _detach_log(self) -> None:
        handler, self._log_handler = self._log_handler, None
        if handler is not None:
            logging.getLogger().removeHandler(handler)
            handler.close()

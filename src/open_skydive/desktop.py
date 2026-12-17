from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

from dexter_adapter_mac.desktop import resolve_key
from dexter_client import (
    DEFAULT_TAKEOVER_S as TAKEOVER_S,
)
from dexter_client import (
    Action,
    Adapter,
    Batch,
    BatchEnded,
    BatchHeld,
    BatchStatus,
    CaptureRestarted,
    Change,
    Click,
    DexterSession,
    Drag,
    EditResult,
    Ended,
    Event,
    Frame,
    ImageLimits,
    Key,
    Move,
    Pointer,
    Refusal,
    RefusalReason,
    Report,
    Scroll,
    ServerAddress,
    StaleFrame,
    StateChanged,
    StepEnded,
    StepsNotPlayed,
    StepStatus,
    Type,
    Wait,
    open_session,
)
from PIL import Image, ImageChops
from pydantic import BaseModel
from vla_client.screen import WindowInfo
from vla_client.session import EndRule, LinkLoss, Phase, PointerEnd, PointerHow, SessionState
from vla_protocol import Rect

from open_skydive.agent.reply import DesktopAction, Edit
from open_skydive.pointer import (
    Attempt,
    PointerAdapter,
    PointerResult,
    intersection,
    window_rect,
)

if TYPE_CHECKING:
    from open_skydive.agent.reply import Look, Submit

logger = logging.getLogger(__name__)

GATE_POLL_S = 0.05
WAIT_POLL_S = 0.1
SCREEN_NOISE = 24
SCREEN_CHANGE_SHARE = 0.01
BATCH_ENDED_DURING_CHECK = "The batch ended during the check. Verify the current screen."
HELD_DURING_REPLY = "The batch is held at {}. Nothing after it was added. Check the current screen."
TYPING_HOLD = "the user typing"
QUESTION_HOLD = "an answer to the question"
APPROVED = "approved"
REJECTED = "rejected"
POINTER_READY = "ready"
CANCELLED = "cancelled"
IMAGE_TOKEN_SIDE = 28
IMAGE_MAX_SIDE = 2576
IMAGE_MAX_TOKENS = 4784
REFUSAL_REASONS = {
    RefusalReason.PLAYING: "it is playing now",
    RefusalReason.ENDED: "it already ended",
}
UNDONE_POINTER_ENDS = (PointerHow.IMPOSSIBLE, PointerHow.TIMED_OUT, PointerHow.RELEASED)
StepState = Literal["queued", "playing", "done", "failed", "stopped"]
ENDED_STATES: dict[StepStatus, StepState] = {
    StepStatus.DONE: "done",
    StepStatus.FAILED: "failed",
    StepStatus.STOPPED: "stopped",
}


EVENT_TEXT: dict[type[Event], Callable[[Any], str]] = {
    StateChanged: lambda event: event.state.shown(),
    CaptureRestarted: lambda event: event.restart.shown(),
    StepsNotPlayed: lambda event: f"queued steps did not play: {', '.join(event.ids)}",
}


def tool_of(model: type[BaseModel]) -> str:
    return get_args(model.model_fields["tool"].annotation)[0]


class ActionRefused(ValueError):
    pass


@contextmanager
def refusing_bad_actions() -> Generator[None]:
    try:
        yield
    except ValueError as error:
        raise ActionRefused(f"Nothing ran. {error}") from error


class PointerFailed(Exception):
    def __init__(self, instruction: str, end: PointerResult) -> None:
        self.end = end
        reason = "without a press or scroll" if end.how is PointerHow.COMPLETE else end.how.value
        if end.details:
            reason += f", {end.details}"
        super().__init__(f"the pointer ended {reason} after {end.seconds:g} s: {instruction}")


class ActionHold:
    def __init__(self) -> None:
        self.reasons: set[str] = set()
        self.guard = threading.Lock()
        self.released = threading.Event()
        self.released.set()

    def hold(self, reason: str) -> None:
        with self.guard:
            self.reasons.add(reason)
            self.released.clear()

    def release(self, reason: str) -> None:
        with self.guard:
            self.reasons.discard(reason)
            if not self.reasons:
                self.released.set()

    def wait(self, stopped: threading.Event) -> None:
        while not self.released.wait(GATE_POLL_S):
            if stopped.is_set():
                raise ActionHeld(f"the batch stopped while held for {', '.join(self.reasons)}")


class ActionHeld(Exception):
    pass


@dataclass(frozen=True)
class HeldPointer(Pointer):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)
    idle_s: float = field(kw_only=True)
    view: Rect
    window: int | None = field(kw_only=True)
    timeout_retries: int = field(kw_only=True)
    idle_replays: int = field(kw_only=True)

    def run(self, controls, stopped: threading.Event) -> PointerEnd:
        left = {PointerHow.TIMED_OUT: self.timeout_retries, PointerHow.COMPLETE: self.idle_replays}
        seconds = 0.0
        while True:
            self.hold.wait(stopped)
            if stopped.is_set():
                return PointerEnd(PointerHow.STOPPED, seconds)
            end = self.attempt(controls, stopped)
            seconds += end.seconds
            if end.how not in left or end.details or not left[end.how]:
                break
            left[end.how] -= 1
            logger.info(
                "pointer %s retry after %s without input, %d retries left for this outcome",
                self.id,
                end.how.value,
                left[end.how],
            )
        return self.finish(PointerResult(end.how, seconds, end.details))

    def attempt(self, controls, stopped: threading.Event) -> PointerResult:
        area = self.view
        if self.window is not None:
            current = window_rect(controls.desktop.list_windows(), self.window)
            area = intersection(current, area)
        attempt = Attempt(stopped, self.idle_s, area)
        controls.desktop.attempt = attempt
        try:
            end = controls.session.play_pointer(
                self.instruction, area, self.timeout_s, attempt, self.end
            )
        except Exception as error:
            if attempt.details():
                raise RuntimeError(f"{error}, {attempt.details()}") from error
            raise
        finally:
            controls.desktop.attempt = None
        how = PointerHow.TIMED_OUT if attempt.expired and not stopped.is_set() else end.how
        return PointerResult(how, end.seconds, attempt.details())

    def finish(self, end: PointerResult) -> PointerEnd:
        if end.how in UNDONE_POINTER_ENDS:
            raise PointerFailed(self.instruction, end)
        if end.how is PointerHow.COMPLETE and not end.details:
            raise PointerFailed(self.instruction, end)
        return end


@dataclass(frozen=True)
class HeldClick(Click):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldDrag(Drag):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldMove(Move):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldScroll(Scroll):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldType(Type):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldKey(Key):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        super().run(controls, stopped)


@dataclass(frozen=True)
class HeldWait(Wait):
    hold: ActionHold = field(kw_only=True, compare=False, repr=False)
    still_s: float = field(kw_only=True)

    def run(self, controls, stopped: threading.Event) -> None:
        self.hold.wait(stopped)
        deadline = time.monotonic() + self.seconds
        last = controls.session.frame(None)
        changed_at = None
        while not stopped.wait(min(WAIT_POLL_S, max(0.0, deadline - time.monotonic()))):
            now = time.monotonic()
            if now >= deadline:
                return
            frame = controls.session.frame(None)
            if screen_changed(last, frame):
                last, changed_at = frame, now
            elif changed_at is not None and now - changed_at >= self.still_s:
                return


def screen_changed(before: bytes, after: bytes) -> bool:
    if before == after:
        return False
    first = Image.open(io.BytesIO(before)).convert("L")
    second = Image.open(io.BytesIO(after)).convert("L")
    difference = ImageChops.difference(first, second)
    changed = sum(difference.histogram()[SCREEN_NOISE + 1 :])
    return changed > SCREEN_CHANGE_SHARE * difference.width * difference.height


class ApprovalStale(Exception):
    pass


class ConfirmDeclined(Exception):
    pass


class Gate:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.decided = threading.Event()
        self.verdict: str | None = None

    def decide(self, verdict: str) -> None:
        with self.lock:
            if self.verdict is not None:
                raise ApprovalStale(f"the request is already {self.verdict}")
            self.verdict = verdict
            self.decided.set()

    def cancel(self) -> None:
        with self.lock:
            if self.verdict is None:
                self.verdict = CANCELLED
                self.decided.set()

    def require_waiting(self) -> None:
        with self.lock:
            if self.verdict is not None:
                raise ApprovalStale(f"the request is already {self.verdict}")

    def waiting(self) -> bool:
        with self.lock:
            return self.verdict is None

    def wait(self, stopped: threading.Event) -> str:
        while not self.decided.wait(GATE_POLL_S):
            if stopped.is_set():
                self.cancel()
        with self.lock:
            return str(self.verdict)


@dataclass(frozen=True)
class ConfirmedAction(Action):
    question: str
    effect: str
    action: Action
    gate: Gate
    tool: ClassVar[str] = "confirm"

    def run(self, controls, stopped: threading.Event) -> object:
        verdict = self.gate.wait(stopped)
        if verdict != APPROVED:
            raise ConfirmDeclined(f"the user did not approve: {self.question}")
        if stopped.is_set():
            raise ConfirmDeclined(f"the batch stopped before it ran: {self.question}")
        return self.action.run(controls, stopped)


@dataclass(frozen=True)
class ConfirmRequest:
    step_id: str
    question: str
    effect: str
    display: Rect
    action: ConfirmedAction


@dataclass(frozen=True)
class BatchStep:
    id: str
    label: str
    state: StepState


@dataclass(frozen=True)
class PointerProblem:
    phase: Phase
    text: str


@dataclass(frozen=True)
class Observation:
    fetch_frame: Callable[[], Frame]
    display: Rect
    running: bool
    active: str | None
    pending: tuple[str, ...]
    held: str | None
    results: tuple[str, ...]
    refusals: tuple[str, ...]
    playing_line: str
    queued_lines: tuple[str, ...]
    pointer: str
    pointer_problem: PointerProblem | None = None
    confirming: ConfirmRequest | None = None
    steps: tuple[BatchStep, ...] = ()
    windows: tuple[WindowInfo, ...] = ()
    batch_size: int = 0

    @property
    def pointer_ready(self) -> bool:
        return self.pointer == POINTER_READY

    @cached_property
    def frame(self) -> Frame:
        return self.fetch_frame()

    def capture(self) -> Frame:
        return self.frame

    @property
    def jpeg(self) -> bytes:
        return self.frame.jpeg

    @property
    def key(self) -> str:
        confirming = None
        if self.confirming is not None:
            confirming = [self.confirming.step_id, self.confirming.question]
        parts = [
            hashlib.sha256(self.jpeg).hexdigest(),
            self.running,
            self.active,
            list(self.pending),
            [(w.id, w.label, w.rect.to_map()) for w in self.windows],
            self.held,
            list(self.queued_lines),
            self.pointer,
            [[step.id, step.label, step.state] for step in self.steps],
            confirming,
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    @property
    def state(self) -> str:
        lines = [
            f"pointer: {self.pointer}",
            f"batch: {self.batch_line()}",
            f"playing: {self.playing_line}",
        ]
        lines += [f"queued: {line}" for line in self.queued_lines]
        if self.confirming is not None:
            lines.append(
                f"waiting for the user to approve {self.confirming.step_id}: "
                f"{self.confirming.question} Effect if approved: {self.confirming.effect}"
            )
        lines += [f"result: {line}" for line in self.results]
        lines += [f"refused: {line}" for line in self.refusals]
        area = self.frame.rect
        shown = (
            "the whole screen"
            if area == self.display
            else f"only the area {area.w}x{area.h} points at ({area.x}, {area.y}), enlarged"
        )
        lines.append(
            f"frame: {self.frame.width}x{self.frame.height} pixels, {shown}. x and y of click, "
            "drag, move and scroll are pixels of this frame"
        )
        lines.extend(
            f"window {w.id}: {json.dumps(w.label,ensure_ascii=False)} at {w.rect}"
            for w in self.windows
        )
        return "\n".join(lines)

    def batch_line(self) -> str:
        if self.held is not None:
            return f"held at {self.held}. Rewrite it, remove it or stop the batch"
        return "running" if self.running else "none running"


ACTION_TEXT = {
    "pointer": lambda a: f"pointer {a.instruction!r}",
    "click": lambda a: f"click {a.button} x{a.count} at ({a.x}, {a.y})",
    "drag": lambda a: f"drag from ({a.x}, {a.y}) to ({a.to_x}, {a.to_y})",
    "move": lambda a: f"move to ({a.x}, {a.y})",
    "scroll": lambda a: f"scroll {a.notches} notches at ({a.x}, {a.y})",
    "type": lambda a: f"type {a.text!r}",
    "press_key": lambda a: f"press_key {'+'.join(a.keys)}",
    "wait": lambda a: f"wait {a.seconds:g} s",
    "confirm": lambda a: f"confirm {a.question!r}, then {describe_action(a.action)}",
}


STEP_LABELS = {
    "pointer": lambda a: a.instruction,
    "click": lambda a: f"{'Right-click' if a.button == 'right' else 'Click'} at {a.x}, {a.y}"
    + (f" {a.count} times" if a.count > 1 else ""),
    "drag": lambda a: f"Drag from {a.x}, {a.y} to {a.to_x}, {a.to_y}",
    "move": lambda a: f"Move the pointer to {a.x}, {a.y}",
    "scroll": lambda a: f"Scroll {'down' if a.notches < 0 else 'up'} at {a.x}, {a.y}",
    "type": lambda a: f'Type "{a.text}"',
    "press_key": lambda a: "Press " + " + ".join(a.keys),
    "wait": lambda a: f"Wait {a.seconds:g} s",
    "confirm": lambda a: step_label(a.action),
}


def step_label(action: DesktopAction) -> str:
    if action.tool not in STEP_LABELS:
        raise ValueError(f"unknown action tool {action.tool!r}")
    return STEP_LABELS[action.tool](action)


def describe_action(action: DesktopAction) -> str:
    if action.tool not in ACTION_TEXT:
        raise ValueError(f"unknown action tool {action.tool!r}")
    return ACTION_TEXT[action.tool](action)


def pointer_line(state: SessionState) -> str:
    if state.phase is Phase.READY:
        return POINTER_READY
    return f"unavailable, {state.shown()}"


def report_lines(observation: Observation) -> list[str]:
    lines = [f"result: {line}" for line in observation.results]
    return lines + [f"refused: {line}" for line in observation.refusals]


def pointer_problem(state: SessionState) -> PointerProblem | None:
    if state.phase is Phase.READY or state.detail is None:
        return None
    return PointerProblem(
        state.phase,
        f"Dexter is unavailable, so the agent clicks by pixel for now: {state.detail}",
    )


def refusal_line(refusal: Refusal) -> str:
    line = f"{refusal.kind} {refusal.id}: {REFUSAL_REASONS[refusal.reason]}"
    return f"{line}. Give it a new id to play it again" if refusal.kind == "set" else line


def point_size_limits(display: Rect) -> ImageLimits:
    tiles_w = math.ceil(display.w / IMAGE_TOKEN_SIDE)
    tiles_h = math.ceil(display.h / IMAGE_TOKEN_SIDE)
    return ImageLimits(
        shown_side=max(display.w, display.h),
        max_side=min(max(tiles_w, tiles_h) * IMAGE_TOKEN_SIDE, IMAGE_MAX_SIDE),
        max_tokens=min(tiles_w * tiles_h, IMAGE_MAX_TOKENS),
        token_side=IMAGE_TOKEN_SIDE,
    )


def area_of(look: Look, frame: Frame) -> Rect:
    frame.point(look.x, look.y)
    frame.point(look.x + look.w - 1, look.y + look.h - 1)
    scale_x = frame.rect.w / frame.width
    scale_y = frame.rect.h / frame.height
    left = round(look.x * scale_x)
    top = round(look.y * scale_y)
    right = round((look.x + look.w) * scale_x)
    bottom = round((look.y + look.h) * scale_y)
    return Rect(
        frame.rect.x + left,
        frame.rect.y + top,
        max(right - left, 1),
        max(bottom - top, 1),
    )


class Desktop:
    def __init__(
        self,
        adapter: Adapter,
        address: ServerAddress | None,
        pointer_timeout_s: float,
        idle_timeout_s: float,
        pointer_retries: int,
        idle_replays: int,
        wait_still_s: float,
    ) -> None:
        self.wait_still_s = wait_still_s
        self.pointer_retries = pointer_retries
        self.idle_replays = idle_replays
        self.pointer_timeout_s = pointer_timeout_s
        self.idle_timeout_s = idle_timeout_s
        self.adapter = PointerAdapter(adapter)
        self.address = address
        self.guard = threading.RLock()
        self.session: DexterSession | None = None
        self.closed = False
        self.batch: Batch | None = None
        self.batches: list[Batch] = []
        self.described: dict[str, str] = {}
        self.labels: dict[str, str] = {}
        self.unread_events: list[Event] = []
        self.reader = threading.Lock()
        self.gates: list[Gate] = []
        self.holds = ActionHold()
        self.looking: tuple[Rect, Rect] | None = None

    def open(self) -> None:
        with self.guard:
            if self.closed or self.session is not None:
                raise RuntimeError("a desktop opens once and cannot open after close")
        session = open_session(
            self.adapter,
            self.address,
            prompt=None,
            takeover_s=TAKEOVER_S,
            link_loss=LinkLoss.KEEP_LOCAL,
        )
        with self.guard:
            self.session = session
            closed = self.closed
        if closed:
            session.close()
            raise RuntimeError("the desktop was closed while it opened")

    def close(self) -> None:
        logger.info("desktop close")
        with self.guard:
            self.closed = True
            session = self.session
        self.cancel_gates()
        if session is not None:
            session.close()

    def hold_keyboard(self) -> None:
        self.holds.hold(TYPING_HOLD)

    def release_keyboard(self) -> None:
        self.holds.release(TYPING_HOLD)

    def hold_for_question(self) -> None:
        self.holds.hold(QUESTION_HOLD)

    def release_for_answer(self) -> None:
        self.holds.release(QUESTION_HOLD)

    def cancel_gates(self) -> None:
        with self.guard:
            gates = list(self.gates)
        for gate in gates:
            gate.cancel()

    def stop_batch(self) -> None:
        logger.info("desktop stop")
        session = self.require_open()
        self.cancel_gates()
        session.stop()

    def approve(self, request: ConfirmRequest, prepare: Callable[[], None]) -> None:
        gate = request.action.gate
        gate.require_waiting()
        prepare()
        if self.require_open().displays()[0] != request.display:
            raise ApprovalStale("the display changed after the question was shown")
        gate.decide(APPROVED)

    def reject(self, request: ConfirmRequest) -> None:
        request.action.gate.decide(REJECTED)
        self.stop_batch()

    def confirm_request(self, session: DexterSession, report: Report) -> ConfirmRequest | None:
        if report.active is None:
            return None
        action = report.active.step.action
        if not isinstance(action, ConfirmedAction) or not action.gate.waiting():
            return None
        return ConfirmRequest(
            step_id=report.active.step.id,
            question=action.question,
            effect=action.effect,
            display=session.displays()[0],
            action=action,
        )

    def view_of(self, display: Rect) -> Rect:
        with self.guard:
            looking = self.looking
        if looking is not None and looking[0] == display:
            return looking[1]
        return display

    def look(self, look: Look | None, observation: Observation) -> None:
        session = self.require_open()
        display = session.displays()[0]
        with refusing_bad_actions():
            if display != observation.display:
                raise StaleFrame
            view = None if look is None else area_of(look, observation.frame)
        with self.guard:
            self.looking = None if view is None else (display, view)

    def batch_finished(self) -> bool:
        with self.guard:
            batch = self.batch
        return batch is None or batch.progress().status not in (
            BatchStatus.RUNNING,
            BatchStatus.HELD,
        )

    def observe(self, wait_s: float) -> Observation:
        if not wait_s >= 0:
            raise ValueError(f"the wait must be zero or more seconds, got {wait_s!r}")
        if not self.reader.acquire(blocking=False):
            raise RuntimeError("an observation is already reading the reports")
        try:
            return self.read_observation(wait_s)
        finally:
            self.reader.release()

    def read_observation(self, wait_s: float) -> Observation:
        session = self.require_open()
        report = session.report(wait_s)
        with self.guard:
            events = self.unread_events + list(report.events)
            self.unread_events = []
        results = self.read_results(events)
        try:
            return self.build_observation(session, report, events, results)
        except BaseException:
            with self.guard:
                self.unread_events = events + self.unread_events
            raise

    def build_observation(
        self, session: DexterSession, report: Report, events: list[Event], results: list[str]
    ) -> Observation:
        refusals = [refusal_line(e) for e in events if isinstance(e, Refusal)]
        held = None if report.held is None else report.held.id
        display = session.displays()[0]
        view = self.view_of(display)
        observation = Observation(
            fetch_frame=lambda: session.frame(view, limits=point_size_limits(display)),
            display=display,
            running=report.held is None and (report.active is not None or bool(report.pending)),
            active=None if report.active is None else report.active.step.id,
            pending=tuple(step_id for step_id in report.pending if step_id != held),
            held=held,
            results=tuple(results),
            refusals=tuple(refusals),
            playing_line=self.playing_line(report),
            queued_lines=tuple(self.text_of(i) for i in report.pending if i != held),
            pointer=pointer_line(report.state),
            pointer_problem=pointer_problem(report.state),
            confirming=self.confirm_request(session, report),
            steps=self.steps_of(report, held),
            windows=session.windows(),
            batch_size=0 if self.batch is None else len(self.batch.ids),
        )
        if observation.results or observation.refusals or not observation.running:
            observation.capture()
        return observation

    def steps_of(self, report: Report, held: str | None) -> tuple[BatchStep, ...]:
        with self.guard:
            playing = [] if report.active is None else [report.active.step.id]
            queued = [step_id for step_id in report.pending if step_id != held]
            return tuple(
                BatchStep(
                    step_id, self.labels[step_id], "playing" if step_id in playing else "queued"
                )
                for step_id in playing + queued
            )

    def board(self) -> tuple[BatchStep, ...]:
        with self.guard:
            batches = list(self.batches)
            labels = dict(self.labels)
        states: dict[str, StepState] = {}
        for batch in batches:
            progress = batch.progress()
            for result in progress.results:
                states[result.id] = ENDED_STATES[result.status]
            if progress.active is not None:
                states[progress.active.step.id] = "playing"
            for step in progress.pending:
                states[step.id] = "queued"
        return tuple(
            BatchStep(step_id, labels[step_id], state) for step_id, state in states.items()
        )

    def playing_line(self, report: Report) -> str:
        active = report.active
        if active is None:
            return "nothing"
        return f"{active.step.id} {self.text_of(active.step.id)} for {active.seconds:.1f} s"

    def read_results(self, events: list[Event]) -> list[str]:
        lines: list[str] = []
        for index, event in enumerate(events):
            try:
                if isinstance(event, Ended):
                    raise event.error
                if isinstance(event, Refusal):
                    continue
                lines.append(self.event_line(event))
            except BaseException:
                with self.guard:
                    self.unread_events = events[:index] + events[index + 1 :] + self.unread_events
                raise
        return lines

    def event_line(self, event: Event) -> str:
        if isinstance(event, StepEnded):
            return self.ended_line(event)
        if type(event) not in EVENT_TEXT:
            raise TypeError(f"no text for the event {event!r}")
        return EVENT_TEXT[type(event)](event)

    def ended_line(self, event: StepEnded) -> str:
        result = event.result
        what = f"{result.id} {self.text_of(result.id)}"
        match result.status:
            case StepStatus.DONE if isinstance(result.value, PointerResult):
                return f"{what}: {result.value.how.value} after {result.value.seconds:g} s, {result.value.details}"
            case StepStatus.DONE:
                return f"{what}: done"
            case StepStatus.STOPPED:
                return f"{what}: stopped"
            case StepStatus.FAILED:
                held = ". The batch is held at this step" if event.held else ""
                return f"{what}: failed: {result.error}{held}"
        raise ValueError(f"unknown step status {result.status!r}")

    def apply_check(
        self, reply: Edit, observation: Observation, *, keep_hold: bool = False
    ) -> Edit:
        with refusing_bad_actions():
            actions = self.convert(self.require_open(), reply.set_, observation)
            change = Change(tuple(actions), tuple(reply.remove))
            with self.guard:
                if self.batch is None:
                    raise ActionRefused("The batch ended. Verify the current screen.")
                return self.edit_batch(self.batch, change, reply, keep_hold=keep_hold)

    def apply(self, reply: Submit | Edit, observation: Observation) -> None:
        logger.info("desktop apply %s", reply.kind)
        match reply.kind:
            case "submit":
                self.submit_actions(reply.actions, observation)
            case "edit":
                self.apply_check(reply, observation)
            case _:
                raise TypeError(f"apply takes a submit or an edit, got {reply.kind!r}")

    def submit_actions(self, replies: list[DesktopAction], observation: Observation) -> None:
        session = self.require_open()
        with refusing_bad_actions():
            actions = self.convert(session, replies, observation)
            with self.guard:
                self.start_batch(session.submit(actions))
                self.describe(replies)

    def append_actions(self, replies: list[DesktopAction], observation: Observation) -> None:
        session = self.require_open()
        with refusing_bad_actions():
            actions = self.convert(session, replies, observation)
            with self.guard:
                batch = self.batch
                if batch is None:
                    raise ActionRefused("The batch ended. Verify the current screen.")
                try:
                    result = batch.edit(Change(tuple(actions), ()), keep_hold=True)
                except BatchHeld as error:
                    raise ActionRefused(HELD_DURING_REPLY.format(error.step_id)) from error
                except BatchEnded as error:
                    if batch.progress().status is not BatchStatus.COMPLETE:
                        raise ActionRefused(BATCH_ENDED_DURING_CHECK) from error
                    self.start_batch(session.submit(actions))
                    self.describe(replies)
                    return
                self.accept_edit(result, Edit(kind="edit", set=replies))

    def start_batch(self, batch: Batch) -> None:
        with self.guard:
            self.batch = batch
            self.batches.append(batch)

    def edit_batch(self, batch: Batch, change: Change, reply: Edit, *, keep_hold: bool) -> Edit:
        try:
            result = batch.edit(change, keep_hold=keep_hold)
        except BatchHeld as error:
            raise ActionRefused(HELD_DURING_REPLY.format(error.step_id)) from error
        except BatchEnded as error:
            raise ActionRefused(BATCH_ENDED_DURING_CHECK) from error
        return self.accept_edit(result, reply)

    def accept_edit(self, result: EditResult, reply: Edit) -> Edit:
        refused = {item.id for item in result.refused}
        accepted = [item for item in reply.set_ if item.id not in refused]
        removed = [key for key in reply.remove if key not in refused]
        if not accepted and not removed:
            raise ActionRefused(
                "The steps have already started or ended. Check the current screen."
            )
        self.describe(accepted)
        return reply.model_copy(update={"set_": accepted, "remove": removed})

    def text_of(self, step_id: str) -> str:
        with self.guard:
            return self.described[step_id]

    def describe(self, replies: list[DesktopAction]) -> None:
        for reply in replies:
            self.described[reply.id] = describe_action(reply)
            self.labels[reply.id] = step_label(reply)

    def convert(
        self, session: DexterSession, replies: list[DesktopAction], observation: Observation
    ) -> list[Action]:
        display = session.displays()[0]
        tools = [reply.action.tool if reply.tool == "confirm" else reply.tool for reply in replies]
        state = session.state()
        if "pointer" in tools and state.phase is not Phase.READY:
            raise ValueError(
                f"The pointer is {pointer_line(state)}. "
                "Use click, drag, move and scroll at pixels of the current frame."
            )
        if any(tool in COORDINATE_TOOLS for tool in tools) and display != observation.display:
            raise StaleFrame
        actions = [convert_action(reply, observation.frame, display, self) for reply in replies]
        with self.guard:
            self.gates += [a.gate for a in actions if isinstance(a, ConfirmedAction)]
        return actions

    def require_open(self) -> DexterSession:
        with self.guard:
            session = self.session
        if session is None:
            raise RuntimeError("the desktop is not open")
        return session


ACTION_MODELS = get_args(get_args(DesktopAction)[0])
COORDINATE_TOOLS = frozenset(
    tool_of(model)
    for model in ACTION_MODELS
    if "x" in model.model_fields or "area" in model.model_fields
)


def pointer_view(reply, frame: Frame, display: Rect, desktop: Desktop) -> Rect:
    area = display if reply.area is None else area_of(reply.area, frame)
    if reply.window is not None:
        intersection(window_rect(desktop.require_open().windows(), reply.window), area)
    return area


ACTIONS = {
    "pointer": lambda r, f, d, desktop: HeldPointer(
        r.instruction,
        pointer_view(r, f, d, desktop),
        window=r.window,
        idle_s=desktop.idle_timeout_s,
        timeout_s=desktop.pointer_timeout_s,
        timeout_retries=desktop.pointer_retries,
        idle_replays=desktop.idle_replays,
        end=EndRule.STATUS,
        id=r.id,
        hold=desktop.holds,
    ),
    "click": lambda r, f, d, desktop: HeldClick(
        f.point(r.x, r.y), r.button, r.count, id=r.id, hold=desktop.holds
    ),
    "drag": lambda r, f, d, desktop: HeldDrag(
        f.point(r.x, r.y), f.point(r.to_x, r.to_y), id=r.id, hold=desktop.holds
    ),
    "move": lambda r, f, d, desktop: HeldMove(f.point(r.x, r.y), id=r.id, hold=desktop.holds),
    "scroll": lambda r, f, d, desktop: HeldScroll(
        f.point(r.x, r.y), r.notches, id=r.id, hold=desktop.holds
    ),
    "type": lambda r, f, d, desktop: HeldType(r.text, id=r.id, hold=desktop.holds),
    "press_key": lambda r, f, d, desktop: HeldKey(known_keys(r.keys), id=r.id, hold=desktop.holds),
    "wait": lambda r, f, d, desktop: HeldWait(
        r.seconds, id=r.id, hold=desktop.holds, still_s=desktop.wait_still_s
    ),
    "confirm": lambda r, f, d, desktop: ConfirmedAction(
        r.question,
        describe_action(r.action),
        convert_action(r.action, f, d, desktop),
        Gate(),
        id=r.id,
    ),
}


def known_keys(keys: list[str]) -> list[str]:
    for key in keys:
        resolve_key(key)
    return keys


def convert_action(reply: DesktopAction, frame: Frame, display: Rect, desktop: Desktop) -> Action:
    if reply.tool not in ACTIONS:
        raise ValueError(f"unknown action tool {reply.tool!r}")
    return ACTIONS[reply.tool](reply, frame, display, desktop)

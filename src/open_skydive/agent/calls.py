from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from open_skydive.agent.plan import Resolution

if TYPE_CHECKING:
    from collections.abc import Iterable

    from open_skydive.agent.conversation import Instruction
    from open_skydive.agent.model import ModelReply
    from open_skydive.agent.plan import Conflict, Snapshot
    from open_skydive.agent.reply import DesktopAction, Edit, Submit
    from open_skydive.desktop import ConfirmRequest, Observation

SUPERSEDED_NOTE = "A newer instruction took this request's place."


class Route(StrEnum):
    VERDICT = "verdict"
    SPOKEN_VERDICT = "spoken_verdict"
    ANSWER = "answer"
    INSTRUCTION = "instruction"


@dataclass(frozen=True)
class Message:
    instruction: Instruction
    question_id: str | None


@dataclass(frozen=True)
class Confirm:
    question_id: str
    request: ConfirmRequest


def observation_fields(observation: Observation) -> dict:
    confirming = observation.confirming
    return {
        "running": observation.running,
        "pending": observation.pending,
        "held": observation.held,
        "results": observation.results,
        "refusals": observation.refusals,
        "steps": observation.steps,
        "confirming": None if confirming is None else confirming.question,
    }


@dataclass
class Call:
    id: int
    seq: int
    base: Snapshot
    observation: Observation
    state: str
    messages: list[dict]
    feedback: int
    owed: bool
    conflicts: list[Conflict] | None
    for_speech: bool
    lookahead: tuple[str, ...] = ()
    taken: dict[str, DesktopAction] = field(default_factory=dict)
    failure: str | None = None
    declined: bool = False
    superseded: bool = False
    future: asyncio.Task[ModelReply] | None = None

    resolution: Resolution = Resolution.REFUSED
    first_action: bool = False

    @property
    def fields(self) -> dict:
        return {"call_id": self.id, "instruction_seq": self.seq}

    @property
    def checking(self) -> bool:
        return self.observation.running

    @property
    def gives_way_to_speech(self) -> bool:
        if self.future is None or self.future.done():
            return False
        return not (self.for_speech or self.taken or self.owed or self.superseded)


@dataclass
class CallOutput:
    call: Call
    prefix: Submit | Edit | None = None
    handled: asyncio.Event = field(default_factory=asyncio.Event)


def ended_batch_checks(calls: Iterable[Call]) -> list[Call]:
    return [
        call
        for call in calls
        if call.gives_way_to_speech and not (call.observation.running or call.observation.held)
    ]


def progress_checks(calls: Iterable[Call]) -> list[Call]:
    return [c for c in calls if c.checking and c.gives_way_to_speech and not c.conflicts]


def check_to_supersede(calls: Iterable[Call]) -> Call | None:
    candidates = [call for call in calls if call.gives_way_to_speech]
    return max(candidates, key=lambda call: (not call.conflicts, call.id), default=None)

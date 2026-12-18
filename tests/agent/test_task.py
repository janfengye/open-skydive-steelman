import asyncio
import importlib.util
import json
import sys
import threading
import time
from dataclasses import dataclass, replace
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import dexter_client.session as session_module
import pytest
from dexter_client import ServerAddress, StaleFrame, UserTookControl
from vla_client.session import Phase, PointerHow

import open_skydive.agent.task as task_module
from open_skydive.agent.conversation import Conversation, Instruction
from open_skydive.agent.event import PointerNotices, TaskEvent
from open_skydive.agent.model import ModelError, ModelReply, Verdict, VerdictReading
from open_skydive.agent.reply import Edit, load_prompt, parse_reply, reply_schema
from open_skydive.desktop import (
    HELD_DURING_REPLY,
    ActionRefused,
    BatchStep,
    Desktop,
    PointerProblem,
)
from open_skydive.settings import Timings

OBSERVE_WAIT_MS = 1
CONDITION_WAIT_S = 10.0
CONDITION_POLL_S = 0.005
TIMINGS = Timings(
    snapshot_interval_ms=300,
    pause_snapshot_ms=90,
    end_pause_ms=700,
    observe_wait_ms=OBSERVE_WAIT_MS,
)

FAKES = Path(__file__).resolve().parents[2] / "dexter" / "tests" / "client"
ADDRESS = ServerAddress("ws://127.0.0.1:8765/ws", None)

GOAL = [{"id": "goal", "item": "Write title", "instruction_ids": ["1"], "done": False}]
ACTION_A = {
    "id": "a",
    "plan_item_id": "goal",
    "tool": "pointer",
    "instruction": "Click the title field",
}
ACTION_B = {"id": "b", "plan_item_id": "goal", "tool": "type", "text": "Draft"}
ACTION_C = {"id": "c", "plan_item_id": "goal", "tool": "type", "text": "Agenda"}

TEXTS = {
    "continue": {"kind": "continue"},
    "stop_batch": {"kind": "stop_batch"},
    "say": {"kind": "say", "text": "The title field is open."},
    "finish": {
        "kind": "finish",
        "plan": [dict(GOAL[0], done=True)],
        "text": "The title is Agenda.",
    },
    "ask": {"kind": "ask", "text": "Which title should I use?", "choices": ["Draft", "Agenda"]},
    "submit_ab": {"kind": "submit", "plan": GOAL, "actions": [ACTION_A, ACTION_B]},
    "submit_a": {"kind": "submit", "plan": GOAL, "actions": [ACTION_A]},
    "edit_b": {"kind": "edit", "plan": GOAL, "set": [ACTION_B], "remove": []},
    "edit_c": {"kind": "edit", "plan": GOAL, "set": [ACTION_C], "remove": []},
    "edit_a": {"kind": "edit", "plan": GOAL, "set": [ACTION_A], "remove": []},
    "say_look": {
        "kind": "say",
        "text": "Checking the style.",
        "look": {"x": 10, "y": 20, "w": 30, "h": 40},
    },
    "submit_look": {
        "kind": "submit",
        "plan": GOAL,
        "actions": [ACTION_A],
        "look": {"x": 10, "y": 20, "w": 30, "h": 40},
    },
    "edit_remove": {"kind": "edit", "plan": GOAL, "set": [ACTION_B], "remove": ["gone"]},
}


def instruction(text):
    return Instruction(f"i-{text}", text, None)


def text_of(name):
    if name == "invalid":
        return "this is not a JSON object"
    return json.dumps(TEXTS[name])


def reply_of(name):
    return parse_reply(text_of(name))


CAPTURE_THREADS = []


@dataclass
class Observation:
    screen: str = "idle"
    running: bool = False
    pending: tuple = ()
    results: tuple = ()
    refusals: tuple = ()
    held: str | None = None
    pointer_problem: PointerProblem | None = None
    pointer_ready: bool = False
    confirming: object = None
    steps: tuple = ()
    active: str | None = None
    batch_size: int = 0

    @property
    def key(self):
        return f"{self.screen}|{self.running}|{self.pending}|{self.held}"

    @property
    def state(self):
        CAPTURE_THREADS.append(threading.current_thread())
        return f"{self.screen} results={self.results} refusals={self.refusals}"

    @property
    def jpeg(self):
        CAPTURE_THREADS.append(threading.current_thread())
        return b"jpeg"


class FakeDesktop:
    def __init__(self):
        self.calls = []
        self.edits = []
        self.current = Observation()
        self.results = ()
        self.refusals = ()
        self.apply_error = None
        self.observe_error = None
        self.close_error = None
        self.observe_wait = 0
        self.open_gate = None
        self.close_gate = None
        self.is_open = False
        self.looks = []
        self.look_error = None
        self.waits = []
        self.verdicts = []
        self.reader = threading.Lock()

    def open(self):
        self.calls.append("open")
        if self.open_gate is not None:
            self.open_gate.wait(2)
        self.is_open = True

    def batch_finished(self):
        return not self.current.running and self.current.held is None

    def observe(self, wait_s):
        if not self.reader.acquire(blocking=False):
            raise RuntimeError("an observation is already reading the reports")
        try:
            return self.read(wait_s)
        finally:
            self.reader.release()

    def read(self, wait_s):
        self.waits.append(wait_s)
        time.sleep(self.observe_wait)
        if self.observe_error is not None:
            raise self.observe_error
        observation = replace(self.current, results=self.results, refusals=self.refusals)
        self.results = ()
        self.refusals = ()
        self.calls.append("observe")
        return observation

    def show(
        self,
        running,
        pending=(),
        results=(),
        refusals=(),
        held=None,
        steps=(),
        confirming=None,
        active=None,
        batch_size=0,
    ):
        self.current = Observation(
            running=running,
            pending=pending,
            held=held,
            steps=steps,
            confirming=confirming,
            active=active,
            batch_size=batch_size,
        )
        self.results = results
        self.refusals = refusals

    def apply_check(self, reply, observation, *, keep_hold=False):
        self.refuse_if_held(keep_hold=keep_hold)
        self.apply(reply, observation)
        return reply

    def refuse_if_held(self, *, keep_hold):
        if keep_hold and self.current.held is not None:
            raise ActionRefused(HELD_DURING_REPLY.format(self.current.held))

    def apply(self, reply, observation):
        if self.apply_error is not None:
            raise self.apply_error
        self.calls.append(("apply", reply))
        if reply.kind == "edit":
            self.edits.append(reply)
        if reply.kind == "submit":
            self.current = Observation(running=True, pending=tuple(a.id for a in reply.actions))

    def submit_actions(self, actions, observation):
        if self.apply_error is not None:
            raise self.apply_error
        self.calls.append(("submit_actions", [a.id for a in actions]))
        self.current = Observation(running=True, pending=tuple(a.id for a in actions))

    def append_actions(self, actions, observation):
        if self.apply_error is not None:
            raise self.apply_error
        self.refuse_if_held(keep_hold=True)
        self.calls.append(("append_actions", [a.id for a in actions]))
        self.edits.append(Edit(kind="edit", set=actions))
        pending = self.current.pending + tuple(a.id for a in actions)
        self.current = Observation(running=True, pending=pending)

    def board(self):
        return self.current.steps

    def streamed(self):
        return [
            call
            for call in self.calls
            if isinstance(call, tuple) and call[0] in ("submit_actions", "append_actions")
        ]

    def look(self, look, observation):
        if self.look_error is not None:
            raise self.look_error
        self.looks.append(look)

    def approve(self, request, prepare):
        prepare()
        self.verdicts.append(("approve", request))

    def reject(self, request):
        self.verdicts.append(("reject", request))

    def hold_for_question(self):
        self.calls.append("hold_for_question")

    def release_for_answer(self):
        self.calls.append("release_for_answer")

    def stop_batch(self):
        if not self.is_open:
            raise RuntimeError("the desktop is not open")
        self.calls.append("stop_batch")

    def close(self):
        self.calls.append("close")
        if self.close_gate is not None:
            self.close_gate.wait(2)
        if self.close_error is not None:
            raise self.close_error

    def releases(self):
        return [call for call in self.calls if call in ("stop_batch", "close")]

    def applied(self):
        return [call[1] for call in self.calls if isinstance(call, tuple) and call[0] == "apply"]


class FakeConversation:
    def __init__(self):
        self.pending_summary = None
        self.users = []
        self.replies = []
        self.states = []
        self.user_counts = []
        self.version = 0

    def add_user(self, text, question_id):
        self.users.append((text, question_id))
        self.version += 1

    def add_instruction(self, instruction, seq):
        self.add_user(instruction.text, None)

    def add_answer(self, instruction, question_id, seq):
        self.add_user(instruction.text, question_id)

    def add_reply(self, reply, state=None):
        self.replies.append(reply.text)
        self.version += 1

    def messages(self, state, jpeg):
        self.states.append(state)
        self.user_counts.append(len(self.users))
        return [{"state": state, "users": len(self.users)}]


class ScriptedModel:
    def __init__(self):
        self.requests = []
        self.purposes = []
        self.waiting = []
        self.cancelled = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.log = []
        self.reasoning = ()
        self.summary = asyncio.Event()
        self.histories = []
        self.summary_error = None
        self.summary_cancelled = False
        self.wrap = None
        self.on_texts = []
        self.readings = {}
        self.verdict_reads = []

    async def read_verdict(self, question, answer):
        self.verdict_reads.append((question, answer))
        return self.readings[answer]

    async def summarize(self, history):
        self.histories.append(history)
        try:
            await self.summary.wait()
        except asyncio.CancelledError:
            self.summary_cancelled = True
            raise
        if self.summary_error:
            raise self.summary_error
        return "Draw circles"

    async def complete(self, messages, purpose, on_text=None):
        self.requests.append(messages)
        self.purposes.append(purpose)
        self.on_texts.append(on_text)
        reply = asyncio.get_running_loop().create_future()
        self.waiting.append(reply)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            text = await reply
            if self.wrap is not None:
                return self.wrap(text)
            return ModelReply(text, self.reasoning)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.in_flight -= 1

    async def aclose(self):
        self.log.append("aclose")

    def next_waiting(self):
        return next(future for future in self.waiting if not future.done())

    def release(self, text):
        self.next_waiting().set_result(text)

    def fail(self, error):
        self.next_waiting().set_exception(error)


class Harness:
    def __init__(
        self, record, desktop=None, conversation=None, real=False, max_calls=99, lookahead_steps=1
    ):
        self.desktop = FakeDesktop() if desktop is None else desktop
        self.model = ScriptedModel()
        self.conversation = FakeConversation() if conversation is None else conversation
        if real:
            self.conversation = Conversation(load_prompt(), reply_schema())
        self.model.log = getattr(self.desktop, "calls", [])
        self.record = record
        self.pointer_notices = PointerNotices()
        self.task = task_module.Task(
            self.desktop,
            self.model,
            self.conversation,
            TIMINGS,
            record,
            max_calls=max_calls,
            lookahead_steps=lookahead_steps,
            pointer_notices=self.pointer_notices,
        )
        self.events = []
        self.phases = []
        self.consumer = None

    def start(self):
        async def consume():
            async for event in self.task.run():
                if event.kind in ("thinking", "waiting"):
                    self.phases.append(event.kind)
                    continue
                self.events.append(event)
                self.model.log.append(("event", event.kind))

        self.consumer = asyncio.create_task(consume())

    async def until(self, condition, what):
        deadline = time.monotonic() + CONDITION_WAIT_S
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for {what}")
            await asyncio.sleep(CONDITION_POLL_S)

    async def model_called(self, count):
        await self.until(lambda: len(self.model.requests) >= count, f"model request {count}")

    async def event(self, kind):
        await self.until(lambda: any(e.kind == kind for e in self.events), f"{kind} event")
        return next(e for e in self.events if e.kind == kind)

    async def finished(self):
        await asyncio.wait_for(self.consumer, timeout=CONDITION_WAIT_S)

    async def reply(self, request, name):
        await self.model_called(request)
        self.model.release(text_of(name))


def scenario(function, **harness_options):
    def runner(task_record):
        async def body():
            CAPTURE_THREADS.clear()
            harness = Harness(task_record, **harness_options)
            harness.start()
            try:
                await function(harness)
            finally:
                harness.task.stop()
                await asyncio.wait_for(harness.consumer, timeout=CONDITION_WAIT_S)

        asyncio.run(body())

    runner.__name__ = function.__name__
    return runner


def real_scenario(function):
    return scenario(function, real=True)


@scenario
async def test_the_first_message_starts_a_model_turn_and_continue_changes_nothing(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.model_called(1)

    assert h.conversation.users == [("Write a title", None)]
    assert h.desktop.applied() == []
    assert "stop_batch" not in h.desktop.calls


@scenario
async def test_nothing_reaches_the_model_before_the_first_message(h):
    await asyncio.sleep(0.02)

    assert h.model.requests == []
    assert h.desktop.calls == ["open"]


@scenario
async def test_a_submit_reaches_the_desktop_once(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "apply")

    assert h.desktop.applied() == [reply_of("submit_ab")]
    assert h.conversation.replies == [text_of("submit_ab")]


@scenario
async def test_an_edit_adds_new_steps_to_a_running_batch(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a done",))
    await h.reply(2, "edit_c")
    await h.until(lambda: h.desktop.edits, "edit")

    assert h.desktop.edits == [Edit(kind="edit", set=reply_of("edit_c").set_)]
    assert ("append_actions", ["c"]) in h.desktop.calls
    assert "stop_batch" not in h.desktop.calls


@scenario
async def test_an_edit_may_replace_a_pending_step_by_its_id(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a done",))
    await h.reply(2, "edit_b")
    await h.until(lambda: len(h.desktop.applied()) == 2, "edit")

    assert h.desktop.applied()[1] == reply_of("edit_b")


@scenario
async def test_an_edit_of_a_started_step_is_rejected_before_anything_is_sent(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a started",))
    await h.reply(2, "edit_a")
    await h.model_called(3)

    assert len(h.desktop.applied()) == 1
    assert "started or ended: a" in h.conversation.states[2]


@scenario
async def test_a_submit_that_reuses_an_id_is_rejected(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=False, results=("done",))
    await h.reply(2, "submit_a")
    await h.model_called(3)

    assert len(h.desktop.applied()) == 1
    assert "used before: a" in h.conversation.states[2]


@scenario
async def test_a_submit_is_rejected_while_a_batch_runs(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.model_called(2)

    assert h.desktop.applied() == []
    assert "a batch is running" in h.conversation.states[1]


@scenario
async def test_a_display_change_leaves_the_reply_unapplied_and_the_task_alive(h):
    h.desktop.apply_error = StaleFrame()
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.model_called(2)
    h.desktop.apply_error = None
    await h.reply(2, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "retry")

    assert "display changed" in h.conversation.states[1]
    assert len(h.desktop.applied()) == 1


@scenario
async def test_a_refused_edit_never_runs_an_accepted_step_twice(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a done",))
    await h.reply(2, "edit_b")
    await h.until(lambda: len(h.desktop.applied()) == 2, "edit")
    h.desktop.show(running=True, refusals=("b already started, typed 'Dra'",))
    await h.model_called(3)
    await h.reply(3, "continue")
    await h.model_called(3)

    assert "typed 'Dra'" in h.conversation.states[2]
    assert len(h.desktop.applied()) == 2


@scenario
async def test_a_model_stop_batch_stops_the_batch_and_keeps_the_task(h):
    h.desktop.show(True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "stop_batch")
    await h.model_called(2)

    assert "stop_batch" in h.desktop.calls
    assert "close" not in h.desktop.calls
    assert all(event.kind != "stop" for event in h.events)


@scenario
async def test_ask_pauses_the_batch_before_the_question_and_keeps_its_steps(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "ask")
    question = await h.event("question")
    await asyncio.sleep(0.02)

    assert "stop_batch" not in h.desktop.calls
    assert h.desktop.calls.index("hold_for_question") < h.desktop.calls.index(("event", "question"))
    assert question.text == "Which title should I use?"
    assert question.choices == ("Draft", "Agenda")
    assert question.question_id
    assert len(h.model.requests) == 1
    assert h.desktop.applied() == []


@scenario
async def test_any_message_while_a_question_is_open_answers_it_and_reaches_the_model(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "ask")
    question = await h.event("question")
    h.task.send(instruction("Draft"), "not-the-question")
    accepted = await h.event("answer_accepted")
    await h.model_called(2)

    assert accepted.text == "Draft"
    assert h.conversation.users == [("Write a title", None), ("Draft", question.question_id)]


@scenario
async def test_the_matching_answer_is_accepted_once_and_resumes_the_task(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "ask")
    question = await h.event("question")
    h.task.send(instruction("Agenda"), question.question_id)
    accepted = await h.event("answer_accepted")
    await h.reply(2, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "apply after answer")

    assert accepted.text == "Agenda"
    assert h.conversation.users == [("Write a title", None), ("Agenda", question.question_id)]
    assert "stop_batch" not in h.desktop.calls
    assert h.desktop.calls.index("release_for_answer") < h.desktop.calls.index(
        ("apply", reply_of("submit_ab"))
    )


@scenario
async def test_steps_that_land_while_a_question_is_open_are_queued_behind_it(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.task.send(instruction("The left one"), None)
    await h.model_called(2)
    h.model.waiting[1].set_result(text_of("ask"))
    question = await h.event("question")
    h.model.waiting[0].set_result(text_of("submit_ab"))
    await h.until(lambda: h.desktop.applied(), "the steps join the paused batch")

    assert h.desktop.applied() == [reply_of("submit_ab")]
    assert "stop_batch" not in h.desktop.calls
    assert "release_for_answer" not in h.desktop.calls

    h.task.send(instruction("Agenda"), question.question_id)
    await h.event("answer_accepted")
    await h.model_called(3)

    assert h.desktop.calls.count("release_for_answer") == 1
    assert task_module.QUESTION_PAUSE_NOTE not in json.dumps(h.model.requests[2])


@scenario
async def test_say_shows_progress_and_leaves_the_batch_alone(h):
    h.desktop.show(running=True, pending=("x",), results=("x ok",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "say")
    said = await h.event("say")

    assert said.text == "The title field is open."
    assert not any(e.kind == "progress" for e in h.events)
    assert h.desktop.applied() == []
    assert "stop_batch" not in h.desktop.calls


@scenario
async def test_finish_ends_the_task_and_closes_the_desktop(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "finish")
    await h.finished()

    assert [e.kind for e in h.events] == ["finish"]
    assert h.events[0].text == "The title is Agenda."
    assert h.desktop.releases() == ["stop_batch", "close"]


@scenario
async def test_a_running_batch_without_news_does_not_call_the_model(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await asyncio.sleep(0.02)

    assert len(h.model.requests) == 1


def batch(*labels, playing=True):
    return tuple(
        BatchStep(f"s{i}", label, "playing" if playing and i == 0 else "queued")
        for i, label in enumerate(labels)
    )


@scenario
async def test_a_change_in_the_batch_emits_the_steps_once(h):
    h.task.send(instruction("Save it"), None)
    await h.reply(1, "continue")
    h.desktop.show(running=True, pending=("s0", "s1"), steps=batch("Click Save", 'Type "A"'))
    await h.event("steps")
    await asyncio.sleep(0.02)

    steps_events = [e for e in h.events if e.kind == "steps"]

    assert len(steps_events) == 1
    assert steps_events[0].steps == batch("Click Save", 'Type "A"')


@scenario
async def test_an_ended_step_leaves_and_new_steps_come_last(h):
    h.task.send(instruction("Save it"), None)
    await h.reply(1, "continue")
    h.desktop.show(running=True, pending=("s0", "s1"), steps=batch("Click Save", 'Type "A"'))
    await h.event("steps")
    later = (
        BatchStep("s1", 'Type "A"', "playing"),
        BatchStep("s2", "Press enter", "queued"),
    )

    h.desktop.show(running=True, pending=("s1", "s2"), steps=later)
    await h.until(lambda: len([e for e in h.events if e.kind == "steps"]) == 2, "second steps")

    assert [e for e in h.events if e.kind == "steps"][1].steps == later


@scenario
async def test_an_unchanged_empty_batch_emits_no_steps(h):
    await asyncio.sleep(0.02)
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await asyncio.sleep(0.02)

    assert [e for e in h.events if e.kind == "steps"] == []


@scenario
async def test_manual_stop_ends_the_task_without_a_model_reply(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.task.stop()
    await h.finished()

    assert [e.kind for e in h.events] == ["stop"]
    assert h.model.cancelled == 1
    assert h.desktop.releases() == ["stop_batch", "close"]
    assert h.desktop.applied() == []


@scenario
async def test_manual_stop_from_another_thread_while_the_desktop_observes(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    h.desktop.show(running=True, pending=("x",))
    threading.Thread(target=h.task.stop).start()
    await h.finished()

    assert [e.kind for e in h.events] == ["stop"]
    assert h.desktop.calls.count("close") == 1


@scenario
async def test_a_reply_that_arrives_after_manual_stop_is_never_applied(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    waiting = h.model.waiting[0]
    h.task.stop()
    await h.finished()
    if not waiting.done():
        waiting.set_result(text_of("submit_ab"))
    await asyncio.sleep(0.03)

    assert h.desktop.applied() == []
    assert [e.kind for e in h.events] == ["stop"]


@scenario
async def test_a_transcript_after_manual_stop_starts_nothing(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.task.stop()
    await h.finished()
    h.task.send(instruction("Do something else"), None)
    await asyncio.sleep(0.03)

    assert h.conversation.users == [("Write a title", None)]
    assert len(h.model.requests) == 1


@scenario
async def test_stop_while_a_question_is_open_ends_the_task(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "ask")
    await h.event("question")
    h.task.stop()
    await h.finished()

    assert [e.kind for e in h.events] == ["question", "stop"]


@scenario
async def test_a_failed_release_is_reported_before_the_stop_event(h):
    h.desktop.close_error = RuntimeError("socket gone")
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.task.stop()
    await h.finished()

    assert [e.kind for e in h.events] == ["error", "stop"]
    assert "socket gone" in h.events[0].text


def test_stop_before_the_task_runs_yields_one_stop_event(task_record):
    desktop = FakeDesktop()
    task = task_module.Task(
        desktop,
        ScriptedModel(),
        FakeConversation(),
        TIMINGS,
        task_record,
        max_calls=2,
        lookahead_steps=1,
        pointer_notices=PointerNotices(),
    )
    task.stop()
    events = []

    async def consume():
        async for event in task.run():
            events.append(event)

    asyncio.run(consume())

    assert [e.kind for e in events] == ["stop"]
    assert desktop.calls == []


@scenario
async def test_mouse_takeover_ends_the_task_with_an_error(h):
    h.desktop.observe_error = UserTookControl(SimpleNamespace(shown=lambda: "you moved the mouse"))
    h.task.send(instruction("Write a title"), None)
    await h.finished()

    assert [e.kind for e in h.events] == ["error"]
    assert "you moved the mouse" in h.events[0].text
    assert h.desktop.releases() == ["close"]
    assert "stop_batch" not in h.desktop.calls


@scenario
async def test_an_unavailable_pointer_shows_one_notice_until_it_is_ready_again(h):
    def notices():
        return [e.text for e in h.events if e.kind == "notice"]

    async def observed(problem, ready=False):
        h.desktop.current = Observation(running=True, pointer_problem=problem, pointer_ready=ready)
        seen = len(h.desktop.waits)
        await h.until(lambda: len(h.desktop.waits) >= seen + 2, "two observations")

    h.desktop.current = Observation(running=True)
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await observed(PointerProblem(Phase.OPENING, "place 2 in the queue"))
    await observed(PointerProblem(Phase.LOCAL, "no free worker came"))
    await observed(None)
    await observed(PointerProblem(Phase.LOCAL, "the link dropped"))
    assert notices() == ["place 2 in the queue"]
    await observed(None, ready=True)
    await observed(PointerProblem(Phase.LOCAL, "the link dropped again"))
    assert notices() == ["place 2 in the queue", "the link dropped again"]


def test_pointer_notices_are_shared_by_tasks_and_the_startup_check():
    notices = PointerNotices()
    problem = PointerProblem(Phase.LOCAL, "no Dexter server is set")

    assert notices.claim()
    assert notices.event_for(Observation(pointer_problem=problem)) is None
    assert notices.event_for(Observation(pointer_ready=True)) is None
    assert notices.event_for(Observation(pointer_problem=problem)) == TaskEvent(
        "notice", problem.text
    )
    assert not notices.claim()


@scenario
async def test_an_invalid_reply_leaves_the_batch_alone_and_reports_a_notice(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "invalid")
    notice = await h.event("notice")
    await h.model_called(2)

    assert "JSON" in notice.text
    assert not any(e.kind == "error" for e in h.events)
    assert "stop_batch" not in h.desktop.calls
    assert "invalid" in h.conversation.states[1]
    assert h.desktop.applied() == []


@scenario
async def test_a_model_failure_ends_the_task_with_an_error(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.model.fail(ModelError("endpoint refused the key"))
    await h.finished()

    assert [e.kind for e in h.events] == ["error"]
    assert h.desktop.releases() == ["stop_batch", "close"]


@scenario
async def test_a_message_delivered_while_observe_waits_reaches_the_next_model_request(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    h.desktop.observe_wait = 0.3
    await asyncio.sleep(0.05)
    h.task.send(instruction("Make it Agenda"), None)
    await h.model_called(2)

    assert h.conversation.user_counts[1] == 2
    assert h.conversation.users[-1] == ("Make it Agenda", None)


@scenario
async def test_continue_with_no_batch_owes_one_turn_then_tells_the_user_it_waits(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.reply(2, "continue")
    await asyncio.sleep(0.03)
    waiting = [e for e in h.events if e.kind == "notice"]

    assert len(h.model.requests) == 2
    assert "No batch is running." in h.conversation.states[1]
    assert [e.text for e in waiting] == ["The agent is waiting for you."]
    assert h.phases == ["thinking", "waiting"]

    h.task.send(instruction("Say hello"), None)
    await h.reply(3, "say")
    await h.reply(4, "say")
    await asyncio.sleep(0.03)

    assert len(h.model.requests) == 4


@scenario
async def test_a_model_stop_batch_gets_one_fresh_turn_and_then_waits(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "stop_batch")
    await h.reply(2, "continue")
    await asyncio.sleep(0.03)

    assert len(h.model.requests) == 2


@scenario
async def test_the_screen_capture_never_runs_on_the_event_loop_thread(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.model_called(1)

    assert CAPTURE_THREADS
    assert threading.main_thread() not in CAPTURE_THREADS


@scenario
async def test_the_agent_rewrites_the_step_a_batch_is_held_at(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(
        running=False, pending=("b",), held="a", results=("a: failed: pointer timed out",)
    )
    await h.reply(2, "edit_a")
    await h.until(lambda: len(h.desktop.applied()) == 2, "rewrite")
    h.desktop.show(running=True, pending=("b",))
    await asyncio.sleep(0.02)

    assert h.desktop.applied()[1] == reply_of("edit_a")
    assert len(h.model.requests) == 2


@scenario
async def test_a_submit_while_a_batch_is_held_is_refused_with_a_note(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=False, held="a", results=("a: failed",))
    await h.reply(2, "submit_a")
    await h.model_called(3)

    assert len(h.desktop.applied()) == 1
    assert "held at a" in h.conversation.states[2]
    assert h.task._ended is False


@scenario
async def test_a_held_batch_owes_one_turn_then_waits_for_the_user(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=False, held="a", results=("a: failed",))
    await h.reply(2, "continue")
    await h.reply(3, "say")
    await asyncio.sleep(0.03)
    texts = [e.text for e in h.events if e.kind == "notice"]

    assert len(h.model.requests) == 3
    assert "held at a" in h.conversation.states[2]
    assert texts[-1] == "The agent is waiting for you."


@scenario
async def test_stop_while_the_session_opens_closes_without_a_release_error(h):
    h.desktop.open_gate = threading.Event()
    await h.until(lambda: "open" in h.desktop.calls, "open started")
    h.task.stop()
    await h.until(lambda: "close" in h.desktop.calls, "release while opening")
    h.desktop.open_gate.set()
    await h.finished()

    assert [e.kind for e in h.events] == ["stop"]
    assert "stop_batch" not in h.desktop.calls
    assert "close" in h.desktop.calls


@scenario
async def test_a_say_with_no_batch_gives_the_model_one_more_turn(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "say")
    await h.reply(2, "say")
    await asyncio.sleep(0.03)

    assert len(h.model.requests) == 2


@scenario
async def test_a_say_followed_by_a_submit_keeps_the_task_going(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "say")
    await h.reply(2, "submit_ab")
    await h.event("acting")

    assert h.desktop.applied()
    assert [e.text for e in h.events if e.kind == "acting"] == ["Sent 2 steps."]
    assert len(h.model.requests) == 2
    assert h.phases == ["thinking"]


@scenario
async def test_a_say_with_no_batch_ends_in_one_waiting_phase(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "say")
    await h.reply(2, "say")
    await asyncio.sleep(0.05)

    assert h.phases == ["thinking", "waiting"]

    h.task.send(instruction("Say hello"), None)
    await h.model_called(3)

    assert h.phases == ["thinking", "waiting", "thinking"]


@scenario
async def test_a_continue_while_the_batch_runs_shows_acting_once(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.event("acting")
    await asyncio.sleep(0.05)

    assert h.phases == ["thinking"]
    assert [e.text for e in h.events if e.kind == "acting"] == ["Dexter is acting."]


@scenario
async def test_a_say_while_a_batch_runs_does_not_add_a_turn(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "say")
    await asyncio.sleep(0.03)

    assert len(h.model.requests) == 1


@scenario
async def test_the_model_client_closes_after_the_desktop_on_stop(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.task.stop()
    await h.finished()

    assert h.desktop.calls.count(("event", "stop")) == 1
    assert h.desktop.calls.index("close") < h.desktop.calls.index("aclose")


@scenario
async def test_the_model_client_closes_after_finish(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "finish")
    await h.finished()

    assert h.desktop.calls.index("close") < h.desktop.calls.index("aclose")


@scenario
async def test_the_model_client_closes_after_an_error(h):
    h.desktop.observe_error = UserTookControl(SimpleNamespace(shown=lambda: "you moved the mouse"))
    h.task.send(instruction("Write a title"), None)
    await h.finished()

    assert h.desktop.calls.index("close") < h.desktop.calls.index("aclose")


@scenario
async def test_a_refused_action_reaches_the_model_and_the_task_goes_on(h):
    h.desktop.apply_error = ActionRefused("Nothing ran. The click is outside the frame.")
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.model_called(2)
    h.desktop.apply_error = None
    await h.reply(2, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "retry with the same ids")

    assert "Nothing ran. The click is outside the frame." in h.conversation.states[1]
    assert len(h.desktop.applied()) == 1
    assert all(event.kind != "error" for event in h.events)


def test_a_release_failure_is_attached_to_an_error_that_ends_the_task(task_record):
    async def body():
        h = Harness(task_record)
        h.desktop.observe_error = RuntimeError("session gone")
        h.desktop.close_error = RuntimeError("socket gone")
        h.start()
        h.task.send(instruction("Write a title"), None)
        with pytest.raises(RuntimeError, match="session gone") as raised:
            await asyncio.wait_for(h.consumer, timeout=CONDITION_WAIT_S)
        return raised.value

    error = asyncio.run(body())

    assert any("socket gone" in note for note in error.__notes__)


def load_fakes(monkeypatch):
    loaded = {}
    for name in ("fake_permissions_flow", "fake_desktop", "fake_adapter", "fake_thin"):
        qualified = f"tests.client.{name}"
        spec = importlib.util.spec_from_file_location(qualified, FAKES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, qualified, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return SimpleNamespace(**loaded)


def test_the_agent_repairs_a_held_batch_over_the_real_desktop_and_player(
    monkeypatch, task_record, pointer_input
):
    fakes = load_fakes(monkeypatch)
    adapter = fakes.fake_adapter.FakeAdapter()
    factory = fakes.fake_thin.FakeThinFactory(adapter.order)
    factory.configure = fakes.fake_thin.FakeThin.ready
    monkeypatch.setattr(session_module, "make_thin_session", factory)

    async def body():
        desktop = Desktop(adapter, ADDRESS, 3.0, 1.0, 4, 3, 1.0, trace_dir=None)
        conversation = Conversation(load_prompt(), reply_schema())
        h = Harness(task_record, desktop=desktop, conversation=conversation)
        h.start()
        h.task.send(instruction("Write a title"), None)
        await h.until(lambda: factory.made, "session")
        factory.made[0].ends_with = PointerHow.IMPOSSIBLE
        await h.reply(1, "submit_ab")
        await h.model_called(2)
        await h.reply(2, "continue")
        await h.model_called(3)
        pointer_input(factory.made[0])
        factory.made[0].ends_with = PointerHow.COMPLETE
        await h.reply(3, "edit_a")
        await h.model_called(4)
        await h.until(
            lambda: "b type 'Draft': done" in h.model.requests[-1][-1]["content"][0]["text"],
            "final screen",
        )
        h.model.waiting[-1].set_result(text_of("finish"))
        await h.finished()
        return h

    h = asyncio.run(body())
    typed = [event[1] for event in adapter.fake_desktop.events if event[0] == "type"]

    assert "".join(typed) == "Draft"
    assert [e.kind for e in h.events if e.kind != "steps"] == ["acting", "acting", "finish"]
    assert "held at a" in h.model.requests[2][-1]["content"][0]["text"]


@scenario
async def test_an_edit_of_new_ids_after_the_batch_ended_is_refused(h):
    h.desktop.show(running=False)
    h.task.send(instruction("Draw a diagram"), None)
    await h.reply(1, "edit_b")
    await h.model_called(2)
    assert h.desktop.applied() == []
    assert "ended" in h.conversation.states[1]


@scenario
async def test_an_edit_that_rewrites_an_id_that_already_played_is_still_refused(h):
    h.task.send(instruction("Draw a diagram"), None)
    await h.reply(1, "submit_a")
    await h.until(lambda: h.desktop.applied(), "apply")
    h.desktop.show(running=False, results=("a: done",))
    await h.reply(2, "edit_a")
    await h.reply(3, "continue")
    await asyncio.sleep(0.03)

    assert len(h.desktop.applied()) == 1
    assert "already started or ended: a" in h.conversation.states[2]


@scenario
async def test_a_correction_starts_the_next_request_before_the_old_reply_arrives(h):
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)

    assert h.model.cancelled == 0
    assert h.conversation.user_counts == [1, 2]
    assert h.conversation.users == [("Make it blue", None), ("Actually green", None)]

    h.model.release(text_of("submit_a"))
    await h.until(lambda: h.desktop.applied(), "apply")

    assert h.conversation.replies == [text_of("submit_a")]
    assert h.desktop.applied() == [reply_of("submit_a")]


@scenario
async def test_a_reply_ready_when_the_correction_arrives_reaches_the_conversation(h):
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    h.model.release(text_of("submit_ab"))
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)
    await asyncio.sleep(0.02)

    assert h.conversation.replies == [text_of("submit_ab")]
    assert h.desktop.applied() == [reply_of("submit_ab")]
    assert h.conversation.user_counts[-1] == 2


@scenario
async def test_an_error_of_an_outdated_request_is_dropped(h):
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    h.model.fail(ModelError("late failure"))
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)
    h.model.release(text_of("continue"))
    await asyncio.sleep(0.02)

    assert all(event.kind != "error" for event in h.events)
    assert not h.consumer.done()


@scenario
async def test_instructions_reach_the_conversation_in_the_order_they_were_sent(h):
    h.task.send(instruction("Draw three rectangles"), None)
    await h.model_called(1)
    for text in ("Make them blue", "Actually green", "Put a circle underneath"):
        h.task.send(instruction(text), None)
        await asyncio.sleep(0.02)
    await h.until(lambda: len(h.conversation.users) == 4, "all instructions")

    assert [text for text, _ in h.conversation.users] == [
        "Draw three rectangles",
        "Make them blue",
        "Actually green",
        "Put a circle underneath",
    ]


@scenario
async def test_results_of_a_concurrent_decision_reach_the_next_state(h):
    h.desktop.show(running=True, pending=("x",), results=("a: done",))
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    assert "a: done" in h.conversation.states[0]
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)

    assert "result: a: done" in h.conversation.states[1]


@scenario
async def test_results_survive_two_concurrent_decisions_in_a_row(h):
    h.desktop.show(running=True, pending=("x",), results=("a: done",), refusals=("b: late",))
    h.task.send(instruction("One"), None)
    await h.model_called(1)
    h.desktop.results = ("c: done",)
    h.task.send(instruction("Two"), None)
    await h.model_called(2)
    h.task.send(instruction("Three"), None)
    await h.model_called(3)
    state = h.conversation.states[2]

    assert "result: a: done" in state
    assert "refused: b: late" in state
    assert "result: c: done" in state
    assert state.count("a: done") == 1


@scenario
async def test_notes_of_a_concurrent_decision_reach_the_next_state(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.model_called(2)
    assert "No batch is running." in h.conversation.states[1]
    h.task.send(instruction("Make it Agenda"), None)
    await h.model_called(3)
    h.task.send(instruction("And bold"), None)
    await h.model_called(4)

    assert "No batch is running." in h.conversation.states[2]
    assert "No batch is running." in h.conversation.states[3]


@scenario
async def test_the_observe_wait_is_zero_with_pending_input_or_a_finished_call_and_short_otherwise(
    h,
):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "continue")
    await h.until(lambda: decided(h, 1) and len(h.desktop.waits) >= 6, "observes")

    assert h.desktop.waits[0] == 0.0
    assert h.desktop.waits[1:].count(0.0) == 1
    assert set(h.desktop.waits[1:]) == {0.0, OBSERVE_WAIT_MS / 1000}


@scenario
async def test_an_approve_verdict_runs_the_open_request(h):
    request = SimpleNamespace(action=object(), question="Send it?", step_id="s", effect="sends")
    h.desktop.show(running=True, pending=("x",), confirming=request)
    h.task.send(instruction("Send the mail"), None)
    await h.reply(1, "continue")
    question = await h.event("question")
    h.task.decide_confirm(question.question_id, Verdict.APPROVE)
    await h.until(lambda: h.desktop.verdicts, "verdict")

    assert question.choices == ("Yes", "No")
    assert question.confirm is True
    assert h.desktop.verdicts == [("approve", request)]
    assert h.model.verdict_reads == []
    assert h.conversation.users == [("Send the mail", None)]


@scenario
async def test_a_reject_verdict_runs_nothing_and_owes_a_turn(h):
    request = SimpleNamespace(action=object(), question="Send it?", step_id="s", effect="sends")
    h.desktop.show(running=True, pending=("x",), confirming=request)
    h.task.send(instruction("Send the mail"), None)
    await h.reply(1, "continue")
    question = await h.event("question")
    h.task.decide_confirm(question.question_id, Verdict.REJECT)
    await h.model_called(2)

    assert h.desktop.verdicts == [("reject", request)]
    assert "The user rejected" in h.conversation.states[1]


@scenario
async def test_a_verdict_during_a_decision_does_not_lose_the_decision(h):
    request = SimpleNamespace(action=object(), question="Send it?", step_id="s", effect="sends")
    h.desktop.show(running=True, pending=("x",), confirming=request)
    h.task.send(instruction("Send the mail"), None)
    question = await h.event("question")
    await h.model_called(1)
    h.task.decide_confirm(question.question_id, Verdict.APPROVE)
    await h.model_called(2)
    await h.until(lambda: h.desktop.verdicts, "verdict")

    assert h.conversation.users == [("Send the mail", None)]


@scenario
async def test_stop_during_a_slow_request_ends_the_task_and_cancels_it(h):
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)
    h.task.stop()
    await h.finished()

    assert [e.kind for e in h.events] == ["stop"]
    assert h.model.cancelled == 2
    assert h.desktop.applied() == []


@scenario
async def test_a_correction_during_a_running_batch_leaves_the_batch_alone(h):
    h.desktop.show(running=True, pending=("x",))
    h.task.send(instruction("Make it blue"), None)
    await h.model_called(1)
    h.task.send(instruction("Actually green"), None)
    await h.model_called(2)
    h.model.release(text_of("continue"))
    await asyncio.sleep(0.02)

    assert "stop_batch" not in h.desktop.calls
    assert h.desktop.applied() == []


@scenario
async def test_an_instruction_sent_while_the_task_finishes_is_refused_to_the_caller(h):
    h.desktop.close_gate = threading.Event()
    accepted = h.task.send(instruction("Write a title"), None)
    await h.reply(1, "finish")
    await h.until(lambda: "close" in h.desktop.calls, "the release")
    refused = h.task.send(instruction("Actually make it Agenda"), None)
    h.desktop.close_gate.set()
    await h.finished()

    assert accepted is True
    assert refused is False
    assert [e.kind for e in h.events] == ["finish"]


@scenario
async def test_an_instruction_after_stop_is_refused_to_the_caller(h):
    h.task.stop()
    await h.finished()

    assert h.task.send(instruction("Write a title"), None) is False


class StoppingReply:
    def __init__(self, task, text, reasoning):
        self._task = task
        self._text = text
        self.reasoning = reasoning
        self.stopped = False

    @property
    def text(self):
        if not self.stopped:
            self.stopped = True
            stopper = threading.Thread(target=self._task.stop)
            stopper.start()
            stopper.join()
        return self._text


def recorded_turns(conversation):
    return conversation.messages("shown", b"jpeg")


@real_scenario
async def test_stop_during_a_request_leaves_the_conversation_untouched(h):
    h.model.reasoning = ({"type": "reasoning", "id": "r1"},)
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    before = recorded_turns(h.conversation)
    waiting = h.model.waiting[0]
    h.task.stop()
    await h.finished()
    if not waiting.done():
        waiting.set_result(text_of("submit_ab"))
    await asyncio.sleep(0.03)

    assert recorded_turns(h.conversation) == before
    assert "reasoning" not in json.dumps(before)


@real_scenario
async def test_stop_landing_while_a_finished_reply_is_read_adds_no_turn(h):
    h.model.reasoning = ({"type": "reasoning", "id": "r1"},)
    h.model.wrap = lambda text: StoppingReply(h.task, text, h.model.reasoning)
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    before = recorded_turns(h.conversation)
    h.model.release(text_of("submit_ab"))
    await h.finished()

    assert [e.kind for e in h.events] == ["stop"]
    assert h.desktop.applied() == []
    assert recorded_turns(h.conversation) == before


def recorded(h):
    lines = (h.record.session.folder / "events.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


@scenario
async def test_a_task_records_routing_replies_actions_and_events(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "apply")
    h.desktop.results = ("a: done",)
    await h.reply(2, "invalid")
    await h.until(lambda: "reply_invalid" in [e["kind"] for e in recorded(h)], "invalid")

    events = recorded(h)
    kinds = [event["kind"] for event in events]
    assert {event["task"] for event in events} == {"task-1"}
    assert kinds.index("message_routed") < kinds.index("reply_parsed")
    assert kinds.index("reply_parsed") < kinds.index("actions_applied")
    routed = next(event for event in events if event["kind"] == "message_routed")
    assert routed["route"] == "instruction"
    parsed = next(event for event in events if event["kind"] == "reply_parsed")
    assert parsed["reply"]["kind"] == "submit"
    assert next(e for e in events if e["kind"] == "actions_applied")["ids"] == ["a", "b"]
    assert any(e["kind"] == "observation" and e["results"] == ["a: done"] for e in events)
    assert next(e for e in events if e["kind"] == "reply_invalid")["text"] == text_of("invalid")
    assert any(e["kind"] == "task_event" and e["event"]["kind"] == "acting" for e in events)


@scenario
async def test_batch_end_overlaps_a_progress_check_with_final_results(h):
    h.task.send(instruction("Draw"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.desktop.show(True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.desktop.show(False, results=("b done",))
    await h.model_called(3)
    assert h.model.cancelled == 0
    assert h.conversation.states[-1].count("a done") == 1
    assert h.conversation.states[-1].count("b done") == 1
    assert h.conversation.replies == [text_of("submit_ab")]
    assert len(h.desktop.applied()) == 1
    assert "stop_batch" not in h.desktop.calls


@scenario
async def test_batch_end_verifies_the_correction_and_drops_stale_progress(h):
    h.task.send(instruction("Draw"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.task.send(instruction("Green"), None)
    await h.model_called(2)
    h.desktop.show(False, results=("done",))
    h.model.release(text_of("say"))
    await h.model_called(3)
    assert h.conversation.user_counts[-1] == 2
    assert not any(e.kind == "say" for e in h.events)


def open_array(name):
    return text_of(name)[:-2]


@scenario
async def test_each_streamed_action_plays_before_the_reply_ends(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    on_text = h.model.on_texts[0]

    await on_text(json.dumps({"kind": "submit", "plan": GOAL, "actions": [ACTION_A]})[:-2])
    assert h.desktop.streamed() == [("submit_actions", ["a"])]

    await on_text(open_array("submit_ab"))
    assert h.desktop.streamed() == [("submit_actions", ["a"]), ("append_actions", ["b"])]

    h.model.release(text_of("submit_ab"))
    await h.event("acting")

    assert h.desktop.streamed() == [("submit_actions", ["a"]), ("append_actions", ["b"])]
    assert h.desktop.applied() == []
    assert h.conversation.replies == [text_of("submit_ab")]


@scenario
async def test_no_check_starts_while_a_streaming_reply_is_still_open(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    on_text = h.model.on_texts[0]
    await on_text(json.dumps({"kind": "submit", "plan": GOAL, "actions": [ACTION_A]})[:-2])
    h.desktop.show(False, results=("a done",))

    await on_text(open_array("submit_ab"))
    assert len(h.model.requests) == 1

    h.model.release(text_of("submit_ab"))
    await h.event("acting")
    await h.model_called(2)

    assert h.desktop.streamed() == [("submit_actions", ["a"]), ("append_actions", ["b"])]
    assert h.desktop.applied() == []
    assert h.conversation.states[-1].count("a done") == 1


@scenario
async def test_a_step_that_fails_during_an_open_stream_is_checked_once_the_reply_ends(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    on_text = h.model.on_texts[0]
    await on_text(json.dumps({"kind": "submit", "plan": GOAL, "actions": [ACTION_A]})[:-2])
    h.desktop.show(False, held="a", results=("a failed",))

    await on_text(open_array("submit_ab"))
    assert len(h.model.requests) == 1

    h.model.release(text_of("submit_ab"))
    await h.model_called(2)

    assert h.conversation.states[-1].count("a failed") == 1


@scenario
async def test_a_submit_streamed_while_a_batch_runs_queues_nothing_early(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    h.model.release(text_of("submit_a"))
    await h.event("acting")
    h.desktop.show(running=True, pending=("a",), results=("x done",))
    await h.model_called(2)
    await h.model.on_texts[1](open_array("submit_ab"))

    assert h.desktop.streamed() == [("submit_actions", ["a"])]


def decided(h, call_id):
    return any(e["kind"] == "proposal" and e["call_id"] == call_id for e in recorded(h))


async def play_last_of_two(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="b", results=("a done",), batch_size=2)
    await h.model_called(2)


@scenario
async def test_a_lookahead_starts_when_the_last_action_plays(h):
    await play_last_of_two(h)

    assert "Lookahead: b is the last action of the batch." in h.conversation.states[1]
    assert "Lookahead" not in h.conversation.states[0]


@scenario
async def test_a_batch_of_one_action_gets_no_lookahead(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_a")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="a", batch_size=1)
    await asyncio.sleep(0.05)

    assert len(h.model.requests) == 1


@scenario
async def test_one_tail_gets_one_lookahead(h):
    await play_last_of_two(h)
    h.model.release(text_of("continue"))
    await h.until(lambda: decided(h, 2), "continue")
    h.desktop.show(running=True, active="b", batch_size=2)
    await asyncio.sleep(0.05)

    assert len(h.model.requests) == 2


async def lookahead_covers_the_last_two_actions(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="a", pending=("b",), batch_size=3)
    await h.model_called(2)

    assert "Lookahead: a, b are the last actions of the batch." in h.conversation.states[1]


test_a_lookahead_covers_the_last_two_actions_when_set_to_two = scenario(
    lookahead_covers_the_last_two_actions, lookahead_steps=2
)


@scenario
async def test_each_new_step_of_a_lookahead_edit_plays_before_the_reply_ends(h):
    await play_last_of_two(h)
    await h.model.on_texts[1](open_array("edit_c"))

    assert h.desktop.streamed() == [("append_actions", ["c"])]
    h.model.release(text_of("edit_c"))
    await h.until(lambda: decided(h, 2), "proposal")
    assert h.desktop.streamed() == [("append_actions", ["c"])]
    assert all(e["kind"] != "reply_refused" for e in recorded(h))


@scenario
async def test_a_streamed_edit_stops_at_a_rewrite_and_applies_it_when_the_reply_ends(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="a", pending=("b",), results=("x done",), batch_size=2)
    await h.model_called(2)
    rewrite = dict(ACTION_B, text="Final")
    edit = {"kind": "edit", "plan": GOAL, "set": [ACTION_C, rewrite], "remove": []}
    await h.model.on_texts[1](json.dumps(edit)[:-2])

    assert h.desktop.streamed() == [("append_actions", ["c"])]
    h.model.release(json.dumps(edit))
    await h.until(lambda: len(h.desktop.edits) == 2, "rewrite")
    assert h.desktop.edits[1] == parse_reply(json.dumps({**edit, "set": [rewrite]}))


@scenario
async def test_an_edit_that_names_a_new_item_before_its_plan_is_applied_when_the_reply_ends(h):
    await play_last_of_two(h)
    action = dict(ACTION_C, plan_item_id="extra")
    plan = [*GOAL, {"id": "extra", "item": "Add text", "instruction_ids": ["1"], "done": False}]
    text = json.dumps({"kind": "edit", "set": [action], "plan": plan})
    await h.model.on_texts[1](text[: text.index('"plan"')])

    assert h.desktop.streamed() == []
    h.model.release(text)
    await h.until(lambda: ("append_actions", ["c"]) in h.desktop.calls, "the edit")
    assert all(e["kind"] != "reply_refused" for e in recorded(h))


@scenario
async def test_a_plan_written_after_the_streamed_steps_is_kept(h):
    await play_last_of_two(h)
    plan = [dict(GOAL[0], item="Write the agenda title")]
    text = json.dumps({"kind": "edit", "set": [ACTION_C], "plan": plan})
    await h.model.on_texts[1](text[: text.index('"plan"')])

    assert h.desktop.streamed() == [("append_actions", ["c"])]
    h.model.release(text)
    await h.until(lambda: decided(h, 2), "proposal")
    changes = [e for e in recorded(h) if e["kind"] == "plan_changed"]
    assert changes[-1]["items"][0]["item"] == "Write the agenda title"
    assert all(e["kind"] != "reply_refused" for e in recorded(h))


@scenario
async def test_the_rest_of_a_streamed_edit_cannot_release_a_hold_it_never_saw(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="a", pending=("b",), results=("x done",), batch_size=2)
    await h.model_called(2)
    edit = {"kind": "edit", "plan": GOAL, "set": [ACTION_C], "remove": ["b"]}
    await h.model.on_texts[1](json.dumps(edit)[:-16])
    assert h.desktop.streamed() == [("append_actions", ["c"])]
    h.desktop.show(False, held="a", pending=("b", "c"), results=("a failed",))
    await asyncio.sleep(0.05)
    h.model.release(json.dumps(edit))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "held at a" in refused["note"]
    assert h.desktop.edits == [Edit(kind="edit", set=[reply_of("edit_c").set_[0]])]


@scenario
async def test_a_lookahead_step_with_coordinates_is_refused_before_it_plays(h):
    await play_last_of_two(h)
    click = {
        "id": "c",
        "plan_item_id": "goal",
        "tool": "click",
        "x": 10,
        "y": 20,
        "button": "left",
        "count": 1,
    }
    edit = {"kind": "edit", "plan": GOAL, "set": [click], "remove": []}
    await h.model.on_texts[1](json.dumps(edit)[:-16])
    h.model.release(json.dumps(edit))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    assert h.desktop.edits == []
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "cannot use coordinates" in refused["note"]


@scenario
async def test_a_lookahead_submit_with_coordinates_is_refused(h):
    await play_last_of_two(h)
    h.desktop.show(False, results=("b done",))
    click = {"id": "c", "plan_item_id": "goal", "tool": "click", "x": 1, "y": 2}
    submit = {"kind": "submit", "plan": GOAL, "actions": [dict(click, button="left", count=1)]}
    h.model.release(json.dumps(submit))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    assert len(h.desktop.applied()) == 1
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "cannot use coordinates" in refused["note"]


@scenario
async def test_an_edit_written_before_a_hold_cannot_release_it(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.desktop.show(False, held="b", results=("b failed",))
    await asyncio.sleep(0.05)
    h.model.release(text_of("edit_c"))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    assert h.desktop.edits == []
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "held at b" in refused["note"]


@scenario
async def test_an_edit_written_for_one_hold_cannot_release_another(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(False, held="a", pending=("b",), results=("a failed",))
    await h.model_called(2)
    h.desktop.show(False, held="b", results=("a done", "b failed"))
    await asyncio.sleep(0.05)
    h.model.release(text_of("edit_c"))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    assert h.desktop.edits == []
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "held at b" in refused["note"]


@scenario
async def test_an_edit_written_for_the_current_hold_releases_it(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(False, held="a", pending=("b",), results=("a failed",))
    await h.model_called(2)
    h.model.release(text_of("edit_c"))
    await h.until(lambda: h.desktop.edits, "edit")

    assert all(e["kind"] != "reply_refused" for e in recorded(h))


@scenario
async def test_a_lookahead_takes_the_place_of_an_open_progress_check(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, active="a", pending=("b",), results=("x done",), batch_size=2)
    await h.model_called(2)
    h.desktop.show(running=True, active="b", results=("a done",), batch_size=2)
    await h.model_called(3)

    assert "Lookahead" in h.conversation.states[2]
    await h.until(lambda: h.model.cancelled == 1, "the progress check gives way")
    decisions = {e["call_id"]: e["decision"] for e in recorded(h) if e["kind"] == "proposal"}
    assert decisions[2] == "superseded"


async def a_check_starts_once_a_slot_frees(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.until(lambda: h.desktop.applied(), "submit")
    h.desktop.show(running=True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.desktop.show(False, results=("b done",))
    await asyncio.sleep(0.05)
    assert len(h.model.requests) == 2
    h.model.release(text_of("continue"))
    await h.model_called(3)

    assert "b done" in h.conversation.states[2]


test_a_check_starts_once_a_slot_frees = scenario(a_check_starts_once_a_slot_frees, max_calls=1)


async def lookahead_edit_after_a_complete_batch(h):
    await play_last_of_two(h)
    h.desktop.show(False, results=("b done",))
    await h.model_called(3)
    h.model.release(text_of("edit_c"))
    await h.until(lambda: ("append_actions", ["c"]) in h.desktop.calls, "the edit")
    await h.until(lambda: h.model.cancelled == 1, "the end check gives way")

    assert all(e["kind"] != "reply_refused" for e in recorded(h))
    assert [e.get("decision") for e in recorded(h) if e["kind"] == "proposal"] == [
        "accepted",
        "superseded",
        "accepted",
    ]


test_a_lookahead_edit_after_a_complete_batch_plays_and_the_end_check_gives_way = scenario(
    lookahead_edit_after_a_complete_batch, max_calls=2
)


@scenario
async def test_a_lookahead_edit_is_refused_once_the_batch_is_held(h):
    await play_last_of_two(h)
    h.desktop.show(False, held="b", results=("b failed",))
    await asyncio.sleep(0.05)
    h.model.release(text_of("edit_c"))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")

    assert h.desktop.edits == []
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "held at b" in refused["note"]


@scenario
async def test_new_speech_does_not_drop_a_reply_that_already_started_steps(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    h.task.send(instruction("make it bold"), None)
    await asyncio.sleep(0.02)
    h.model.release(text_of("submit_a"))
    await h.event("acting")
    await h.model_called(2)

    assert h.conversation.replies[0] == text_of("submit_a")
    assert h.model.cancelled == 0


@scenario
async def test_a_held_batch_keeps_the_progress_check(h):
    h.task.send(instruction("Draw"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.desktop.show(True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.desktop.show(False, held="b")
    h.model.release(text_of("edit_b"))
    await h.model_called(3)

    assert h.model.cancelled == 0
    assert len(h.desktop.applied()) == 1
    refused = next(e for e in recorded(h) if e["kind"] == "reply_refused")
    assert "held at b" in refused["note"]


async def start_compression(h):
    h.conversation._compact_tokens = 10
    h.conversation._keep_turns = 1
    h.model.wrap = lambda text: ModelReply(text, (), 20)
    h.task.send(instruction("Draw circles"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.task.send(instruction("Red"), None)
    await h.reply(2, "continue")
    await h.until(lambda: h.model.histories, "summary")


@real_scenario
async def test_compression_runs_while_a_correction_is_processed(h):
    await start_compression(h)
    h.task.send(instruction("Green"), None)
    await h.model_called(3)
    before = h.conversation.version
    h.model.wrap = None
    h.model.summary.set()
    await h.until(lambda: h.conversation.version > before, "compressed")
    h.model.release(text_of("continue"))
    h.desktop.show(False, results=("done",))
    await h.model_called(4)
    request = str(h.model.requests[-1])
    assert "Summary of earlier turns" in request
    assert "Green" in request
    assert "Red" in request
    assert text_of("submit_ab") not in request


@real_scenario
async def test_stop_cancels_the_summary_without_losing_history(h):
    await start_compression(h)
    before = recorded_turns(h.conversation)
    h.task.stop()
    await h.finished()
    assert h.model.summary_cancelled
    assert recorded_turns(h.conversation) == before


@real_scenario
async def test_summary_failure_reports_the_error_and_keeps_history(h):
    await start_compression(h)
    before = recorded_turns(h.conversation)
    h.model.summary_error = ModelError("unavailable")
    h.model.summary.set()
    notice = await h.event("notice")
    assert "unavailable" in notice.text
    assert recorded_turns(h.conversation) == before
    assert not h.desktop.releases()


@scenario
async def test_stop_during_progress_check_never_verifies_or_edits(h):
    h.task.send(instruction("Draw"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.desktop.show(True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.task.stop()
    await h.finished()
    assert h.model.cancelled == 1
    assert len(h.desktop.applied()) == 1
    assert len(h.model.requests) == 2


@scenario
async def test_a_final_reply_that_changes_a_streamed_action_is_told_the_streamed_one_plays(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    changed = {**ACTION_A, "instruction": "Click the body"}
    h.model.release(json.dumps({"kind": "submit", "plan": GOAL, "actions": [changed, ACTION_B]}))
    h.desktop.show(running=True, pending=("a", "b"), results=("a done",))
    await h.model_called(2)

    assert h.desktop.streamed() == [("submit_actions", ["a"])]
    assert "changed them: a" in h.conversation.states[1]


@scenario
async def test_a_refused_streamed_action_stops_the_stream_and_reaches_the_model(h):
    h.desktop.apply_error = task_module.ActionRefused("The click is outside the frame.")
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_ab"))
    h.model.release(text_of("submit_ab"))
    await h.model_called(2)

    assert h.desktop.streamed() == []
    assert "outside the frame" in h.conversation.states[1]


@scenario
async def test_the_steps_show_while_the_model_still_thinks(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    h.desktop.show(running=True, pending=("s0", "s1"), steps=batch("Click Save", 'Type "A"'))

    steps = await h.event("steps")

    assert steps.steps == batch("Click Save", 'Type "A"')
    assert not h.model.waiting[0].done()


@scenario
async def test_streamed_actions_are_recorded_as_they_start(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_ab"))

    streamed = [event for event in recorded(h) if event["kind"] == "actions_streamed"]

    assert [event["ids"] for event in streamed] == [["a", "b"]]


def confirm_scene_request():
    return SimpleNamespace(action=object(), question="Send it?", step_id="s", effect="sends")


async def open_confirm(h):
    request = confirm_scene_request()
    h.desktop.show(running=True, pending=("x",), confirming=request)
    h.task.send(instruction("Send the mail"), None)
    await h.reply(1, "continue")
    return request, await h.event("question")


@scenario
async def test_a_spoken_yes_is_read_as_an_approval_from_the_question_and_answer_alone(h):
    request, question = await open_confirm(h)
    h.model.readings["Yes, go ahead."] = VerdictReading(Verdict.APPROVE, "")

    h.task.send(instruction("Yes, go ahead."), question.question_id)
    await h.until(lambda: h.desktop.verdicts, "verdict")

    assert h.model.verdict_reads == [("Send it?", "Yes, go ahead.")]
    assert h.desktop.verdicts == [("approve", request)]
    assert h.conversation.users == [("Send the mail", None)]


@scenario
async def test_a_spoken_refusal_rejects_and_owes_a_turn(h):
    request, question = await open_confirm(h)
    h.model.readings["Nope, hold on."] = VerdictReading(Verdict.REJECT, "")

    h.task.send(instruction("Nope, hold on."), question.question_id)
    await h.model_called(2)

    assert h.desktop.verdicts == [("reject", request)]
    assert "The user rejected" in h.conversation.states[1]


@scenario
async def test_an_instruction_after_the_yes_reaches_the_agent(h):
    request, question = await open_confirm(h)
    answer = "Yes, then close the window."
    h.model.readings[answer] = VerdictReading(Verdict.APPROVE, "then close the window")

    h.task.send(instruction(answer), question.question_id)
    await h.model_called(2)

    assert h.desktop.verdicts == [("approve", request)]
    assert h.conversation.users[-1] == ("then close the window", None)


@scenario
async def test_an_unclear_answer_is_no_verdict_and_reaches_the_agent(h):
    request, question = await open_confirm(h)
    h.model.readings["What does it send?"] = VerdictReading(Verdict.UNCLEAR, "")

    h.task.send(instruction("What does it send?"), question.question_id)
    await h.model_called(2)

    assert h.desktop.verdicts == []
    assert h.conversation.users[-1] == ("What does it send?", None)
    assert any(e.kind == "notice" and "yes or no" in e.text for e in h.events)


@scenario
async def test_work_starts_during_recorded_speech(h):
    words = ["I need two boxes.", "One green, one red.", "The first one should say Alice."]
    for count, text in enumerate(words, 1):
        h.task.send(instruction(text), None)
        await h.model_called(count)
    assert h.model.in_flight == 3
    assert h.model.cancelled == 0
    assert h.conversation.user_counts == [1, 2, 3]
    actions = [
        {"id": name, "plan_item_id": name, "tool": "pointer", "instruction": outcome}
        for name, outcome in zip(
            ["left", "right", "green", "red", "label"],
            [
                "Draw left box",
                "Draw right box",
                "Color left green",
                "Color right red",
                "Label left Alice",
            ],
            strict=True,
        )
    ]
    plan = [
        {
            "id": a["id"],
            "item": a["instruction"],
            "done": False,
            "instruction_ids": [str(i + 1)],
        }
        for a, i in zip(actions, [0, 0, 1, 1, 2], strict=True)
    ]
    for index, end in enumerate([2, 4, 5]):
        h.model.waiting[index].set_result(
            json.dumps({"kind": "submit", "plan": plan[:end], "actions": actions[:end]})
        )
        if not index:
            await h.event("acting")
            assert h.model.in_flight == 2
    await h.model_called(4)
    h.model.waiting[3].set_result(json.dumps({"kind": "edit", "plan": plan, "set": actions[2:]}))
    await h.until(lambda: h.desktop.edits, "color and label edits")
    (first,), (edit,) = h.desktop.applied(), h.desktop.edits
    assert [a.id for a in first.actions + edit.set_] == [a["id"] for a in actions]
    assert h.model.cancelled == 0


SPEECH = [
    (7.0, "I need two boxes."),
    (8.8, "One green, one red."),
    (11.4, "The first one should say Alice."),
    (14.5, "Second one should say Bob."),
    (17.9, "Actually, make the left one yellow."),
]


def drawing(seq):
    steps = [
        ("left", "Left box", ["1"], {"tool": "drag", "x": 100, "y": 100, "to_x": 250, "to_y": 250}),
        (
            "right",
            "Right box",
            ["1"],
            {"tool": "drag", "x": 500, "y": 100, "to_x": 650, "to_y": 250},
        ),
        (
            "fill_left",
            "Yellow" if seq == 5 else "Green",
            ["2", "5"] if seq == 5 else ["2"],
            {"tool": "click", "button": "left", "count": 1, "x": 300 if seq == 5 else 200, "y": 20},
        ),
        (
            "fill_right",
            "Red",
            ["2"],
            {"tool": "click", "button": "left", "count": 1, "x": 400, "y": 20},
        ),
        ("left_label", "Alice", ["3"], {"tool": "type", "text": "Alice"}),
        ("right_label", "Bob", ["4"], {"tool": "type", "text": "Bob"}),
    ]
    items = []
    actions = []
    for key, name, sources, action in steps:
        if int(sources[0]) <= seq:
            items.append(dict(id=key, item=name, instruction_ids=sources, done=False))
            actions.append(dict(id=key, plan_item_id=key, **action))
    return {"kind": "submit", "plan": items, "actions": actions}


def complete_drawing(accepted):
    target = drawing(5)
    missing = [action for action in target["actions"] if action not in accepted]
    return {"kind": "edit", "plan": target["plan"], "set": missing}


def test_recorded_speech_reaches_the_player_before_the_last_correction(monkeypatch, task_record):
    fakes = load_fakes(monkeypatch)
    adapter = fakes.fake_adapter.FakeAdapter()
    factory = fakes.fake_thin.FakeThinFactory(adapter.order)
    factory.configure = fakes.fake_thin.FakeThin.ready
    monkeypatch.setattr(session_module, "make_thin_session", factory)
    screen = adapter.fake_desktop
    gate = threading.Event()
    drag = screen.drag
    clock = [0.0]
    monkeypatch.setattr(task_record.session, "_clock", lambda: clock[0])

    def hold_first_drag(*args):
        drag(*args)
        if not gate.wait(5):
            raise TimeoutError("The first drag never got its correction")

    monkeypatch.setattr(screen, "drag", hold_first_drag)

    async def body():
        h = Harness(
            task_record,
            desktop=Desktop(adapter, ADDRESS, 3.0, 1.0, 4, 3, 1.0, trace_dir=None),
            real=True,
        )
        h.start()
        try:
            for count, (stamp, text) in enumerate(SPEECH[:4], 1):
                clock[0] = stamp
                h.task.send(instruction(text), None)
                await h.model_called(count)
            clock[0] = 15.8
            h.model.waiting[0].set_result(json.dumps(drawing(1)))
            await h.until(screen.drag_started.is_set, "first mouse down")
            await h.until(
                lambda: any(
                    e["kind"] == "action_progress" and e["state"] == "playing" for e in recorded(h)
                ),
                "playing",
            )
            assert h.model.in_flight == 3
            clock[0] = SPEECH[-1][0]
            h.task.send(instruction(SPEECH[-1][1]), None)
            await h.model_called(5)
            assert "playing" in h.model.requests[4][-1]["content"][0]["text"]
            clock[0] += 8.8
            h.model.waiting[4].set_result(json.dumps(complete_drawing(drawing(1)["actions"])))
            await h.until(lambda: len(h.desktop.board()) == 6, "corrected queue")
            for i in [3, 2, 1]:
                h.model.waiting[i].set_result(json.dumps(drawing(i + 1)))
            await h.until(
                lambda: len([e for e in recorded(h) if e["kind"] == "proposal"]) == 5,
                "all proposals",
            )
            assert h.model.cancelled == 0
            gate.set()
            await h.until(lambda: all(s.state == "done" for s in h.desktop.board()), "all actions")
            await h.until(
                lambda: "right_label type 'Bob': done"
                in h.model.requests[-1][-1]["content"][0]["text"],
                "final observation",
            )
            plan = [dict(item, done=True) for item in drawing(5)["plan"]]
            h.model.waiting[-1].set_result(
                json.dumps({"kind": "finish", "plan": plan, "text": "Done"})
            )
            await h.finished()
            return recorded(h)
        finally:
            gate.set()
            h.task.stop()
            await h.finished()

    events = asyncio.run(body())
    assert len([e for e in screen.events if e[0] == "up" and e[2] != 1]) == 2
    assert "".join(e[1] for e in screen.events if e[0] == "type") == "AliceBob"
    assert [e[1].x for e in screen.events if e[0] == "move"][-2:] == [300, 400]
    assert screen.held_buttons == []
    assert screen.held_keys == []
    assert any(e["kind"] == "screen_verified" for e in events)
    calls = [e["call_id"] for e in events if e["kind"] == "call_started"]
    assert sorted(e["call_id"] for e in events if e["kind"] == "proposal") == calls


@pytest.mark.parametrize("order", list(permutations(range(5))))
def test_five_concurrent_replies_reach_one_drawing(task_record, order):
    async def body():
        h = Harness(task_record, real=True)
        h.start()
        try:
            for count, (_, text) in enumerate(SPEECH, 1):
                h.task.send(instruction(text), None)
                await h.model_called(count)
            assert h.model.in_flight == 5
            for index in order:
                h.model.waiting[index].set_result(json.dumps(drawing(index + 1)))
            await h.until(
                lambda: len([e for e in recorded(h) if e["kind"] == "proposal"]) == 5,
                "original replies",
            )
            first = h.desktop.applied()[0]
            accepted = [a.model_dump() for a in first.actions]
            if order[0] != 4:
                await h.model_called(6)
                state = h.model.requests[5][-1]["content"][0]["text"]
                assert "Reconcile" in state
                assert "accepted_plan" in state
                assert "yellow" in json.dumps(h.model.requests[5])
                h.model.waiting[5].set_result(json.dumps(complete_drawing(accepted)))
                await h.until(lambda: h.desktop.edits, "edit")
            h.desktop.show(False, results=("done",))
            await h.until(
                lambda: "done"
                in h.model.requests[-1][-1]["content"][0]["text"].split("Through instruction")[0],
                "verification",
            )
            h.model.waiting[-1].set_result(
                json.dumps(
                    {
                        "kind": "finish",
                        "text": "Done",
                        "plan": [dict(item, done=True) for item in drawing(5)["plan"]],
                    }
                )
            )
            await h.finished()
            assert h.model.cancelled == 0
            return h.desktop.applied(), h.desktop.edits
        finally:
            h.task.stop()
            await h.finished()

    applied, edits = asyncio.run(body())
    assert [b.kind for b in applied if b.kind == "submit"] == ["submit"]
    assert bool(edits) == (order[0] != 4)
    queue = {a.id: a for a in applied[0].actions}
    for edit in edits:
        assert not any(a.tool == "drag" for a in edit.set_)
        queue.update({a.id: a for a in edit.set_})
    assert [a.model_dump() for a in queue.values()] == drawing(5)["actions"]


@scenario
async def test_a_delayed_spoken_verdict_does_not_block_a_new_instruction_or_approve_a_replacement(
    h,
):
    original, question = await open_confirm(h)
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed(question, answer):
        started.set()
        await release.wait()
        return VerdictReading(Verdict.APPROVE, "")

    h.model.read_verdict = delayed
    h.task.send(instruction("Yes"), question.question_id)
    await h.until(started.is_set, "verdict request")
    h.task.send(instruction("Change the recipient"), None)
    await h.model_called(2)
    replacement = SimpleNamespace(action=original.action, question="Different question?")
    h.desktop.show(True, confirming=replacement)
    await h.until(lambda: any(e.text == "Different question?" for e in h.events), "replacement")
    release.set()
    await h.until(lambda: not h.task._readings, "verdict handled")
    assert h.desktop.verdicts == []


@scenario
async def test_a_correction_accepted_mid_stream_withholds_the_remaining_actions(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    h.task.send(instruction("Use Agenda"), None)
    await h.model_called(2)
    changed = [dict(GOAL[0], item="Use Agenda", instruction_ids=["1", "2"])]
    h.model.waiting[1].set_result(json.dumps({"kind": "edit", "plan": changed, "set": [ACTION_C]}))
    await h.until(lambda: h.desktop.edits, "accepted edit")
    await h.model.on_texts[0](open_array("submit_ab"))
    h.model.waiting[0].set_result(text_of("submit_ab"))
    await h.until(
        lambda: len([e for e in recorded(h) if e["kind"] == "proposal"]) >= 2, "late proposal"
    )
    assert h.desktop.streamed() == [("submit_actions", ["a"]), ("append_actions", ["c"])]
    assert [[a.id for a in edit.set_] for edit in h.desktop.edits] == [["c"]]
    assert h.model.cancelled == 0


@scenario
async def test_a_declined_stream_reads_on_without_waiting_for_the_task(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    h.desktop.show(False, results=("a done",))
    h.task.send(instruction("Use Agenda"), None)
    await h.model_called(2)
    declined = h.model.on_texts[1]
    await declined(open_array("submit_a"))
    h.desktop.observe_wait = 1.0

    for _ in range(20):
        await asyncio.wait_for(declined(open_array("submit_ab")), timeout=0.1)

    assert h.desktop.streamed() == [("submit_actions", ["a"])]


@scenario
async def test_a_stream_error_preserves_the_submitted_action(h):
    h.task.send(instruction("Write a title"), None)
    await h.model_called(1)
    await h.model.on_texts[0](open_array("submit_a"))
    h.model.fail(ModelError("disconnected"))
    await h.finished()
    assert h.desktop.streamed() == [("submit_actions", ["a"])]
    assert [e["ids"] for e in recorded(h) if e["kind"] == "actions_streamed"] == [["a"]]
    assert [e["decision"] for e in recorded(h) if e["kind"] == "proposal"] == ["refused"]
    assert h.desktop.releases() == ["stop_batch", "close"]


@scenario
async def test_unfamiliar_identifiers_request_mapping_against_the_current_batch(h):
    h.task.send(instruction("I need two boxes."), None)
    await h.model_called(1)
    h.task.send(instruction("One green and one red."), None)
    await h.model_called(2)
    h.model.waiting[0].set_result(json.dumps(drawing(1)))
    await h.event("acting")
    other = drawing(2)
    for item, action in zip(other["plan"], other["actions"], strict=True):
        item["id"] = "new_" + item["id"]
        action["plan_item_id"] = item["id"]
        action["id"] = item["id"]
    h.model.waiting[1].set_result(json.dumps(other))
    await h.model_called(3)
    state = h.conversation.states[2]
    assert "new_left" in state
    assert "accepted_plan" in state
    assert len(h.desktop.applied()) == 1
    reply = drawing(2)
    h.model.waiting[2].set_result(
        json.dumps({"kind": "edit", "plan": reply["plan"], "set": reply["actions"][2:]})
    )
    await h.until(lambda: h.desktop.edits, "mapped actions")
    (first,), (edit,) = h.desktop.applied(), h.desktop.edits
    assert [a.tool for a in first.actions + edit.set_] == ["drag", "drag", "click", "click"]
    assert all("new_left" not in text for text in h.conversation.replies)


@scenario
async def test_a_late_edit_cannot_start_a_new_batch_or_finish_from_a_playing_screen(h):
    h.task.send(instruction("Write a title"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.desktop.show(True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.desktop.show(False, results=("b done",))
    await h.model_called(3)
    h.model.waiting[1].set_result(text_of("edit_c"))
    await h.until(lambda: any(e["kind"] == "reply_refused" for e in recorded(h)), "refusal")
    h.model.waiting[2].set_result(text_of("finish"))
    await h.finished()
    assert h.desktop.applied() == [reply_of("submit_ab")]
    assert len([e for e in h.events if e.kind == "finish"]) == 1


async def five_messages_share_two_calls(h):
    for text in ("one", "two", "three", "four", "five"):
        h.task.send(instruction(text), None)
        await asyncio.sleep(0.02)
    await h.model_called(2)
    await asyncio.sleep(0.05)

    assert len(h.model.requests) == 2
    h.model.release(text_of("continue"))
    await h.model_called(3)

    assert "Through instruction 5" in json.dumps(h.model.requests[2])
    assert h.model.max_in_flight == 2
    assert h.model.cancelled == 0


test_five_messages_share_two_calls = scenario(five_messages_share_two_calls, max_calls=2)


async def speech_takes_the_slot_of_a_progress_check(h):
    h.task.send(instruction("Draw"), None)
    await h.reply(1, "submit_ab")
    await h.event("acting")
    h.desktop.show(True, pending=("b",), results=("a done",))
    await h.model_called(2)
    h.task.send(instruction("Green"), None)
    await h.model_called(3)

    h.task.send(instruction("Bigger"), None)
    await h.model_called(4)

    assert h.model.cancelled == 1
    assert h.model.max_in_flight == 2
    assert "Through instruction 3" in json.dumps(h.model.requests[3])
    superseded = [
        e for e in recorded(h) if e["kind"] == "proposal" and e["decision"] == "superseded"
    ]
    assert [e["call_id"] for e in superseded] == [2]
    assert h.conversation.states[-1].count("a done") == 1


test_speech_takes_the_slot_of_a_progress_check = scenario(
    speech_takes_the_slot_of_a_progress_check, max_calls=2
)


async def late_edit_follows_a_batch_no_open_request_saw_end(h):
    h.task.send(instruction("Draw a diagram"), None)
    await h.reply(1, "submit_a")
    await h.until(lambda: h.desktop.applied(), "apply")
    h.desktop.show(True, pending=("a",))
    h.task.send(instruction("Then add b"), None)
    await h.model_called(2)
    h.task.send(instruction("And c"), None)
    await h.model_called(3)
    h.desktop.show(False, results=("a: done",))
    await asyncio.sleep(0.05)
    assert len(h.model.requests) == 3

    h.model.release(text_of("edit_b"))
    await h.until(lambda: ("append_actions", ["b"]) in h.desktop.calls, "the edit")

    assert all(e["kind"] != "reply_refused" for e in recorded(h))


test_a_late_edit_follows_a_batch_no_open_request_saw_end = scenario(
    late_edit_follows_a_batch_no_open_request_saw_end, max_calls=2
)


async def speech_takes_the_slot_of_a_reconcile(h):
    for count, (_, text) in enumerate(SPEECH[:2], 1):
        h.task.send(instruction(text), None)
        await h.model_called(count)
    h.model.waiting[0].set_result(json.dumps(drawing(1)))
    other = drawing(2)
    for entry in [*other["plan"], *other["actions"]]:
        entry["id"] = f"other_{entry['id']}"
    for action in other["actions"]:
        action["plan_item_id"] = f"other_{action['plan_item_id']}"
    h.model.waiting[1].set_result(json.dumps(other))
    await h.model_called(3)
    assert "Reconcile" in json.dumps(h.model.requests[2])
    h.task.send(instruction(SPEECH[2][1]), None)
    await h.model_called(4)

    h.task.send(instruction(SPEECH[3][1]), None)
    await h.model_called(5)

    state = json.dumps(h.model.requests[4])
    assert h.model.cancelled == 1
    assert "Reconcile" in state
    assert "Through instruction 4" in state
    superseded = [
        e for e in recorded(h) if e["kind"] == "proposal" and e["decision"] == "superseded"
    ]
    assert [e["call_id"] for e in superseded] == [3]


test_speech_takes_the_slot_of_a_reconcile = scenario(
    speech_takes_the_slot_of_a_reconcile, max_calls=2
)

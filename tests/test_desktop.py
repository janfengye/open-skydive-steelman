import asyncio
import dataclasses
import importlib.util
import io
import itertools
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import dexter_client.session as session_module
import pytest
from dexter_client import (
    ActiveStep,
    Ended,
    Permission,
    PermissionMissing,
    Refusal,
    RefusalReason,
    Report,
    ServerAddress,
    SessionBusy,
    StaleFrame,
    Step,
    StepEnded,
    StepResult,
    StepStatus,
    Type,
    UserTookControl,
)
from dexter_client.frame import shown_size
from PIL import Image
from vla_client.screen import MouseCommand, ScreenPoint, WindowInfo
from vla_client.session import EndRule, LinkLoss, Phase, PointerHow, SessionState
from vla_protocol import Rect

from open_skydive import desktop as desktop_module
from open_skydive import pointer as pointer_module
from open_skydive.agent.conversation import Conversation, Instruction
from open_skydive.agent.event import PointerNotices
from open_skydive.agent.model import ModelReply, Verdict, VerdictReading
from open_skydive.agent.reply import (
    ClickAction,
    ConfirmAction,
    DragAction,
    Edit,
    Finish,
    Look,
    MoveAction,
    PointerAction,
    PressKeyAction,
    ScrollAction,
    Submit,
    TypeAction,
    WaitAction,
    load_prompt,
    reply_schema,
)
from open_skydive.agent.task import CONFIRM_CHOICES, Task
from open_skydive.desktop import (
    ACTION_MODELS,
    ACTION_TEXT,
    ACTIONS,
    COORDINATE_TOOLS,
    IMAGE_TOKEN_SIDE,
    STEP_LABELS,
    ActionRefused,
    BatchStep,
    Desktop,
    PointerFailed,
    PointerProblem,
    point_size_limits,
    step_label,
    tool_of,
)
from open_skydive.settings import Timings

FAKES = Path(__file__).resolve().parents[1] / "dexter" / "tests" / "client"
ADDRESS = ServerAddress("ws://127.0.0.1:8765/ws", None)
WAIT_S = 0.2
HELD_S = 0.1
QUIET_WAIT_S = 0.2
TIMINGS = Timings(
    snapshot_interval_ms=300,
    pause_snapshot_ms=90,
    end_pause_ms=700,
    observe_wait_ms=50,
)


def pointer(id, instruction):
    return PointerAction(id=id, tool="pointer", instruction=instruction)


def click(id, x, y, button="left", count=1):
    return ClickAction(id=id, tool="click", x=x, y=y, button=button, count=count)


def drag(id, x, y, to_x, to_y):
    return DragAction(id=id, tool="drag", x=x, y=y, to_x=to_x, to_y=to_y)


def move(id, x, y):
    return MoveAction(id=id, tool="move", x=x, y=y)


def scroll(id, x, y, notches):
    return ScrollAction(id=id, tool="scroll", x=x, y=y, notches=notches)


def typing(id, text):
    return TypeAction(id=id, tool="type", text=text)


def keys(id, names):
    return PressKeyAction(id=id, tool="press_key", keys=names)


def wait(id, seconds):
    return WaitAction(id=id, tool="wait", seconds=seconds)


def edit(set_, remove):
    return Edit(kind="edit", set=set_, remove=remove)


def load_fakes(monkeypatch) -> SimpleNamespace:
    loaded = {}
    for name in ("fake_permissions_flow", "fake_desktop", "fake_adapter", "fake_thin"):
        qualified = f"tests.client.{name}"
        spec = importlib.util.spec_from_file_location(qualified, FAKES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, qualified, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return SimpleNamespace(**loaded)


class Rig:
    def __init__(self, fakes: SimpleNamespace, monkeypatch) -> None:
        self.adapter = fakes.fake_adapter.FakeAdapter()
        self.factory = fakes.fake_thin.FakeThinFactory(self.adapter.order)
        self.factory.configure = fakes.fake_thin.FakeThin.ready
        monkeypatch.setattr(session_module, "make_thin_session", self.factory)
        self.screen = self.adapter.fake_desktop
        self.desktop = Desktop(self.adapter, ADDRESS, 3.0, 1.0, 4, 3, 1.0)

    @property
    def thin(self):
        return self.factory.made[0]

    def typed(self) -> list[str]:
        return [event[1] for event in self.screen.events if event[0] == "type"]

    def settle(self):
        news = SimpleNamespace(results=[], refusals=[], last=None)
        for _ in range(200):
            observation = self.desktop.observe(WAIT_S)
            news.results += observation.results
            news.refusals += observation.refusals
            news.last = observation
            if not observation.running:
                return news
        raise AssertionError("the batch never stopped running")


@pytest.fixture
def rig(monkeypatch, pointer_input):
    made = Rig(load_fakes(monkeypatch), monkeypatch)
    made.desktop.open()
    pointer_input(made.thin)
    yield made
    made.desktop.close()


@pytest.fixture
def waiting_rig(monkeypatch):
    made = Rig(load_fakes(monkeypatch), monkeypatch)
    made.factory.configure = None
    made.desktop.open()
    yield made
    made.desktop.close()


def test_the_desktop_opens_before_dexter_is_ready_and_clicks_by_pixel(waiting_rig):
    assert waiting_rig.factory.calls[0][5] is LinkLoss.KEEP_LOCAL
    observation = waiting_rig.desktop.observe(WAIT_S)
    assert "pointer: unavailable, session opening: waiting for a worker" in observation.state
    assert observation.pointer_problem == PointerProblem(
        Phase.OPENING,
        "Dexter is unavailable, so the agent clicks by pixel for now: waiting for a worker",
    )
    for refused in (
        pointer("a", "Click the title field"),
        ConfirmAction(
            id="b",
            tool="confirm",
            question='Send "Draft" to Alice?',
            action=pointer("c", 'Click the "Send" button'),
        ),
    ):
        with pytest.raises(ActionRefused, match="pointer is unavailable"):
            waiting_rig.desktop.apply(Submit(kind="submit", actions=[refused]), observation)
    waiting_rig.desktop.apply(
        Submit(kind="submit", actions=[click("d", 10, 10), typing("e", "Draft")]), observation
    )
    waiting_rig.settle()
    assert "".join(waiting_rig.typed()) == "Draft"
    assert ("down", "left", 1) in waiting_rig.screen.events
    assert waiting_rig.thin.calls.count("type:Draft") == 1
    waiting_rig.thin.ready()
    ready = waiting_rig.desktop.observe(WAIT_S)
    assert "pointer: ready" in ready.state
    assert ready.pointer_problem is None
    waiting_rig.thin.set_state(SessionState(Phase.OPENING))
    assert waiting_rig.desktop.observe(WAIT_S).pointer_problem is None
    assert ready.key != observation.key


def test_a_lost_server_link_keeps_frames_and_pixel_input(waiting_rig):
    waiting_rig.thin.set_state(
        SessionState(Phase.LOCAL, "the pointer model is unavailable: no free worker came")
    )
    observation = waiting_rig.desktop.observe(WAIT_S)
    assert (
        "pointer: unavailable, session local: the pointer model is unavailable" in observation.state
    )
    assert observation.jpeg
    with pytest.raises(ActionRefused, match="pointer is unavailable"):
        waiting_rig.desktop.apply(
            Submit(kind="submit", actions=[pointer("a", "Click the title field")]), observation
        )
    waiting_rig.desktop.apply(Submit(kind="submit", actions=[typing("b", "Draft")]), observation)
    waiting_rig.settle()
    assert "".join(waiting_rig.typed()) == "Draft"


def submit(rig: Rig, *actions) -> object:
    observation = rig.desktop.observe(WAIT_S)
    rig.desktop.apply(Submit(kind="submit", actions=list(actions)), observation)
    return observation


@pytest.mark.parametrize(
    ("how", "attempts"),
    [
        (PointerHow.TIMED_OUT, 5),
        (PointerHow.COMPLETE, 4),
        (PointerHow.IMPOSSIBLE, 1),
        (PointerHow.RELEASED, 1),
    ],
)
def test_pointer_without_input_holds_the_queue_after_retries(rig, how, attempts):
    rig.thin.commands = []
    rig.thin.ends_with = how
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    news = rig.settle()
    assert rig.thin.end_rules == [EndRule.STATUS] * attempts
    assert news.last.held == "a"
    assert news.last.pending == ("b",)
    assert rig.typed() == []


def test_pointer_retries_have_separate_limits_and_type_once(rig, monkeypatch):
    commands = rig.thin.commands
    outcomes = iter([PointerHow.TIMED_OUT] * 4 + [PointerHow.COMPLETE] * 4)
    play = rig.thin.play_pointer

    def attempt(*args):
        rig.thin.ends_with = next(outcomes)
        rig.thin.commands = commands if len(rig.thin.end_rules) == 7 else []
        return play(*args)

    monkeypatch.setattr(rig.thin, "play_pointer", attempt)
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    assert rig.settle().last.held is None
    assert len(rig.thin.end_rules) == 8
    assert rig.typed() == list("Draft")


def test_a_completed_pointer_lets_the_typing_after_it_run_once(rig):
    rig.thin.ends_with = PointerHow.COMPLETE

    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    news = rig.settle()

    assert rig.typed() == list("Draft")
    assert rig.thin.end_rules == [EndRule.STATUS]
    assert news.last.held is None
    assert any(line.startswith("a pointer") and "complete" in line for line in news.results)
    assert "b type 'Draft': done" in news.results


@pytest.mark.parametrize("how", [PointerHow.IMPOSSIBLE, PointerHow.TIMED_OUT])
def test_a_pointer_that_fails_holds_the_typing_after_it(rig, how):
    rig.thin.ends_with = how

    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    news = rig.settle()

    assert rig.typed() == []
    assert news.last.held == "a"
    assert news.last.pending == ("b",)
    assert news.last.running is False
    assert rig.thin.end_rules == [EndRule.STATUS]
    assert any(how.value in line and line.startswith("a pointer") for line in news.results)
    assert "held at a" in news.last.state


def test_a_released_pointer_is_not_a_completed_pointer(rig):
    rig.thin.ends_with = PointerHow.RELEASED

    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    news = rig.settle()

    assert rig.typed() == []
    assert news.last.held == "a"


def test_the_pointer_failure_carries_the_pointer_end(rig):
    rig.thin.ends_with = PointerHow.IMPOSSIBLE
    submit(rig, pointer("a", "Click the title field"))
    rig.settle()

    held = rig.desktop.session.player.held

    assert isinstance(held.error, PointerFailed)
    assert held.error.end.how is PointerHow.IMPOSSIBLE


def test_a_held_pointer_can_be_rewritten_and_the_batch_goes_on_once(rig):
    rig.thin.ends_with = PointerHow.IMPOSSIBLE
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    held = rig.settle().last
    rig.thin.ends_with = PointerHow.COMPLETE

    rig.desktop.apply(edit([pointer("a", "Click the heading field")], []), held)
    news = rig.settle()

    assert rig.typed() == list("Draft")
    assert news.last.held is None
    assert [call for call in rig.thin.calls if call.startswith("pointer:")] == [
        "pointer:Click the title field:" + str(rig.screen.display_rects()[0]) + ":3",
        "pointer:Click the heading field:" + str(rig.screen.display_rects()[0]) + ":3",
    ]


def test_stop_batch_from_another_thread_ends_a_waiting_observation_and_keeps_the_session(rig):
    rig.thin.block_play = True
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    observed = []
    waiting = threading.Thread(
        target=lambda: observed.append(rig.desktop.observe(WAIT_S)), daemon=True
    )
    waiting.start()
    assert rig.thin.play_started.wait(5)

    rig.desktop.stop_batch()
    waiting.join(5)

    assert not waiting.is_alive()
    assert rig.typed() == []
    assert any("stopped" in line for line in observed[0].results)
    rig.thin.block_play = False
    rig.thin.ends_with = PointerHow.COMPLETE
    submit(rig, typing("c", "again"))
    rig.settle()
    assert rig.typed() == list("again")


def test_a_second_submit_is_refused_while_a_batch_runs(rig):
    rig.thin.block_play = True
    observation = submit(rig, pointer("a", "Click the title field"))
    assert rig.thin.play_started.wait(5)

    with pytest.raises(SessionBusy):
        rig.desktop.apply(Submit(kind="submit", actions=[typing("b", "Draft")]), observation)

    rig.desktop.stop_batch()


def test_an_edit_refuses_the_playing_step_and_places_the_rest_once(rig):
    gate = threading.Event()
    rig.screen.type_gate = gate
    observation = submit(rig, typing("a", "AB"), typing("b", "CD"))
    assert rig.screen.type_started.wait(5)

    accepted = rig.desktop.apply_check(
        edit([typing("a", "XX"), typing("b", "EF"), typing("c", "GH")], []), observation
    )
    gate.set()
    news = rig.settle()

    assert [action.id for action in accepted.set_] == ["b", "c"]
    assert news.refusals == ["set a: it is playing now. Give it a new id to play it again"]
    assert rig.typed() == list("AB") + list("EF") + list("GH")


def test_an_ended_batch_refuses_edits(rig):
    submit(rig, typing("a", "AB"))
    done = rig.settle().last

    with pytest.raises(ActionRefused, match="ended"):
        rig.desktop.apply(edit([typing("a", "XX"), typing("b", "CD")], []), done)
    with pytest.raises(ActionRefused, match="ended"):
        rig.desktop.apply(edit([], ["a"]), done)

    assert rig.typed() == list("AB")


def test_a_stream_tail_plays_as_a_new_batch_after_the_streamed_steps_finished(rig):
    observation = rig.desktop.observe(WAIT_S)
    rig.desktop.submit_actions([typing("a", "AB")], observation)
    rig.settle()

    rig.desktop.append_actions([typing("b", "CD")], observation)
    news = rig.settle()

    assert rig.typed() == list("ABCD")
    assert [line.split(":")[0] for line in news.results] == ["b type 'CD'"]
    assert rig.desktop.board() == (
        BatchStep("a", 'Type "AB"', "done"),
        BatchStep("b", 'Type "CD"', "done"),
    )


def test_appended_steps_are_refused_while_the_batch_is_held(rig):
    rig.thin.ends_with = PointerHow.IMPOSSIBLE
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    held = rig.settle().last

    with pytest.raises(ActionRefused, match="held at a"):
        rig.desktop.append_actions([typing("c", "CD")], held)

    assert rig.typed() == []
    assert rig.settle().last.held == "a"


def test_an_edit_that_keeps_the_hold_is_refused_on_a_held_batch(rig):
    rig.thin.ends_with = PointerHow.IMPOSSIBLE
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    held = rig.settle().last

    with pytest.raises(ActionRefused, match="held at a"):
        rig.desktop.apply_check(edit([], ["b"]), held, keep_hold=True)

    assert rig.settle().last.pending == ("b",)


def test_the_batch_size_counts_every_step_placed_in_the_batch(rig):
    rig.thin.block_play = True
    observation = submit(rig, pointer("a", "Click the title field"), typing("b", "AB"))
    rig.desktop.append_actions([typing("c", "CD")], observation)

    assert rig.desktop.observe(WAIT_S).batch_size == 3


def test_a_stream_tail_is_refused_after_the_batch_was_stopped(rig):
    rig.thin.block_play = True
    observation = submit(rig, pointer("a", "Click the title field"))
    assert rig.thin.play_started.wait(5)
    rig.desktop.stop_batch()
    rig.settle()

    with pytest.raises(ActionRefused, match="ended during the check"):
        rig.desktop.append_actions([typing("b", "CD")], observation)

    assert rig.typed() == []


def test_every_action_kind_reaches_the_desktop_in_screen_points(rig, monkeypatch):
    monkeypatch.setattr(rig.thin, "frame", lambda view: jpeg_filled(SCREEN, "white"))
    rig.thin.ends_with = PointerHow.COMPLETE
    actions = [
        click("a", 500, 400, "right", 2),
        move("b", 10, 20),
        scroll("c", 30, 40, -3),
        drag("d", 1, 2, 3, 4),
        keys("e", ["cmd", "a"]),
        wait("f", 0.01),
        typing("g", "x"),
    ]

    seen = submit(rig, *actions)
    rig.settle()

    events = rig.screen.events
    at = seen.frame.point
    assert ("down", "right", 1) in events
    assert ("down", "right", 2) in events
    assert ("move", at(10, 20)) in events
    assert f"scroll:-3 at ({at(30, 40).x}, {at(30, 40).y})" in rig.thin.calls
    assert ("down", "left", 1) in events
    assert "keys:cmd+a" in rig.thin.calls
    assert rig.typed() == ["x"]


def test_a_coordinate_outside_the_frame_raises_before_anything_is_sent(rig):
    observation = rig.desktop.observe(WAIT_S)

    with pytest.raises(ActionRefused, match="outside the frame"):
        rig.desktop.apply(
            Submit(kind="submit", actions=[typing("a", "x"), click("b", 5000, 5000)]), observation
        )

    assert rig.typed() == []
    assert rig.desktop.observe(WAIT_S).running is False


def test_a_dead_frame_raises_stale_frame_before_anything_is_sent(rig):
    observation = rig.desktop.observe(WAIT_S)
    dead = dataclasses.replace(
        observation,
        fetch_frame=lambda: dataclasses.replace(observation.frame, alive=lambda: False),
    )

    with pytest.raises(StaleFrame):
        rig.desktop.apply(Submit(kind="submit", actions=[typing("a", "x"), click("b", 5, 5)]), dead)

    assert rig.typed() == []
    assert rig.screen.events == []
    assert rig.desktop.observe(WAIT_S).running is False


def test_a_display_change_raises_stale_frame_before_anything_is_sent(rig):
    observation = rig.desktop.observe(WAIT_S)
    rig.screen.display_rects = lambda: (Rect(0, 0, 500, 400),)

    with pytest.raises(StaleFrame):
        rig.desktop.apply(
            Submit(kind="submit", actions=[typing("a", "x"), click("b", 5, 5)]), observation
        )

    assert rig.typed() == []
    assert rig.screen.events == []


def test_a_display_change_does_not_block_actions_without_coordinates(rig):
    observation = rig.desktop.observe(WAIT_S)
    rig.screen.display_rects = lambda: (Rect(0, 0, 500, 400),)

    rig.desktop.apply(Submit(kind="submit", actions=[typing("a", "x")]), observation)
    rig.settle()

    assert rig.typed() == ["x"]


def test_a_reply_that_is_not_a_desktop_decision_is_refused(rig):
    observation = rig.desktop.observe(WAIT_S)

    with pytest.raises(TypeError, match="finish"):
        rig.desktop.apply(Finish(kind="finish", text="done"), observation)


def test_an_unknown_action_tool_is_refused(rig):
    observation = rig.desktop.observe(WAIT_S)
    bogus = TypeAction.model_construct(id="a", tool="teleport")

    with pytest.raises(ActionRefused, match="teleport"):
        rig.desktop.apply(Submit.model_construct(kind="submit", actions=[bogus]), observation)


def test_the_observation_shows_the_state_and_the_frame_for_the_model(rig, monkeypatch):
    rig.thin.block_play = True
    observation = submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    assert rig.thin.play_started.wait(5)

    seen = rig.desktop.observe(QUIET_WAIT_S)

    assert seen.jpeg == seen.frame.jpeg
    assert seen.running is True
    assert seen.active == "a"
    assert seen.pending == ("b",)
    assert "playing: a pointer 'Click the title field'" in seen.state
    assert "queued: type 'Draft'" in seen.state
    assert f"frame: {seen.frame.width}x{seen.frame.height} pixels" in seen.state
    assert observation.running is False
    rig.desktop.stop_batch()


def test_mouse_takeover_reaches_the_caller_from_observe(rig):
    rig.thin.block_play = True
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    assert rig.thin.play_started.wait(5)

    rig.adapter.watches[0].move(0.0, 1.1)

    def observe_until_raised():
        for _ in range(20):
            rig.desktop.observe(WAIT_S)

    with pytest.raises(UserTookControl):
        observe_until_raised()
    assert rig.typed() == []


def test_close_stops_a_drag_releases_input_and_never_types_the_queued_text(rig):
    rig.screen.drag_step_s = 0.05
    submit(rig, drag("a", 0, 0, 900, 700), typing("b", "Draft"))
    assert rig.screen.drag_started.wait(5)

    rig.desktop.close()

    assert rig.screen.held_buttons == []
    assert rig.screen.held_keys == []
    assert "release_all" in rig.adapter.order
    assert rig.typed() == []


def test_close_twice_is_harmless_and_open_after_close_raises(rig):
    rig.desktop.close()
    rig.desktop.close()

    with pytest.raises(RuntimeError, match="close"):
        rig.desktop.open()


def test_calls_before_open_raise(monkeypatch):
    unopened = Rig(load_fakes(monkeypatch), monkeypatch).desktop

    with pytest.raises(RuntimeError, match="not open"):
        unopened.observe(WAIT_S)
    with pytest.raises(RuntimeError, match="not open"):
        unopened.stop_batch()


def test_a_missing_permission_fails_the_open_without_a_prompt(monkeypatch):
    made = Rig(load_fakes(monkeypatch), monkeypatch)
    made.adapter.fake_permissions.off = {Permission.ACCESSIBILITY}

    with pytest.raises(PermissionMissing):
        made.desktop.open()


def test_close_before_dexter_is_ready_releases_the_session(monkeypatch):
    made = Rig(load_fakes(monkeypatch), monkeypatch)
    made.factory.configure = None
    made.desktop.open()
    made.desktop.close()
    assert made.thin.close_count == 1
    assert "lock_release" in made.adapter.order


def test_a_quiet_observation_takes_no_frame_until_the_frame_is_used(rig, monkeypatch):
    rig.thin.block_play = True
    submit(rig, pointer("a", "Click the title field"))
    assert rig.thin.play_started.wait(5)
    captured = len(rig.thin.frame_views)

    quiet = rig.desktop.observe(QUIET_WAIT_S)

    assert len(rig.thin.frame_views) == captured
    assert quiet.jpeg
    assert len(rig.thin.frame_views) == captured + 1
    rig.desktop.stop_batch()


def test_a_large_capture_is_reduced_and_a_point_on_it_maps_to_the_right_screen_point(rig):
    rig.screen.display_rects = lambda: (Rect(0, 0, 3000, 2000),)
    observation = rig.desktop.observe(WAIT_S)
    frame = observation.frame
    assert frame.width < 3000
    assert frame.height < 2000

    rig.desktop.apply(
        Submit(kind="submit", actions=[move("a", frame.width // 2, frame.height // 2)]), observation
    )
    rig.settle()

    moved = [event[1] for event in rig.screen.events if event[0] == "move"][0]
    assert abs(moved.x - 1500) <= 2
    assert abs(moved.y - 1000) <= 2
    assert all(view == Rect(0, 0, 3000, 2000) for view in rig.thin.frame_views)


def test_an_id_the_session_already_used_is_refused_before_anything_is_sent(rig):
    submit(rig, typing("a", "AB"))
    done = rig.settle().last
    typed = rig.typed()

    with pytest.raises(ActionRefused, match="already used"):
        rig.desktop.apply(Submit(kind="submit", actions=[typing("a", "XX")]), done)

    assert rig.typed() == typed


def test_an_edit_of_a_running_batch_that_removes_an_unknown_id_changes_nothing(rig):
    gate = threading.Event()
    rig.screen.type_gate = gate
    observation = submit(rig, typing("a", "AB"), typing("b", "CD"))
    assert rig.screen.type_started.wait(5)

    with pytest.raises(ActionRefused, match="nope"):
        rig.desktop.apply(edit([typing("c", "EF")], ["nope"]), observation)

    gate.set()
    rig.settle()
    assert rig.typed() == list("AB") + list("CD")


def test_a_refused_action_message_tells_the_model_nothing_ran(rig):
    observation = rig.desktop.observe(WAIT_S)

    with pytest.raises(ActionRefused, match="Nothing ran"):
        rig.desktop.apply(Submit(kind="submit", actions=[click("a", 5000, 5000)]), observation)


def crafted_report(rig, *, events=(), active=None, pending=(), held=None):
    return Report(rig.desktop.session.state(), tuple(events), active, tuple(pending), held)


def finished_last_step(rig):
    step = Step("a", Type("AB"))
    return StepEnded(StepResult(step, StepStatus.DONE, None, None), held=False)


def test_running_and_the_last_step_result_come_from_the_same_report(rig, monkeypatch):
    submit(rig, typing("a", "AB"))
    rig.settle()
    monkeypatch.setattr(
        rig.desktop.batch,
        "progress",
        lambda: (_ for _ in ()).throw(AssertionError("running must come from the report")),
        raising=False,
    )
    report = crafted_report(rig, events=[finished_last_step(rig)])
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: report)

    seen = rig.desktop.observe(WAIT_S)

    assert seen.running is False
    assert "a type 'AB': done" in seen.results


def test_a_report_with_queued_steps_or_an_active_step_is_running_and_a_held_one_is_not(
    rig, monkeypatch
):
    submit(rig, typing("a", "AB"))
    rig.settle()
    step = Step("a", Type("AB"))
    held = StepResult(step, StepStatus.FAILED, None, RuntimeError("x"))
    queued = crafted_report(rig, pending=["a"])
    holding = crafted_report(rig, pending=["a", "b"], held=held)

    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: queued)
    assert rig.desktop.observe(WAIT_S).running is True
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: holding)
    rig.desktop.described["b"] = "type 'CD'"
    rig.desktop.labels["b"] = 'Type "CD"'
    seen = rig.desktop.observe(WAIT_S)

    assert seen.running is False
    assert seen.held == "a"
    assert seen.pending == ("b",)


def test_every_reply_action_model_has_a_conversion_and_a_description():
    tools = {tool_of(model) for model in ACTION_MODELS}

    assert set(ACTIONS) == tools
    assert set(ACTION_TEXT) == tools
    assert set(STEP_LABELS) == tools
    assert {"click", "drag", "move", "scroll", "pointer"} == COORDINATE_TOOLS


def test_step_labels_use_plain_words_from_the_action_itself():
    labels = [
        step_label(pointer("p", "Click the Save button")),
        step_label(click("c", 10, 20, button="right", count=2)),
        step_label(drag("d", 1, 2, 3, 4)),
        step_label(move("m", 5, 6)),
        step_label(scroll("s", 7, 8, -3)),
        step_label(typing("t", "Agenda")),
        step_label(keys("k", ["cmd", "s"])),
        step_label(WaitAction(id="w", tool="wait", seconds=1.5)),
        step_label(
            ConfirmAction(id="f", tool="confirm", question="Send it?", action=typing("f_run", "Hi"))
        ),
    ]

    assert labels == [
        "Click the Save button",
        "Right-click at 10, 20 2 times",
        "Drag from 1, 2 to 3, 4",
        "Move the pointer to 5, 6",
        "Scroll down at 7, 8",
        'Type "Agenda"',
        "Press cmd + s",
        "Wait 1.5 s",
        'Type "Hi"',
    ]


def test_the_observation_lists_the_playing_step_first_then_the_queue(rig, monkeypatch):
    submit(rig, pointer("a", "Click the title"), typing("b", "Agenda"), keys("c", ["enter"]))
    report = crafted_report(rig, active=ActiveStep(Step("a", Type("x")), 0.4), pending=["b", "c"])
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: report)

    seen = rig.desktop.observe(WAIT_S)

    assert seen.steps == (
        BatchStep("a", "Click the title", "playing"),
        BatchStep("b", 'Type "Agenda"', "queued"),
        BatchStep("c", "Press enter", "queued"),
    )


def test_a_held_step_is_not_listed_and_nothing_plays(rig, monkeypatch):
    submit(rig, typing("a", "AB"), typing("b", "CD"))
    held = StepResult(Step("a", Type("AB")), StepStatus.FAILED, None, RuntimeError("x"))
    report = crafted_report(rig, pending=["a", "b"], held=held)
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: report)

    seen = rig.desktop.observe(WAIT_S)

    assert seen.steps == (BatchStep("b", 'Type "CD"', "queued"),)


def test_the_board_keeps_done_steps_in_order_across_batches(rig):
    rig.thin.ends_with = PointerHow.COMPLETE
    observation = submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    rig.settle()

    rig.desktop.submit_actions([typing("c", "!")], observation)
    rig.settle()

    assert rig.desktop.board() == (
        BatchStep("a", "Click the title field", "done"),
        BatchStep("b", 'Type "Draft"', "done"),
        BatchStep("c", 'Type "!"', "done"),
    )


def test_the_board_marks_a_failed_pointer_and_keeps_the_steps_after_it_queued(rig):
    rig.thin.ends_with = PointerHow.IMPOSSIBLE
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    rig.settle()

    assert rig.desktop.board() == (
        BatchStep("a", "Click the title field", "failed"),
        BatchStep("b", 'Type "Draft"', "queued"),
    )


def test_streamed_actions_play_as_one_batch_in_order(rig):
    rig.thin.ends_with = PointerHow.COMPLETE
    observation = rig.desktop.observe(WAIT_S)

    rig.desktop.submit_actions([typing("a", "AB")], observation)
    rig.desktop.append_actions([typing("b", "CD")], observation)
    news = rig.settle()

    assert rig.typed() == list("ABCD")
    assert [line.split(":")[0] for line in news.results] == ["a type 'AB'", "b type 'CD'"]


def test_the_board_is_empty_before_any_batch(rig):
    assert rig.desktop.board() == ()


def confirm_step(step_id, question, text):
    return {
        "id": step_id,
        "tool": "confirm",
        "question": question,
        "action": {"id": f"{step_id}_run", "tool": "type", "text": text},
    }


def submit_json(*actions):
    return json.dumps(
        {
            "kind": "submit",
            "plan": [
                {"id": "goal", "item": "Write draft", "instruction_ids": ["1"], "done": False}
            ],
            "actions": [dict(action, plan_item_id="goal") for action in actions],
        }
    )


DRAFT = {"id": "draft", "tool": "type", "text": "Hi"}
SEND_ALEX = confirm_step("send_alex", "Send this draft to Alex?", "A")
SEND_MALLORY = confirm_step("send_mallory", "Send this draft to Mallory?", "M")
STOP_BATCH = json.dumps({"kind": "stop_batch"})
CONTINUE = json.dumps({"kind": "continue"})


WRITE_TO_ALEX = "Write the draft and send it to Alex"
SEND_TO_MALLORY = "Send it to Mallory instead"


class PlannedModel:
    def __init__(self, plan):
        self.plan = {instruction: list(replies) for instruction, replies in plan.items()}
        self.states = []

    async def complete(self, messages, purpose, on_text=None):
        self.states.append(messages[-1]["content"][0]["text"])
        replies = self.plan.get(latest_instruction(messages, self.plan), [])
        return ModelReply(replies.pop(0) if replies else CONTINUE, ())

    async def read_verdict(self, question, answer):
        word = answer.strip().lower().split()[0].rstrip(".")
        verdicts = {
            "approve": Verdict.APPROVE,
            "yes": Verdict.APPROVE,
            "reject": Verdict.REJECT,
            "no": Verdict.REJECT,
        }
        return VerdictReading(verdicts.get(word, Verdict.UNCLEAR), "")

    async def aclose(self):
        pass


def latest_instruction(messages, plan):
    history = json.dumps(messages)
    sent = [instruction for instruction in plan if instruction in history]
    return max(sent, key=history.rfind, default=None)


class Confirming:
    def __init__(self, rig, plan, record):
        self.rig = rig
        self.model = PlannedModel(plan)
        self.focus_calls = []
        self.task = Task(
            rig.desktop,
            self.model,
            Conversation(load_prompt(), reply_schema()),
            TIMINGS,
            record,
            max_calls=2,
            lookahead_steps=1,
            pointer_notices=PointerNotices(),
            restore_focus=lambda: self.focus_calls.append(rig.typed()),
        )
        self.events = []
        self.ids = itertools.count()

    def say(self, text, question_id=None):
        self.task.send(Instruction(f"i{next(self.ids)}", text, None), question_id)

    async def consume(self):
        async for event in self.task.run():
            self.events.append(event)

    async def until(self, condition, what):
        for _ in range(600):
            if condition():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"timed out waiting for {what}")

    async def question(self, count=1):
        await self.until(
            lambda: len([e for e in self.events if e.kind == "question"]) >= count, "question"
        )
        return [e for e in self.events if e.kind == "question"][count - 1]

    async def quiet(self):
        await asyncio.sleep(0.1)

    def accepted(self, question_id):
        return [
            e for e in self.events if e.kind == "answer_accepted" and e.question_id == question_id
        ]


def confirming_scenario(plan):
    def decorate(function):
        def runner(monkeypatch, task_record):
            rig = Rig(load_fakes(monkeypatch), monkeypatch)

            async def body():
                scene = Confirming(rig, plan, task_record)
                consumer = asyncio.create_task(scene.consume())
                try:
                    await function(scene)
                finally:
                    scene.task.stop()
                    await asyncio.wait_for(consumer, timeout=5)

            asyncio.run(body())

        runner.__name__ = function.__name__
        return runner

    return decorate


@confirming_scenario({WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)]})
async def test_no_send_happens_before_the_user_approves(scene):
    scene.say(WRITE_TO_ALEX)
    question = await scene.question()
    await scene.quiet()

    assert question.text == "Send this draft to Alex?"
    assert question.choices == CONFIRM_CHOICES
    assert scene.rig.typed() == ["H", "i"]
    assert scene.focus_calls == []


@confirming_scenario({WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)]})
async def test_an_approval_by_the_current_question_runs_the_send_once_after_focus_returns(scene):
    scene.say(WRITE_TO_ALEX)
    question = await scene.question()
    scene.say("approve", question.question_id)
    await scene.until(lambda: scene.rig.typed() == ["H", "i", "A"], "the send")
    await scene.quiet()

    assert scene.rig.typed() == ["H", "i", "A"]
    assert scene.focus_calls == [["H", "i"]]
    assert any(e.kind == "answer_accepted" and e.text == "approve" for e in scene.events)


@confirming_scenario({WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)]})
async def test_unrelated_speech_never_approves_and_the_question_stays_open(scene):
    scene.say(WRITE_TO_ALEX)
    question = await scene.question()
    scene.say("yes")
    scene.say("make the font bigger", question.question_id)
    scene.say("approve", "a-stale-question-id")
    await scene.quiet()

    assert scene.rig.typed() == ["H", "i"]
    assert not any(e.kind == "error" for e in scene.events)
    assert scene.accepted(question.question_id) == []
    scene.say("approve", question.question_id)
    await scene.until(lambda: "A" in scene.rig.typed(), "the send after a real approval")
    assert scene.rig.typed() == ["H", "i", "A"]


@confirming_scenario({WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)]})
async def test_a_rejection_discards_the_batch_and_the_send_never_runs(scene):
    scene.say(WRITE_TO_ALEX)
    question = await scene.question()
    scene.say("reject", question.question_id)
    await scene.until(lambda: any("rejected" in state for state in scene.model.states), "turn")
    await scene.until(lambda: "batch: none running" in scene.model.states[-1], "batch gone")
    await scene.quiet()

    assert scene.rig.typed() == ["H", "i"]
    assert "waiting for the user to approve" not in scene.model.states[-1]
    assert any("The user rejected 'Send this draft to Alex?'" in s for s in scene.model.states)


@confirming_scenario({WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)]})
async def test_stop_before_approval_blocks_a_late_approval(scene):
    scene.say(WRITE_TO_ALEX)
    question = await scene.question()
    scene.task.stop()
    scene.say("approve", question.question_id)
    await scene.quiet()

    assert scene.rig.typed() == ["H", "i"]


def test_a_desktop_stop_invalidates_the_open_approval(rig):
    submit(rig, typing("draft", "Hi"), ConfirmAction.model_validate(SEND_ALEX))
    request = None
    for _ in range(100):
        request = rig.desktop.observe(WAIT_S).confirming
        if request is not None:
            break
    rig.desktop.stop_batch()

    with pytest.raises(desktop_module.ApprovalStale):
        rig.desktop.approve(request, lambda: None)
    assert rig.typed() == ["H", "i"]


@confirming_scenario(
    {
        WRITE_TO_ALEX: [submit_json(DRAFT, SEND_ALEX)],
        SEND_TO_MALLORY: [
            STOP_BATCH,
            submit_json({"id": "draft2", "tool": "type", "text": "Yo"}, SEND_MALLORY),
        ],
    }
)
async def test_a_late_approval_cannot_authorize_a_different_recipient(scene):
    scene.say(WRITE_TO_ALEX)
    alex = await scene.question()
    scene.say(SEND_TO_MALLORY)
    mallory = await scene.question(2)
    scene.say("approve", alex.question_id)
    await scene.quiet()

    assert alex.question_id != mallory.question_id
    assert mallory.text == "Send this draft to Mallory?"
    assert "A" not in scene.rig.typed()
    assert "M" not in scene.rig.typed()
    assert not any(e.kind == "error" for e in scene.events)
    scene.say("approve", mallory.question_id)
    await scene.until(lambda: "M" in scene.rig.typed(), "the approved send")
    await scene.quiet()
    assert scene.rig.typed().count("M") == 1
    assert "A" not in scene.rig.typed()


def test_every_step_waits_while_the_user_types(rig):
    length = len(rig.screen.events)
    rig.desktop.hold_keyboard()
    submit(rig, click("a", 10, 10), typing("b", "Hi"))
    assert rig.desktop.observe(HELD_S).running
    assert len(rig.screen.events) == length
    assert rig.typed() == []

    rig.desktop.release_keyboard()
    news = rig.settle()
    assert any(line.startswith("a click") and "done" in line for line in news.results)
    assert rig.typed() == ["H", "i"]


def test_a_held_pointer_step_waits_for_release(rig):
    rig.thin.ends_with = PointerHow.COMPLETE
    rig.desktop.hold_keyboard()
    submit(rig, pointer("a", "Click the title field"))
    assert rig.desktop.observe(HELD_S).running
    assert rig.thin.end_rules == []

    rig.desktop.release_keyboard()
    rig.settle()
    assert rig.thin.end_rules == [EndRule.STATUS]


def test_a_held_press_key_step_waits_for_release(rig):
    length = len(rig.screen.events)
    rig.desktop.hold_keyboard()
    submit(rig, keys("a", ["enter"]))
    assert rig.desktop.observe(HELD_S).running
    assert len(rig.screen.events) == length

    rig.desktop.release_keyboard()
    rig.settle()
    assert len(rig.screen.events) > length


def test_stop_ends_a_held_key_step_and_nothing_is_typed(rig):
    rig.desktop.hold_keyboard()
    submit(rig, typing("a", "Hi"))
    assert rig.desktop.observe(WAIT_S).running

    rig.desktop.stop_batch()
    news = rig.settle()

    assert any(line.startswith("a type") and "stopped" in line for line in news.results)
    assert rig.typed() == []


def test_the_confirm_action_blocks_only_its_own_step_and_waits_for_stop(rig):
    submit(
        rig,
        typing("a", "Hi"),
        ConfirmAction(
            id="c", tool="confirm", question="Send this draft to Alex?", action=typing("c_run", "A")
        ),
    )
    request = None
    for _ in range(100):
        request = rig.desktop.observe(WAIT_S).confirming
        if request is not None:
            break

    assert request is not None
    assert rig.typed() == ["H", "i"]
    rig.desktop.stop_batch()
    news = rig.settle()
    assert rig.typed() == ["H", "i"]
    assert any(line.startswith("c confirm") for line in news.results)


def test_the_model_frame_has_the_display_point_size_on_a_retina_capture():
    display = Rect(x=0, y=0, w=1512, h=982)
    limits = point_size_limits(display)

    width, height = shown_size(limits, 3024, 1964)

    assert width <= 1512 + IMAGE_TOKEN_SIDE
    assert height <= 982 + IMAGE_TOKEN_SIDE
    assert width >= 1512 - IMAGE_TOKEN_SIDE


def test_a_capture_at_point_size_is_sent_unchanged():
    display = Rect(x=0, y=0, w=1512, h=982)

    assert shown_size(point_size_limits(display), 1512, 982) == (1512, 982)


def look_at(rig, look):
    observation = rig.desktop.observe(WAIT_S)
    rig.desktop.look(look, observation)
    return rig.desktop.observe(WAIT_S)


def test_a_look_makes_the_next_frame_show_only_that_area_in_screen_points(rig):
    whole = rig.desktop.observe(WAIT_S)
    assert whole.frame.rect == whole.display
    assert "the whole screen" in whole.state
    look = Look(x=100, y=50, w=200, h=100)

    seen = look_at(rig, look)

    assert seen.frame.rect == Rect(100, 50, 200, 100)
    assert rig.thin.frame_views[-1] == Rect(100, 50, 200, 100)
    assert "only the area 200x100 points at (100, 50), enlarged" in seen.state


def test_a_small_area_comes_back_enlarged(rig):
    seen = look_at(rig, Look(x=100, y=50, w=40, h=20))

    assert seen.frame.width > 40
    assert seen.frame.height > 20
    assert seen.frame.width / seen.frame.height == pytest.approx(2, abs=0.1)


def test_a_point_of_a_looked_frame_maps_inside_the_looked_area(rig):
    seen = look_at(rig, Look(x=100, y=50, w=200, h=100))
    frame = seen.frame

    rig.desktop.apply(
        Submit(kind="submit", actions=[move("a", frame.width // 2, frame.height // 2)]), seen
    )
    rig.settle()

    moved = [event[1] for event in rig.screen.events if event[0] == "move"][0]
    assert abs(moved.x - 200) <= 2
    assert abs(moved.y - 100) <= 2


def test_a_look_is_read_from_the_looked_frame_when_looking_again(rig):
    first = look_at(rig, Look(x=100, y=50, w=200, h=100))
    scale = first.frame.width / 200

    seen = look_at_from(rig, first, Look(x=0, y=0, w=round(scale * 100), h=round(scale * 50)))

    assert seen.frame.rect == Rect(100, 50, 100, 50)


def look_at_from(rig, observation, look):
    rig.desktop.look(look, observation)
    return rig.desktop.observe(WAIT_S)


def test_a_reply_without_a_look_brings_back_the_whole_display(rig):
    look_at(rig, Look(x=100, y=50, w=200, h=100))

    seen = look_at(rig, None)

    assert seen.frame.rect == seen.display
    assert "the whole screen" in seen.state


def test_a_look_outside_the_frame_is_refused_and_keeps_the_last_look(rig):
    kept = look_at(rig, Look(x=100, y=50, w=200, h=100))
    width = kept.frame.width

    with pytest.raises(ActionRefused, match="outside the frame"):
        rig.desktop.look(Look(x=width - 1, y=0, w=5, h=5), kept)

    assert rig.desktop.observe(WAIT_S).frame.rect == Rect(100, 50, 200, 100)


def test_a_look_after_a_display_change_raises_stale_frame(rig):
    observation = rig.desktop.observe(WAIT_S)
    rig.screen.display_rects = lambda: (Rect(0, 0, 500, 400),)

    with pytest.raises(StaleFrame):
        rig.desktop.look(Look(x=0, y=0, w=5, h=5), observation)


def test_a_look_is_dropped_when_the_display_changes(rig):
    look_at(rig, Look(x=100, y=50, w=200, h=100))
    rig.screen.display_rects = lambda: (Rect(0, 0, 500, 400),)

    seen = rig.desktop.observe(WAIT_S)

    assert seen.frame.rect == Rect(0, 0, 500, 400)


def test_actions_on_a_looked_frame_are_not_stale_while_the_display_is_the_same(rig):
    seen = look_at(rig, Look(x=100, y=50, w=200, h=100))

    rig.desktop.apply(Submit(kind="submit", actions=[click("a", 5, 5)]), seen)
    rig.settle()

    assert ("down", "left", 1) in rig.screen.events


def ended_event(step_id="a", text="AB"):
    step = Step(step_id, Type(text))
    return StepEnded(StepResult(step, StepStatus.DONE, None, None), held=False)


def refusal_event(step_id="z"):
    return Refusal("set", step_id, RefusalReason.PLAYING)


def feed_reports(rig, monkeypatch, *reports):
    queue = list(reports)
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: queue.pop(0))


def test_the_wait_reaches_the_session_report(rig, monkeypatch):
    waits = []

    def report(wait_s):
        waits.append(wait_s)
        return crafted_report(rig)

    monkeypatch.setattr(rig.desktop.session, "report", report)

    rig.desktop.observe(0.0)
    rig.desktop.observe(0.05)

    assert waits == [0.0, 0.05]


@pytest.mark.parametrize("wait_s", [-0.001, -1.0, float("nan")])
def test_a_negative_wait_raises_before_anything_is_read(rig, monkeypatch, wait_s):
    monkeypatch.setattr(
        rig.desktop.session,
        "report",
        lambda wait_s: (_ for _ in ()).throw(AssertionError("no report may be read")),
    )

    with pytest.raises(ValueError, match="wait"):
        rig.desktop.observe(wait_s)


def test_a_second_observe_that_starts_while_one_reads_raises_at_once(rig, monkeypatch):
    submit(rig, typing("a", "AB"))
    rig.settle()
    reading = threading.Event()
    release = threading.Event()

    def blocked_report(wait_s):
        reading.set()
        assert release.wait(5)
        return crafted_report(rig, events=[ended_event()])

    monkeypatch.setattr(rig.desktop.session, "report", blocked_report)
    first = []
    reader = threading.Thread(target=lambda: first.append(rig.desktop.observe(WAIT_S)), daemon=True)
    reader.start()
    assert reading.wait(5)

    with pytest.raises(RuntimeError, match="already"):
        rig.desktop.observe(WAIT_S)
    results = []
    other = threading.Thread(
        target=lambda: results.append(_raised(lambda: rig.desktop.observe(WAIT_S))), daemon=True
    )
    other.start()
    other.join(5)

    assert not other.is_alive()
    assert isinstance(results[0], RuntimeError)
    release.set()
    reader.join(5)
    assert first[0].results == ("a type 'AB': done",)
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: crafted_report(rig))
    assert rig.desktop.observe(WAIT_S).results == ()


def _raised(call):
    try:
        call()
    except BaseException as error:  # noqa: BLE001
        return error
    raise AssertionError("the call did not raise")


def test_the_reader_is_free_again_after_a_failed_observe(rig, monkeypatch):
    def failing(wait_s):
        raise RuntimeError("the report failed")

    monkeypatch.setattr(rig.desktop.session, "report", failing)
    with pytest.raises(RuntimeError, match="the report failed"):
        rig.desktop.observe(WAIT_S)
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: crafted_report(rig))

    assert rig.desktop.observe(WAIT_S).results == ()


def test_results_and_refusals_read_before_an_ended_error_reach_the_next_observe(rig, monkeypatch):
    submit(rig, typing("a", "AB"))
    rig.settle()
    failure = RuntimeError("the session ended")
    feed_reports(
        rig,
        monkeypatch,
        crafted_report(
            rig,
            events=[ended_event(), refusal_event("z"), Ended(failure), ended_event("b", "CD")],
        ),
        crafted_report(rig),
    )
    rig.desktop.described["b"] = "type 'CD'"
    rig.desktop.labels["b"] = 'Type "CD"'

    with pytest.raises(RuntimeError, match="the session ended") as raised:
        rig.desktop.observe(WAIT_S)
    later = rig.desktop.observe(WAIT_S)

    assert raised.value is failure
    assert later.results == ("a type 'AB': done", "b type 'CD': done")
    assert later.refusals == ("set z: it is playing now. Give it a new id to play it again",)


def test_an_event_without_text_raises_and_keeps_the_events_around_it(rig, monkeypatch):
    submit(rig, typing("a", "AB"))
    rig.settle()
    unknown = SimpleNamespace()
    feed_reports(
        rig,
        monkeypatch,
        crafted_report(rig, events=[ended_event(), unknown, refusal_event("z")]),
        crafted_report(rig),
    )

    with pytest.raises(TypeError, match="no text"):
        rig.desktop.observe(WAIT_S)
    later = rig.desktop.observe(WAIT_S)

    assert later.results == ("a type 'AB': done",)
    assert len(later.refusals) == 1


def test_results_survive_a_frame_fetch_that_fails_after_the_report(rig, monkeypatch):
    submit(rig, typing("a", "AB"))
    rig.settle()
    feed_reports(
        rig,
        monkeypatch,
        crafted_report(rig, events=[ended_event(), refusal_event("z")]),
        crafted_report(rig),
    )
    session = rig.desktop.require_open()
    real = session.frame
    calls = []

    def failing_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no frame")
        return real(*args, **kwargs)

    monkeypatch.setattr(session, "frame", failing_once)

    with pytest.raises(RuntimeError, match="no frame"):
        rig.desktop.observe(WAIT_S)
    later = rig.desktop.observe(WAIT_S)

    assert later.results == ("a type 'AB': done",)
    assert len(later.refusals) == 1


def playing_report(rig, seconds):
    step = Step("a", Type("AB"))
    return crafted_report(rig, active=ActiveStep(step, seconds), pending=["b"])


def observe_playing(rig, monkeypatch, report):
    monkeypatch.setattr(rig.desktop.session, "report", lambda wait_s: report)
    return rig.desktop.observe(QUIET_WAIT_S)


@pytest.fixture
def playing(rig):
    rig.desktop.described["a"] = "type 'AB'"
    rig.desktop.labels["a"] = 'Type "AB"'
    rig.desktop.described["b"] = "type 'CD'"
    rig.desktop.labels["b"] = 'Type "CD"'
    return rig


def test_the_key_is_a_sha256_hex_digest(playing, monkeypatch):
    seen = observe_playing(playing, monkeypatch, playing_report(playing, 0.5))

    assert len(seen.key) == 64
    assert int(seen.key, 16) >= 0


def test_the_key_ignores_the_seconds_counter_of_the_playing_step(playing, monkeypatch):
    first = observe_playing(playing, monkeypatch, playing_report(playing, 0.5))
    second = observe_playing(playing, monkeypatch, playing_report(playing, 3.2))

    assert first.playing_line != second.playing_line
    assert first.key == second.key


def test_the_key_changes_when_the_playing_step_ends(playing, monkeypatch):
    first = observe_playing(playing, monkeypatch, playing_report(playing, 0.5))
    step = Step("b", Type("CD"))
    after = crafted_report(playing, active=ActiveStep(step, 0.1), events=[ended_event()])

    second = observe_playing(playing, monkeypatch, after)

    assert first.key != second.key


def test_a_result_read_once_leaves_the_key_of_the_screen_and_batch(playing, monkeypatch):
    step = Step("a", Type("AB"))
    with_result = crafted_report(
        playing, active=ActiveStep(step, 0.7), pending=["b"], events=[ended_event("a")]
    )
    first = observe_playing(playing, monkeypatch, with_result)
    second = observe_playing(playing, monkeypatch, playing_report(playing, 0.9))

    assert first.results != second.results
    assert first.key == second.key


def test_a_refusal_read_once_leaves_the_key_of_the_screen_and_batch(playing, monkeypatch):
    step = Step("a", Type("AB"))
    refused = crafted_report(
        playing, active=ActiveStep(step, 0.7), pending=["b"], events=[refusal_event("z")]
    )
    first = observe_playing(playing, monkeypatch, refused)
    second = observe_playing(playing, monkeypatch, playing_report(playing, 0.9))

    assert first.refusals != second.refusals
    assert first.key == second.key


def test_the_key_changes_when_the_queue_changes(playing, monkeypatch):
    first = observe_playing(playing, monkeypatch, playing_report(playing, 0.5))
    step = Step("a", Type("AB"))
    shorter = crafted_report(playing, active=ActiveStep(step, 0.5))

    assert observe_playing(playing, monkeypatch, shorter).key != first.key


def test_the_key_changes_when_the_batch_is_held(playing, monkeypatch):
    first = observe_playing(playing, monkeypatch, playing_report(playing, 0.5))
    step = Step("a", Type("AB"))
    failed = StepResult(step, StepStatus.FAILED, None, RuntimeError("x"))
    held = crafted_report(playing, pending=["a", "b"], held=failed)

    assert observe_playing(playing, monkeypatch, held).key != first.key


def test_the_key_changes_when_the_frame_changes(playing, monkeypatch):
    report = playing_report(playing, 0.5)
    first = observe_playing(playing, monkeypatch, report)
    first_key = first.key
    session = playing.desktop.require_open()
    real = session.frame

    def changed(*args, **kwargs):
        frame = real(*args, **kwargs)
        return dataclasses.replace(frame, jpeg=frame.jpeg + b"x")

    monkeypatch.setattr(session, "frame", changed)

    assert observe_playing(playing, monkeypatch, report).key != first_key


def test_the_key_of_an_unchanged_screen_and_batch_is_equal_on_the_real_player(rig):
    rig.thin.block_play = True
    submit(rig, pointer("a", "Click the title field"), typing("b", "Draft"))
    assert rig.thin.play_started.wait(5)

    first = rig.desktop.observe(QUIET_WAIT_S)
    second = rig.desktop.observe(QUIET_WAIT_S)

    assert first.key == second.key
    rig.desktop.stop_batch()
    assert rig.desktop.observe(WAIT_S).key != first.key


def test_the_key_changes_with_the_question_of_a_confirm_step(playing, monkeypatch):
    gate = desktop_module.Gate()
    inner = desktop_module.Wait(1.0, id="a")
    base = desktop_module.ConfirmedAction("Send it?", "sends", inner, gate, id="a")
    other = desktop_module.ConfirmedAction("Delete it?", "sends", inner, gate, id="a")

    def confirming(action):
        step = Step("a", action)
        return observe_playing(
            playing, monkeypatch, crafted_report(playing, active=ActiveStep(step, 0.5))
        )

    assert confirming(base).key != confirming(other).key
    assert confirming(base).key == confirming(base).key


def test_a_check_cannot_start_new_work_after_the_batch_ends(rig):
    submit(rig, typing("a", "AB"))
    done = rig.settle().last
    assert rig.desktop.batch_finished()
    with pytest.raises(ActionRefused, match="batch ended"):
        rig.desktop.apply_check(edit([typing("b", "CD")], []), done)
    assert rig.typed() == list("AB")


def test_pointer_window_and_area_record_real_input(rig):
    rig.screen.windows = (WindowInfo(7, "Editor", "Draft", Rect(50, 40, 500, 300)),)
    rig.thin.ends_with = PointerHow.COMPLETE
    rig.thin.commands += [
        MouseCommand(ScreenPoint(121, 81), True, False, 0),
        MouseCommand(ScreenPoint(121, 81), False, False, -3),
        MouseCommand(ScreenPoint(121, 81), False, False, -2),
    ]
    action = PointerAction(
        id="a", tool="pointer", instruction="Select", window=7, area=Look(x=100, y=50, w=200, h=100)
    )
    seen = submit(rig, action)
    assert "window 7" in seen.state
    assert "Editor" in seen.state
    news = rig.settle()
    assert news.last.held is None
    assert f"pointer:Select:{Rect(100,50,200,100)}:3" in rig.thin.calls
    line = next(line for line in news.results if "left press" in line)
    assert line.count("left press") == 1
    assert "(120, 80)" in line and "scrolled down 5 ticks" in line


def test_pointer_lets_the_cursor_cross_outside_the_area_before_a_press_inside(rig):
    rig.thin.ends_with = PointerHow.COMPLETE
    rig.thin.commands = [
        MouseCommand(ScreenPoint(20, 20), False, False, 0),
        MouseCommand(ScreenPoint(150, 70), True, False, 0),
    ]
    action = PointerAction(
        id="a", tool="pointer", instruction="Select", area=Look(x=130, y=50, w=200, h=100)
    )
    submit(rig, action)
    news = rig.settle()
    assert news.last.held is None
    assert len([event for event in rig.screen.events if event[0] == "apply"]) == 2


def test_an_unknown_key_name_is_refused_before_anything_plays(rig):
    observation = rig.desktop.observe(WAIT_S)
    bad = PressKeyAction(id="b", tool="press_key", keys=["escape"])
    with pytest.raises(ActionRefused, match="unknown key 'escape'"):
        rig.desktop.apply(Submit(kind="submit", actions=[typing("a", "AB"), bad]), observation)
    assert rig.typed() == []


def test_pointer_refuses_a_press_outside_the_area_before_input(rig):
    rig.screen.windows = (WindowInfo(7, "Editor", "Draft", Rect(50, 40, 500, 300)),)
    rig.thin.ends_with = PointerHow.COMPLETE
    area = Look(x=130, y=50, w=200, h=100)
    action = PointerAction(id="a", tool="pointer", instruction="Select", window=7, area=area)
    submit(rig, action, typing("b", "Draft"))
    news = rig.settle()
    assert news.last.held == "a"
    assert not [event for event in rig.screen.events if event[0] == "apply"]
    assert rig.typed() == []
    assert len(rig.thin.end_rules) == 1


def test_pointer_timeout_after_press_reports_input_without_replay(rig):
    rig.thin.ends_with = PointerHow.TIMED_OUT
    submit(rig, pointer("a", "Drag"))
    news = rig.settle()
    assert news.last.held == "a"
    assert any("left press at (120, 80)" in line for line in news.results)
    assert len(rig.thin.end_rules) == 1


class PointerClock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


HOVER = MouseCommand(ScreenPoint(110, 70), False, False, 0)
PRESS = MouseCommand(ScreenPoint(120, 80), True, False, 0)


def test_idle_timeout_stops_before_a_late_press_and_retries(rig, monkeypatch):
    clock = PointerClock()
    monkeypatch.setattr(pointer_module, "time", clock)
    rig.thin.ends_with = PointerHow.COMPLETE
    rig.thin.commands = []
    play = rig.thin.play_pointer

    def run(instruction, view, timeout, stopped, end):
        assert timeout == 3
        first = not rig.thin.end_rules
        result = play(instruction, view, timeout, stopped, end)
        rig.thin.desktop.apply(HOVER)
        if first:
            clock.now += 1
        rig.thin.desktop.apply(PRESS)
        return result

    monkeypatch.setattr(rig.thin, "play_pointer", run)
    submit(rig, pointer("a", "Click"))
    assert rig.settle().last.held is None
    assert len(rig.thin.end_rules) == 2
    assert [event[1] for event in rig.screen.events if event[0] == "apply"] == [HOVER, HOVER, PRESS]


def test_the_idle_timeout_counts_from_the_first_answer_of_a_slow_model(rig, monkeypatch):
    clock = PointerClock()
    monkeypatch.setattr(pointer_module, "time", clock)
    rig.thin.ends_with = PointerHow.COMPLETE
    rig.thin.commands = []
    play = rig.thin.play_pointer

    def run(instruction, view, timeout, stopped, end):
        result = play(instruction, view, timeout, stopped, end)
        clock.now += 2
        assert not stopped.is_set()
        rig.thin.desktop.apply(HOVER)
        assert stopped.deadline == clock.now + 1
        clock.now += 0.5
        rig.thin.desktop.apply(PRESS)
        return result

    monkeypatch.setattr(rig.thin, "play_pointer", run)
    submit(rig, pointer("a", "Click"))
    news = rig.settle()
    assert news.last.held is None
    assert len(rig.thin.end_rules) == 1
    assert any("left press at (120, 80)" in line for line in news.results)


def test_an_attempt_with_no_answer_waits_the_whole_timeout():
    stopped = threading.Event()
    attempt = pointer_module.Attempt(stopped, 0.01, Rect(0, 0, 100, 100))
    assert not attempt.wait(0.05)
    attempt.answered()
    assert attempt.wait(0.05)
    assert attempt.expired


def test_drag_can_continue_after_the_idle_deadline_inside_a_clipped_window(rig, monkeypatch):
    rig.screen.windows = (WindowInfo(7, "Editor", "Draft", Rect(-50, 40, 500, 300)),)
    rig.thin.ends_with = PointerHow.COMPLETE
    play = rig.thin.play_pointer

    def run(instruction, view, timeout, stopped, end):
        result = play(instruction, view, timeout, stopped, end)
        stopped.answered()
        stopped.deadline -= 1
        assert not stopped.is_set()
        rig.thin.desktop.apply(MouseCommand(ScreenPoint(140, 90), True, False, 0))
        return result

    monkeypatch.setattr(rig.thin, "play_pointer", run)
    submit(rig, PointerAction(id="a", tool="pointer", instruction="Drag", window=7))
    assert rig.settle().last.held is None
    assert f"pointer:Drag:{Rect(0,40,450,300)}:3" in rig.thin.calls
    assert len([event for event in rig.screen.events if event[0] == "apply"]) == 2


def test_an_action_hold_opens_only_after_every_reason_is_released():
    hold = desktop_module.ActionHold()
    hold.hold(desktop_module.QUESTION_HOLD)
    hold.hold(desktop_module.TYPING_HOLD)
    hold.release(desktop_module.TYPING_HOLD)

    assert not hold.released.is_set()

    stopped = threading.Event()
    stopped.set()
    with pytest.raises(desktop_module.ActionHeld, match="an answer to the question"):
        hold.wait(stopped)

    hold.release(desktop_module.QUESTION_HOLD)

    assert hold.released.is_set()
    hold.wait(threading.Event())


SCREEN = Rect(0, 0, 160, 100)


def jpeg_filled(view, color):
    buffer = io.BytesIO()
    Image.new("RGB", (view.w, view.h), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def timed_wait(rig, seconds):
    started = time.monotonic()
    submit(rig, wait("w", seconds))
    news = rig.settle()
    assert any(line.startswith("w wait") and line.endswith("done") for line in news.results)
    return time.monotonic() - started


def test_a_wait_ends_once_the_screen_changed_and_then_stayed_still(rig, monkeypatch):
    loaded_at = time.monotonic() + 0.3
    monkeypatch.setattr(
        rig.thin,
        "frame",
        lambda view: jpeg_filled(SCREEN, "black" if time.monotonic() > loaded_at else "white"),
    )

    assert timed_wait(rig, 10) < 3


def test_a_wait_on_a_screen_that_never_changes_runs_its_full_time(rig, monkeypatch):
    monkeypatch.setattr(rig.thin, "frame", lambda view: jpeg_filled(SCREEN, "white"))
    assert timed_wait(rig, 1.5) >= 1.5


def test_capture_noise_is_not_a_screen_change(rig):
    view = Rect(0, 0, 40, 30)
    gray = jpeg_filled(view, (120, 120, 120))
    assert not desktop_module.screen_changed(gray, jpeg_filled(view, (124, 124, 124)))
    assert desktop_module.screen_changed(gray, jpeg_filled(view, "black"))


def test_a_change_to_a_tiny_part_of_the_screen_is_not_a_screen_change(rig):
    view = Rect(0, 0, 400, 300)
    image = Image.new("RGB", (view.w, view.h), "white")
    image.paste("black", (0, 0, 20, 10))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    assert not desktop_module.screen_changed(jpeg_filled(view, "white"), buffer.getvalue())

import asyncio
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import click
import dexter_client.session as session_module
import httpx
import pytest
from dexter_client import Permission, PermissionMissing, ServerAddress
from pydantic import SecretStr
from PySide6.QtCore import QCoreApplication, QMetaObject, QObject, QSettings, Signal
from vla_client.session import PointerHow

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import open_skydive.app as app_module
from open_skydive.adapters.mac import InputMonitoringMissing
from open_skydive.agent.conversation import Conversation
from open_skydive.agent.model import Model, Verdict
from open_skydive.agent.reply import load_prompt, reply_schema
from open_skydive.agent.task import CONFIRM_CHOICES, Task
from open_skydive.app import App
from open_skydive.desktop import Desktop
from open_skydive.panel.panel import Panel, VoiceState, WorkState
from open_skydive.session_record import Sequences
from open_skydive.settings import Settings, Timings
from open_skydive.voice.backends import BackendUnavailable
from open_skydive.voice.transcription import (
    SpeechUpdate,
    TranscriptionError,
    TranscriptionFailure,
    Word,
)


@dataclass(frozen=True)
class FakeEvent:
    kind: str
    text: str
    question_id: str | None = None
    choices: tuple[str, ...] = ()
    confirm: bool = False


INBOX_WAIT_S = 30.0
SESSION_IDLE_S = 300
TASK_ENDS_WITHIN_S = 5.0
HANG_WAIT_S = 5.0
REPLY_WAIT_S = 30.0
WORD_S = 0.3
TIMINGS = Timings(
    snapshot_interval_ms=300,
    pause_snapshot_ms=90,
    end_pause_ms=700,
    observe_wait_ms=5,
)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeCaption:
    def __init__(self):
        self.shown = []
        self.clears = 0
        self.closed = 0

    def show(self, text, x, y):
        self.shown.append((text, x, y))

    def clear(self):
        self.clears += 1

    def close(self):
        self.closed += 1


class FakeTask:
    def __init__(self):
        self.sent = []
        self.decided = []
        self.instructions = []
        self.refuses = False
        self.stopped = threading.Event()
        self.finished = threading.Event()
        self.inbox = queue.Queue()
        self.hang = None
        self.keyboard = []
        self.on_stop = None
        self.started = threading.Event()

    def hold_keyboard(self):
        self.keyboard.append("hold")

    def release_keyboard(self):
        self.keyboard.append("release")

    def send(self, instruction, question_id):
        self.instructions.append(instruction)
        if self.refuses:
            return False
        self.sent.append((instruction.text, question_id))
        return True

    def decide_confirm(self, question_id, verdict):
        if self.refuses:
            return False
        self.decided.append((question_id, verdict))
        return True

    def emit(self, event):
        self.inbox.put(event)

    def stop(self):
        self.stopped.set()
        self.inbox.put(None)
        if self.on_stop is not None:
            self.on_stop()

    async def run(self):
        self.started.set()
        try:
            while True:
                item = await asyncio.to_thread(self.inbox.get, True, INBOX_WAIT_S)
                if item is None:
                    yield FakeEvent("stop", "Stopped")
                    return
                yield item
        finally:
            await self._finish()

    async def _finish(self):
        if self.hang is not None:
            await asyncio.to_thread(self.hang.wait, HANG_WAIT_S)
        self.finished.set()


class FakePanel(QObject):
    submitted = Signal(str)
    choice_picked = Signal(int)
    toggle_requested = Signal()
    stop_requested = Signal()
    quit_requested = Signal()
    typing_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self.input_window = object()
        self.notices_window = object()
        self.calls = []
        self.notices = []
        self.question = ("", [])
        self.running = False
        self.voices = [VoiceState.OFF]
        self.works = [WorkState.NONE]
        self.task = ""
        self.steps = ()
        self.show_steps = False
        self.show_speech = None

    def set_voice(self, voice):
        self.voices.append(voice)

    def set_work(self, work):
        self.works.append(work)

    def set_task(self, text):
        self.task = text

    def show(self):
        self.calls.append("show")

    def set_question(self, text, choices):
        self.question = (text, choices)

    def notify(self, text):
        self.notices.append(text)

    def set_running(self, active):
        self.running = active

    def set_steps(self, steps):
        self.steps = steps

    def set_show_steps(self, shown):
        self.show_steps = shown

    def set_show_speech(self, shown):
        self.show_speech = shown

    def set_model(self, text):
        self.calls.append(("set_model", text))


class FakeTray(QObject):
    toggle_requested = Signal()
    show_batch_steps_requested = Signal(bool)
    show_speech_requested = Signal(bool)
    new_conversation_requested = Signal()
    settings_requested = Signal()
    quit_requested = Signal()

    def __init__(self):
        super().__init__()
        self.listening = False
        self.task_running = False
        self.show_batch_steps = False
        self.show_speech = None
        self.shown = 0
        self.closed = 0

    def show(self):
        self.shown += 1

    def set_listening(self, active):
        self.listening = active

    def set_show_batch_steps(self, active):
        self.show_batch_steps = active

    def set_show_speech(self, active):
        self.show_speech = active

    def set_task_running(self, active):
        self.task_running = active

    def close(self):
        self.closed += 1


class FakeMac:
    def __init__(self, panel):
        self.panel = panel
        self.toggle = None
        self.stop = None
        self.shortcut = None
        self.focus_restores = 0
        self.closed = 0
        self.start_error = None
        self.focus_error = None
        self.cursor_at = (10.0, 20.0)
        self.missing = []
        self.permission_requests = 0

    def request_permissions(self):
        self.permission_requests += 1
        return list(self.missing)

    def cursor(self):
        return self.cursor_at

    def start(self, shortcut, toggle, stop, panel, panel_mouse_failed):
        if self.start_error is not None:
            raise self.start_error
        self.panel.calls.append("mac.start")
        self.shortcut, self.toggle, self.stop = shortcut, toggle, stop
        self.guarded_panel, self.panel_mouse_failed = panel, panel_mouse_failed

    def place(self, panel, notices):
        self.panel.calls.append("mac.place")

    def restore_focus(self):
        self.focus_restores += 1
        if self.focus_error is not None:
            raise self.focus_error

    def close(self):
        self.closed += 1


class FakeMicrophone(QObject):
    speech_started = Signal(int)
    snapshot = Signal(int, bytes)
    silence = Signal(int, int, int)
    finished = Signal(int, bytes)
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self.starts = 0
        self.stops = 0
        self.start_error = None
        self.missing = []
        self.permission_requests = 0

    def request_permission(self):
        self.permission_requests += 1
        return list(self.missing)

    def start(self):
        self.starts += 1
        if self.start_error is not None:
            self.error.emit(self.start_error)

    def stop(self):
        self.stops += 1


class FakeTranscriber(QObject):
    updated = Signal(object)
    failed = Signal(object)

    def __init__(self):
        super().__init__()
        self.listened = []
        self.finishes = []
        self.discards = 0
        self.closed = 0

    def listen(self, utterance_id, pcm):
        self.listened.append((utterance_id, pcm))

    def finish(self, utterance_id, pcm):
        self.finishes.append((utterance_id, pcm))

    def discard(self):
        self.discards += 1

    def close(self):
        self.closed += 1


def words_of(text, start_s=0.0):
    return tuple(
        Word(word, start_s + index * WORD_S, start_s + (index + 1) * WORD_S)
        for index, word in enumerate(text.split())
    )


def heard(text, utterance_id=1, revision=1, final=False):
    words = words_of(text)
    return SpeechUpdate(utterance_id, revision, words, (), final, words[-1].end_s if words else 0.0)


class FakeDexterCheck:
    def __init__(self):
        self.text = None
        self.error = None
        self.gate = threading.Event()
        self.gate.set()

    def __call__(self):
        assert self.gate.wait(TASK_ENDS_WITHIN_S)
        if self.error is not None:
            raise self.error
        return self.text


@dataclass
class Rig:
    app: App
    panel: FakePanel
    mac: FakeMac
    microphone: FakeMicrophone
    transcriber: FakeTranscriber
    tasks: list
    exits: list
    caption: FakeCaption
    tray: FakeTray
    preferences: QSettings
    sessions: Path
    clock: "Clock"
    dexter_check: FakeDexterCheck


@pytest.fixture
def rig(qtbot, monkeypatch, tmp_path):
    exits = []
    monkeypatch.setattr(QCoreApplication, "exit", staticmethod(exits.append))
    panel = FakePanel()
    mac = FakeMac(panel)
    microphone = FakeMicrophone()
    transcriber = FakeTranscriber()
    tasks = []

    def make_task(record):
        tasks.append(FakeTask())
        tasks[-1].record = record
        return tasks[-1]

    settings = SimpleNamespace(
        openai_model="demo-model",
        openai_base_url="https://models.example.com/v1",
        dexter_server_url="ws://127.0.0.1:8765/ws",
        listen_shortcut="alt_r",
        timings=TIMINGS,
    )
    caption = FakeCaption()
    tray = FakeTray()
    preferences = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    clock = Clock()
    sequences = Sequences(tmp_path / "sessions", SESSION_IDLE_S, {}, clock)
    dexter_check = FakeDexterCheck()
    app = App(
        settings,
        panel,
        mac,
        microphone,
        transcriber,
        make_task,
        caption,
        tray,
        preferences,
        lambda: Conversation(load_prompt(), reply_schema()),
        sequences,
        dexter_check,
    )
    yield Rig(
        app,
        panel,
        mac,
        microphone,
        transcriber,
        tasks,
        exits,
        caption,
        tray,
        preferences,
        tmp_path / "sessions",
        clock,
        dexter_check,
    )
    dexter_check.gate.set()
    app.quit()
    for task in tasks:
        if task.hang is not None:
            task.hang.set()
        task.inbox.put(None)
        assert task.finished.wait(TASK_ENDS_WITHIN_S)


def speak(rig, text, utterance_id=1):
    rig.microphone.speech_started.emit(utterance_id)
    rig.microphone.finished.emit(utterance_id, b"pcm")
    rig.transcriber.updated.emit(heard(text, utterance_id, final=True))


def test_start_shows_the_model_and_where_data_goes_before_any_task(rig):
    rig.app.start()

    kind, text = rig.panel.calls[0]
    assert kind == "set_model"
    assert "demo-model" in text
    assert "https://models.example.com/v1" in text
    assert "Audio stays on this Mac" in text
    assert rig.panel.calls[1:] == ["mac.place", "show", "mac.start"]
    assert rig.mac.guarded_panel is rig.panel.input_window
    rig.mac.panel_mouse_failed("The panel stopped taking your clicks: tap gone")
    assert rig.panel.notices[-1] == "The panel stopped taking your clicks: tap gone"
    assert rig.mac.shortcut == "alt_r"
    assert rig.tasks == []


def test_the_dexter_check_runs_in_the_background_and_shows_its_problem(rig, qtbot):
    rig.dexter_check.text = (
        "Dexter is starting, ready in about 40 s. The agent clicks by pixel until then."
    )
    rig.dexter_check.gate.clear()
    rig.app.start()
    rig.app.submit("open notes")
    assert rig.tasks[0].sent == [("open notes", None)]
    assert not any("Dexter is starting" in notice for notice in rig.panel.notices)
    rig.dexter_check.gate.set()
    qtbot.waitUntil(lambda: rig.dexter_check.text in rig.panel.notices, timeout=5000)


def test_the_dexter_check_stays_quiet_when_a_task_already_said_dexter_is_unavailable(rig, qtbot):
    rig.dexter_check.text = "Dexter is off because DEXTER_SERVER_URL is not set."
    rig.dexter_check.gate.clear()
    rig.app.start()
    assert rig.app.pointer_notices.claim()
    rig.dexter_check.gate.set()
    qtbot.wait(200)
    assert rig.dexter_check.text not in rig.panel.notices


def test_a_failed_dexter_check_shows_its_error(rig, qtbot):
    rig.dexter_check.error = RuntimeError("probe exploded")
    rig.app.start()
    qtbot.waitUntil(
        lambda: any(
            "The Dexter check failed: probe exploded" in notice for notice in rig.panel.notices
        ),
        timeout=5000,
    )


def test_a_dexter_check_that_finds_no_problem_shows_nothing(rig, qtbot):
    rig.app.start()
    qtbot.wait(100)
    assert not any("Dexter" in notice for notice in rig.panel.notices)


def test_first_typed_message_starts_a_task_and_later_ones_steer_it(rig):
    rig.app.submit("open notes")
    rig.app.submit("use the blue one")

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == [("open notes", None), ("use the blue one", None)]
    assert rig.panel.running


def test_a_task_shows_its_text_and_states_from_thinking_to_done_then_clears_the_text(rig, qtbot):
    rig.app.submit("open notes")
    task = rig.tasks[0]

    assert rig.panel.task == "open notes"
    assert rig.panel.works[-1] == WorkState.THINKING

    task.emit(FakeEvent("acting", "Sent 1 steps."))
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.ACTING, timeout=5000)
    task.emit(FakeEvent("question", "Which?", "q1", ("a",)))
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.ASKING, timeout=5000)
    task.emit(FakeEvent("answer_accepted", "a"))
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.THINKING, timeout=5000)
    assert rig.panel.task == "open notes"
    task.emit(FakeEvent("finish", "Done"))
    task.inbox.put(None)
    qtbot.waitUntil(lambda: not rig.panel.running, timeout=5000)

    assert rig.panel.works[-1] == WorkState.DONE
    assert rig.panel.task == ""


def test_the_task_pill_shows_the_first_message_and_every_later_one_in_order(rig):
    rig.app.submit("Hey, could you please add")
    rig.app.submit("a note called groceries")
    rig.app.submit("and make it blue")

    assert rig.panel.task == "Hey, could you please add a note called groceries and make it blue"


def test_the_task_pill_includes_spoken_fragments_and_answers(rig, qtbot):
    speak(rig, "Hey, could you please add", utterance_id=1)
    assert rig.tasks[0].sent == []
    speak(rig, "a note", utterance_id=2)
    qtbot.waitUntil(lambda: rig.panel.task.endswith("a note"), timeout=5000)
    rig.app.submit("the blue one")

    assert rig.panel.task == "Hey, could you please add a note the blue one"


def test_the_task_pill_clears_on_stop_and_the_next_task_starts_from_its_own_text(rig):
    rig.app.submit("first")
    rig.app.submit("second")
    rig.app.stop()

    assert rig.panel.task == ""

    rig.app.submit("third")

    assert rig.panel.task == "third"


def test_start_shows_the_tray(rig):
    rig.app.start()

    assert rig.tray.shown == 1


def test_show_batch_steps_is_off_by_default(rig):
    assert rig.app.show_batch_steps is False
    assert rig.tray.show_batch_steps is False


def test_the_tray_toggle_sets_the_preference_and_notifies_listeners(rig):
    seen = []
    rig.app.show_batch_steps_changed.connect(seen.append)

    rig.tray.show_batch_steps_requested.emit(True)

    assert rig.app.show_batch_steps is True
    assert seen == [True]
    assert rig.preferences.value("show_batch_steps", False, type=bool) is True


def test_setting_the_property_updates_the_tray_check(rig):
    rig.app.show_batch_steps = True

    assert rig.tray.show_batch_steps is True


def test_setting_the_same_value_emits_no_change(rig):
    seen = []
    rig.app.show_batch_steps_changed.connect(seen.append)

    rig.app.show_batch_steps = False

    assert seen == []


def test_the_preference_survives_a_new_app_on_the_same_settings(rig):
    rig.tray.show_batch_steps_requested.emit(True)
    again = QSettings(rig.preferences.fileName(), QSettings.Format.IniFormat)

    assert again.value("show_batch_steps", False, type=bool) is True


def test_my_speech_shows_by_default_in_the_tray_and_the_panel(rig):
    assert rig.app.show_speech is True
    assert rig.tray.show_speech is True
    assert rig.panel.show_speech is True


def test_the_speech_toggle_hides_the_pill_and_survives_a_new_app(rig):
    rig.tray.show_speech_requested.emit(False)
    again = QSettings(rig.preferences.fileName(), QSettings.Format.IniFormat)

    assert rig.app.show_speech is False
    assert rig.tray.show_speech is False
    assert rig.panel.show_speech is False
    assert again.value("show_speech", True, type=bool) is False


def test_the_tray_listening_item_uses_the_same_toggle_as_the_shortcut(rig):
    rig.app.start()
    rig.tray.toggle_requested.emit()

    assert rig.microphone.starts == 1
    assert rig.tray.listening is True
    assert rig.panel.voices[-1] == VoiceState.LISTENING

    rig.mac.toggle()

    assert rig.microphone.stops == 1
    assert rig.tray.listening is False


def test_a_microphone_error_clears_the_tray_listening_check(rig):
    rig.microphone.start_error = "no microphone"
    rig.app.toggle_listening()

    assert rig.tray.listening is False


def test_the_tray_quit_item_quits(rig):
    rig.tray.quit_requested.emit()

    assert rig.exits == [0]
    assert rig.tray.closed == 1


def test_the_tray_settings_item_opens_the_env_file_in_the_default_text_editor(rig, monkeypatch):
    calls = []
    monkeypatch.setattr(
        app_module.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )

    rig.tray.settings_requested.emit()

    assert calls == [["open", "-t", str(Path(".env").resolve())]]


def test_a_settings_file_that_does_not_open_shows_a_notice(rig, monkeypatch):
    def refuse(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="The file does not exist.\n")

    monkeypatch.setattr(app_module.subprocess, "run", refuse)

    rig.tray.settings_requested.emit()

    assert rig.panel.notices == ["The settings file did not open: The file does not exist."]


def conversation_text(rig):
    messages = rig.app.conversation.messages("state", b"jpeg")
    return "\n".join(str(message["content"]) for message in messages)


def test_every_task_gets_the_same_conversation(rig):
    first = rig.app.conversation
    rig.app.submit("first task")
    rig.app.stop()
    rig.app.submit("second task")

    assert rig.app.conversation is first


def test_a_stopped_task_leaves_a_note_for_the_model(rig):
    rig.app.submit("first task")
    rig.app.stop()

    assert app_module.STOP_NOTE in conversation_text(rig)


def test_the_stop_note_lands_after_the_task_is_told_to_stop(rig):
    rig.app.submit("first task")
    seen = []
    rig.tasks[0].on_stop = lambda: seen.append(app_module.STOP_NOTE in conversation_text(rig))
    rig.app.stop()

    assert seen == [False]
    assert app_module.STOP_NOTE in conversation_text(rig)


def test_stop_with_no_task_leaves_no_note(rig):
    rig.app.stop()

    assert app_module.STOP_NOTE not in conversation_text(rig)


def test_a_task_that_finishes_by_itself_leaves_no_stop_note(rig, qtbot):
    rig.app.submit("first task")
    rig.tasks[0].inbox.put(None)
    qtbot.waitUntil(lambda: not rig.panel.running, timeout=5000)

    assert app_module.STOP_NOTE not in conversation_text(rig)


def test_new_conversation_clears_the_history(rig):
    rig.app.conversation.add_user("first task", None)
    rig.app.submit("first task")
    rig.app.stop()

    rig.app.new_conversation()

    assert "first task" not in conversation_text(rig)
    assert app_module.STOP_NOTE not in conversation_text(rig)


def test_new_conversation_is_refused_while_a_task_runs(rig):
    rig.app.conversation.add_user("first task", None)
    rig.app.submit("first task")

    with pytest.raises(RuntimeError, match="task is running"):
        rig.app.new_conversation()

    assert "first task" in conversation_text(rig)


def test_the_tray_new_conversation_item_clears_the_history_when_idle(rig):
    rig.app.conversation.add_user("first task", None)
    rig.app.submit("first task")
    rig.app.stop()

    rig.tray.new_conversation_requested.emit()

    assert "first task" not in conversation_text(rig)


def test_the_tray_new_conversation_item_shows_a_notice_while_a_task_runs(rig):
    rig.app.submit("first task")

    rig.tray.new_conversation_requested.emit()

    assert rig.panel.notices == ["A task is running. Stop it before you start a new conversation."]


def test_the_tray_disables_new_conversation_while_a_task_runs(rig):
    assert rig.tray.task_running is False

    rig.app.submit("first task")
    assert rig.tray.task_running is True

    rig.app.stop()
    assert rig.tray.task_running is False


def test_an_error_event_shows_the_error_state(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("error", "broke"))

    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.ERROR, timeout=5000)


def test_stop_shows_stopping_until_the_task_ends_and_clears_the_task(rig, qtbot):
    rig.app.submit("open notes")
    release = threading.Event()
    rig.tasks[0].hang = release

    rig.app.stop()

    assert rig.panel.works[-1] == WorkState.STOPPING
    assert rig.panel.task == ""
    release.set()
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.NONE, timeout=5000)


def test_a_new_task_during_stopping_shows_its_own_work_and_starts_after_the_old_task_ends(
    rig, qtbot
):
    rig.app.submit("open notes")
    release = threading.Event()
    rig.tasks[0].hang = release
    rig.app.stop()

    rig.app.submit("open mail")

    assert rig.panel.works[-1] == WorkState.THINKING
    assert not rig.tasks[1].started.wait(0.3)
    release.set()
    qtbot.waitUntil(rig.tasks[1].started.is_set, timeout=5000)
    assert rig.tasks[0].finished.is_set()
    assert rig.panel.works[-1] == WorkState.THINKING
    rig.tasks[1].emit(FakeEvent("finish", "Done"))
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.DONE, timeout=5000)


def test_a_waiting_event_shows_no_work_and_keeps_the_task_open(rig, qtbot):
    rig.app.submit("open notes")

    rig.tasks[0].emit(FakeEvent("waiting", "Waiting for your next message."))
    qtbot.waitUntil(lambda: rig.panel.works[-1] == WorkState.NONE, timeout=5000)

    assert rig.panel.running
    assert rig.panel.notices == []


def test_speech_shows_hearing_then_transcribing_then_thinking(rig):
    rig.microphone.speech_started.emit(1)
    assert rig.panel.voices[-1] == VoiceState.HEARING

    rig.microphone.finished.emit(1, b"audio")
    assert rig.panel.voices[-1] == VoiceState.TRANSCRIBING
    assert rig.transcriber.finishes == [(1, b"audio")]

    rig.transcriber.updated.emit(heard("open notes", final=True))

    assert rig.panel.task == "open notes"
    assert rig.panel.works[-1] == WorkState.THINKING
    assert rig.panel.voices[-1] == VoiceState.OFF


def test_speech_during_a_task_keeps_both_the_voice_and_the_work(rig, qtbot):
    rig.app.toggle_listening()
    rig.app.submit("open notes")
    rig.microphone.speech_started.emit(1)

    emit_and_wait(rig, qtbot, FakeEvent("acting", "Sent 1 steps."))

    assert rig.panel.voices[-1] == VoiceState.HEARING
    assert rig.panel.works[-1] == WorkState.ACTING


def test_the_end_of_one_utterance_keeps_hearing_for_the_next_open_one(rig):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)
    rig.microphone.finished.emit(1, b"pcm")
    rig.microphone.speech_started.emit(2)

    rig.transcriber.updated.emit(heard("open notes", 1, final=True))

    assert rig.panel.voices[-1] == VoiceState.HEARING


def test_a_draft_run_with_no_instruction_shows_no_work(rig):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes app and make", 1))
    assert len(rig.tasks) == 1

    rig.microphone.error.emit("Microphone lost")

    assert rig.panel.works[-1] == WorkState.NONE
    assert rig.panel.voices[-1] == VoiceState.OFF
    assert rig.tasks[0].stopped.is_set()


def test_a_failed_final_transcription_drops_the_utterance_and_its_draft_run(rig):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes app and make", 1))
    rig.microphone.finished.emit(1, b"pcm")

    rig.transcriber.failed.emit(TranscriptionFailure(1, True, "parakeet failed"))

    assert rig.panel.voices[-1] == VoiceState.LISTENING
    assert rig.tasks[0].stopped.is_set()
    speak(rig, "open notes", utterance_id=2)
    assert rig.tasks[1].sent == [("open notes", None)]


def emit_and_wait(rig, qtbot, event):
    rig.tasks[0].emit(event)
    qtbot.waitUntil(lambda: _landed(rig, event), timeout=1000)


def _landed(rig, event):
    if event.text in rig.panel.notices:
        return True
    try:
        work = WorkState(event.kind)
    except ValueError:
        return False
    return rig.panel.works[-1] == work


def test_a_say_becomes_a_caption_at_the_cursor_and_no_notice(rig, qtbot):
    rig.app.submit("open notes")
    rig.mac.cursor_at = (300.0, 400.0)

    rig.tasks[0].emit(FakeEvent("say", "Opening the menu."))
    qtbot.waitUntil(lambda: bool(rig.caption.shown), timeout=5000)

    assert rig.caption.shown == [("Opening the menu.", 300.0, 400.0)]
    assert rig.panel.notices == []


def test_notices_errors_and_final_answers_stay_notices_and_make_no_caption(rig, qtbot):
    rig.app.submit("open notes")

    emit_and_wait(rig, qtbot, FakeEvent("notice", "The agent is waiting for you."))
    emit_and_wait(rig, qtbot, FakeEvent("error", "broke"))
    emit_and_wait(rig, qtbot, FakeEvent("finish", "All done."))

    assert rig.panel.notices == ["The agent is waiting for you.", "broke", "All done."]
    assert rig.caption.shown == []


def test_acting_and_thinking_events_change_only_the_state(rig, qtbot):
    rig.app.submit("open notes")

    emit_and_wait(rig, qtbot, FakeEvent("acting", "Sent 8 steps."))
    emit_and_wait(rig, qtbot, FakeEvent("thinking", "Thinking"))

    assert rig.panel.notices == []
    assert rig.caption.shown == []
    assert WorkState.ACTING in rig.panel.works
    assert rig.panel.works[-1] == WorkState.THINKING


def test_the_caption_clears_when_the_task_ends_and_on_stop_and_closes_on_quit(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("finish", "Done"))
    rig.tasks[0].inbox.put(None)
    qtbot.waitUntil(lambda: not rig.panel.running, timeout=5000)
    assert rig.caption.clears >= 1

    clears = rig.caption.clears
    rig.app.stop()
    assert rig.caption.clears == clears + 1

    rig.app.quit()
    assert rig.caption.closed == 1
    assert rig.transcriber.closed == 1


def test_a_task_thread_restores_focus_on_the_main_thread(rig, qtbot):
    threads = []
    rig.mac.restore_focus = lambda: threads.append(threading.current_thread())
    errors = []

    def from_task():
        try:
            rig.app.restore_focus_from_task()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    worker = threading.Thread(target=from_task)
    worker.start()
    qtbot.waitUntil(lambda: not worker.is_alive(), timeout=5000)

    assert errors == []
    assert threads == [threading.main_thread()]


def test_a_focus_failure_reaches_the_task_thread(rig, qtbot):
    rig.mac.focus_error = RuntimeError("no focus")
    errors = []

    def from_task():
        try:
            rig.app.restore_focus_from_task()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    worker = threading.Thread(target=from_task)
    worker.start()
    qtbot.waitUntil(lambda: not worker.is_alive(), timeout=5000)

    assert [str(error) for error in errors] == ["no focus"]


def test_snapshots_reach_the_transcriber_only_for_a_heard_utterance(rig):
    rig.microphone.snapshot.emit(4, b"unheard")
    rig.microphone.speech_started.emit(4)
    rig.microphone.snapshot.emit(4, b"heard")

    assert rig.transcriber.listened == [(4, b"heard")]


def test_a_stable_complete_sentence_reaches_the_task_while_speech_goes_on(rig):
    rig.microphone.speech_started.emit(1)

    rig.transcriber.updated.emit(heard("Draw three rectangles. Make them"))

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == [("Draw three rectangles.", None)]
    assert rig.panel.running


def test_a_sentence_goes_out_once_its_ending_is_stable_without_waiting_for_a_pause(rig):
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes app"))
    assert [task.sent for task in rig.tasks] == [[]]

    rig.transcriber.updated.emit(heard("open the notes app.", revision=2))

    assert rig.tasks[0].sent == [("open the notes app.", None)]


def test_speech_opens_a_task_without_sending_partial_words(rig):
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the"))
    assert len(rig.tasks) == 1

    rig.transcriber.updated.emit(heard("open the notes", revision=2))

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == []
    assert not rig.panel.running


def test_the_early_task_gets_the_instruction_when_the_utterance_ends(rig):
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes"))

    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("open the notes app", revision=2, final=True))

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == [("open the notes app", None)]
    assert rig.panel.running


def test_an_early_task_is_released_quietly_when_speech_gives_no_instruction(rig, qtbot):
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes"))

    rig.microphone.finished.emit(1, b"pcm")

    rig.transcriber.updated.emit(SpeechUpdate(1, 2, (), (), True, 0.0))
    qtbot.waitUntil(lambda: rig.tasks[0].finished.is_set(), timeout=5000)
    qtbot.wait(50)

    assert rig.tasks[0].stopped.is_set()
    assert rig.panel.notices == []
    assert rig.app.idle()
    assert app_module.STOP_NOTE not in conversation_text(rig)


def test_a_one_word_instruction_goes_to_the_running_task_when_the_utterance_ends(rig):
    rig.app.submit("draw three rectangles")
    rig.microphone.speech_started.emit(1)

    rig.transcriber.updated.emit(heard("green"))
    assert rig.tasks[0].sent == [("draw three rectangles", None)]

    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("green", revision=2, final=True))

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent[-1] == ("green", None)


def test_a_permission_answer_waits_for_final(rig, qtbot):
    rig.app.submit("send the draft")
    rig.tasks[0].emit(FakeEvent("question", "Send it?", "c1", CONFIRM_CHOICES, confirm=True))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Send it?", timeout=5000)
    rig.microphone.speech_started.emit(1)

    rig.transcriber.updated.emit(heard("approve it now please"))

    assert len(rig.tasks[0].sent) == 1


@pytest.mark.parametrize("spoken", ["Approve.", "Approve, actually no.", "Yes, but later."])
def test_a_spoken_permission_answer_is_judged_as_a_whole(rig, qtbot, spoken):
    rig.app.submit("send the draft")
    rig.tasks[0].emit(FakeEvent("question", "Send it?", "c1", CONFIRM_CHOICES, confirm=True))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Send it?", timeout=5000)

    speak(rig, spoken)

    answer = rig.tasks[0].sent[1]
    assert answer == (spoken, "c1")


def test_muting_drops_unfinished_speech_and_the_task_goes_on(rig):
    rig.app.toggle_listening()
    rig.app.submit("draw three rectangles")
    rig.microphone.speech_started.emit(1)

    rig.app.toggle_listening()
    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("make them green", final=True))

    assert rig.tasks[0].sent == [("draw three rectangles", None)]
    assert rig.transcriber.discards == 1
    assert not rig.tasks[0].stopped.is_set()


def test_muting_releases_an_early_task(rig, qtbot):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)
    rig.transcriber.updated.emit(heard("open the notes"))

    rig.app.toggle_listening()

    assert rig.tasks[0].stopped.is_set()
    assert rig.app.idle()
    assert not rig.panel.running


def test_an_utterance_with_no_words_starts_nothing_and_shows_listening(rig):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)

    rig.microphone.finished.emit(1, b"pcm")

    rig.transcriber.updated.emit(SpeechUpdate(1, 1, (), (), True, 0.0))

    assert rig.tasks[0].stopped.is_set()
    assert rig.panel.notices == []
    assert rig.panel.voices[-1] == VoiceState.LISTENING


def test_an_utterance_with_no_words_during_a_question_sends_nothing(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("question", "Which?", "q1", ("a", "b")))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Which?", timeout=5000)
    sent = list(rig.tasks[0].sent)

    rig.microphone.speech_started.emit(1)
    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(SpeechUpdate(1, 1, (), (), True, 0.0))

    assert rig.tasks[0].sent == sent
    assert rig.panel.notices == []


def test_a_toggle_after_a_stopped_task_changes_the_visible_state(rig, caplog):
    rig.app.submit("open notes")
    rig.app.stop()
    assert rig.panel.voices[-1] == VoiceState.OFF

    with caplog.at_level("INFO"):
        rig.app.toggle_listening()
        assert rig.panel.voices[-1] == VoiceState.LISTENING
        rig.app.toggle_listening()
    assert rig.panel.voices[-1] == VoiceState.OFF
    assert "listening is now True" in caplog.text
    assert "listening is now False" in caplog.text


def test_a_toggle_after_hearing_cut_short_shows_the_listening_state(rig):
    rig.app.toggle_listening()
    rig.microphone.speech_started.emit(1)
    assert rig.panel.voices[-1] == VoiceState.HEARING

    rig.app.toggle_listening()
    rig.app.toggle_listening()

    assert rig.panel.voices[-1] == VoiceState.LISTENING


def test_a_toggle_while_a_task_runs_keeps_the_task_state(rig):
    rig.app.submit("open notes")

    rig.app.toggle_listening()

    assert rig.panel.works[-1] == WorkState.THINKING
    assert rig.panel.voices[-1] == VoiceState.LISTENING


def test_every_message_sent_to_the_task_is_logged(rig, caplog):
    with caplog.at_level("INFO"):
        rig.app.submit("open notes")
        rig.app.submit("make it blue")

    assert "to the task (answer to None): open notes" in caplog.text
    assert "to the task (answer to None): make it blue" in caplog.text


def test_blank_text_is_rejected(rig):
    with pytest.raises(ValueError, match="blank"):
        rig.app.submit("   ")

    assert rig.tasks == []


def test_panel_submission_restores_focus_to_the_target_app_and_ignores_blank_text(rig):
    rig.panel.submitted.emit("  ")
    rig.panel.submitted.emit("open notes")

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == [("open notes", None)]
    assert rig.mac.focus_restores == 1


def test_a_focus_failure_on_a_typed_submit_is_shown_and_logged(rig, caplog):
    rig.mac.focus_error = RuntimeError("Chrome did not come forward")

    with caplog.at_level("INFO"):
        rig.panel.submitted.emit("open notes")

    assert rig.tasks == []
    assert rig.panel.notices == ["The message was not sent: Chrome did not come forward"]
    assert "typed submit failed" in caplog.text
    assert "Chrome did not come forward" in caplog.text


def test_a_task_that_fails_to_build_is_shown_and_logged(rig, caplog):
    def broken(record):
        raise ConnectionError("no route")

    rig.app._make_task = broken

    with caplog.at_level("INFO"):
        rig.panel.submitted.emit("open notes")

    assert rig.panel.notices == ["The message was not sent: no route"]
    assert not rig.panel.running
    assert "no route" in caplog.text


def test_spoken_utterances_reach_the_active_task_in_order(rig):
    rig.app.submit("open notes")

    speak(rig, "make it bigger", utterance_id=1)
    speak(rig, "no, smaller", utterance_id=2)

    assert rig.tasks[0].sent[1:] == [("make it bigger", None), ("no, smaller", None)]


def test_a_spoken_first_message_starts_a_task(rig):
    speak(rig, "open notes")

    assert len(rig.tasks) == 1
    assert rig.tasks[0].sent == [("open notes", None)]


def test_speech_begun_before_stop_is_dropped_even_when_a_new_task_started(rig):
    rig.app.submit("first task")
    rig.microphone.speech_started.emit(1)

    rig.app.stop()
    rig.app.submit("second task")
    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("belongs to the first task", final=True))
    speak(rig, "belongs to the second task", utterance_id=2)

    assert rig.tasks[0].sent == [("first task", None)]
    assert rig.tasks[1].sent == [("second task", None), ("belongs to the second task", None)]


def test_speech_that_runs_across_a_finished_task_starts_the_next_task(rig, qtbot):
    rig.app.submit("first task")
    rig.microphone.speech_started.emit(1)
    rig.tasks[0].emit(FakeEvent("finish", "Done"))
    rig.tasks[0].emit(None)
    qtbot.waitUntil(lambda: not rig.panel.running, timeout=5000)

    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("make it bigger", final=True))

    assert rig.tasks[0].sent == [("first task", None)]
    assert rig.tasks[1].sent == [("make it bigger", None)]
    assert not any("task ended" in notice for notice in rig.panel.notices)


@pytest.mark.parametrize("control", ["panel_button", "escape"])
def test_both_stop_controls_take_the_same_path(rig, qtbot, control):
    rig.app.start()
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("question", "Which?", "q1", ("a", "b")))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Which?", timeout=5000)

    if control == "panel_button":
        rig.panel.stop_requested.emit()
    else:
        rig.mac.stop()
    qtbot.waitUntil(lambda: rig.tasks[0].finished.is_set(), timeout=5000)

    assert rig.tasks[0].stopped.is_set()
    assert not rig.panel.running
    assert rig.panel.question == ("", [])
    assert "Stopped" in rig.panel.notices


def test_stop_works_while_the_model_call_is_pending(rig, qtbot):
    rig.app.submit("open notes")

    rig.app.stop()

    assert rig.tasks[0].stopped.is_set()
    assert not rig.panel.running
    qtbot.waitUntil(lambda: rig.tasks[0].finished.is_set(), timeout=5000)


def test_events_from_a_stopped_task_do_not_reach_the_panel(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("notice", "late notice"))
    rig.tasks[0].emit(FakeEvent("finish", "late finish"))

    rig.app.stop()
    qtbot.waitUntil(lambda: "Stopped" in rig.panel.notices, timeout=5000)

    assert "late notice" not in rig.panel.notices
    assert "late finish" not in rig.panel.notices


def test_input_after_stop_starts_a_fresh_task(rig):
    rig.app.submit("first")
    rig.app.stop()
    rig.app.submit("second")

    assert len(rig.tasks) == 2
    assert rig.tasks[1].sent == [("second", None)]
    assert rig.panel.running


def test_a_typed_answer_keeps_its_question_id_until_the_answer_is_accepted(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("question", "Which title?", "q1", ("Draft", "Agenda")))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Which title?", timeout=5000)

    rig.app.submit("Agenda")
    rig.tasks[0].emit(FakeEvent("answer_accepted", "", "q1"))
    qtbot.waitUntil(lambda: rig.panel.question == ("", []), timeout=5000)
    rig.app.submit("thanks")

    assert rig.panel.question == ("", [])
    assert rig.tasks[0].sent[1:] == [("Agenda", "q1"), ("thanks", None)]


def test_an_approval_button_sends_its_verdict_and_no_message(rig, qtbot):
    rig.app.submit("send the draft")
    rig.tasks[0].emit(FakeEvent("question", "Send it?", "c1", CONFIRM_CHOICES, confirm=True))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Send it?", timeout=5000)

    rig.panel.choice_picked.emit(1)

    assert rig.tasks[0].decided == [("c1", Verdict.REJECT)]
    assert rig.tasks[0].sent == [("send the draft", None)]


def test_a_choice_button_of_an_agent_question_sends_its_text_as_the_answer(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("question", "Which title?", "q1", ("Draft", "Agenda")))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Which title?", timeout=5000)

    rig.panel.choice_picked.emit(1)

    assert rig.tasks[0].sent[1] == ("Agenda", "q1")
    assert rig.tasks[0].decided == []


def test_a_spoken_answer_keeps_the_question_id_it_was_spoken_under(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("question", "Which title?", "q1", ("Draft", "Agenda")))
    qtbot.waitUntil(lambda: rig.panel.question[0] == "Which title?", timeout=5000)
    rig.microphone.speech_started.emit(1)
    rig.tasks[0].emit(FakeEvent("answer_accepted", "", "q1"))
    qtbot.waitUntil(lambda: rig.panel.question == ("", []), timeout=5000)

    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("Agenda", final=True))

    assert rig.tasks[0].sent[1] == ("Agenda", "q1")


def test_progress_finish_and_error_events_become_notices(rig, qtbot):
    rig.app.submit("open notes")
    rig.tasks[0].emit(FakeEvent("notice", "Opening Notes"))
    rig.tasks[0].emit(FakeEvent("error", "Model unreachable"))
    rig.tasks[0].emit(FakeEvent("finish", "Done"))

    qtbot.waitUntil(lambda: "Done" in rig.panel.notices, timeout=5000)

    assert rig.panel.notices == ["Opening Notes", "Model unreachable", "Done"]


def test_toggle_listening_starts_and_stops_the_microphone(rig):
    rig.app.toggle_listening()

    assert rig.microphone.starts == 1
    assert rig.panel.voices[-1] == VoiceState.LISTENING

    rig.app.toggle_listening()

    assert rig.microphone.stops == 1
    assert rig.panel.voices[-1] == VoiceState.OFF


def test_the_shortcut_and_the_panel_button_both_toggle_listening(rig):
    rig.app.start()

    rig.mac.toggle()
    rig.panel.toggle_requested.emit()

    assert rig.microphone.starts == 1
    assert rig.microphone.stops == 1


def test_listening_does_not_stop_the_task(rig):
    rig.app.submit("open notes")

    rig.app.toggle_listening()
    rig.app.toggle_listening()

    assert not rig.tasks[0].stopped.is_set()


def test_a_microphone_error_is_shown_and_listening_ends(rig):
    rig.app.toggle_listening()

    rig.microphone.error.emit("Microphone permission is off")

    assert rig.panel.voices[-1] == VoiceState.OFF
    assert "Microphone permission is off" in rig.panel.notices


def test_a_transcription_failure_is_shown_and_the_next_utterance_still_works(rig):
    rig.app.submit("open notes")
    rig.microphone.speech_started.emit(1)
    rig.transcriber.failed.emit(TranscriptionFailure(1, False, "parakeet failed"))

    speak(rig, "make it bigger", utterance_id=2)

    assert any("parakeet failed" in notice for notice in rig.panel.notices)
    assert rig.tasks[0].sent[1] == ("make it bigger", None)


def test_silent_utterances_are_ignored(rig):
    rig.microphone.speech_started.emit(1)
    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(SpeechUpdate(1, 1, (), (), True, 0.0))
    speak(rig, "open notes", utterance_id=2)

    assert rig.tasks[0].stopped.is_set()
    assert rig.tasks[1].sent == [("open notes", None)]


def test_quit_stops_the_task_and_shuts_everything_down(rig):
    rig.app.start()
    rig.app.submit("open notes")
    rig.app.toggle_listening()

    rig.app.quit()

    assert rig.tasks[0].stopped.is_set()
    assert rig.tasks[0].finished.is_set()
    assert rig.microphone.stops == 1
    assert rig.mac.closed == 1
    assert rig.transcriber.closed == 1


def test_the_panel_quit_button_quits(rig):
    rig.app.submit("open notes")

    rig.panel.quit_requested.emit()

    assert rig.tasks[0].stopped.is_set()
    assert rig.mac.closed == 1


def test_input_after_quit_is_refused(rig):
    rig.app.quit()

    with pytest.raises(RuntimeError, match="quit"):
        rig.app.submit("open notes")


def test_quit_exits_qt_with_code_zero_when_the_task_ends(rig):
    rig.app.submit("open notes")

    rig.app.quit()

    assert rig.exits == [0]


def test_quit_that_times_out_shows_a_notice_and_still_exits_qt_with_a_failure_code(
    rig, monkeypatch
):
    monkeypatch.setattr(app_module, "SHUTDOWN_WAIT_S", 0.2)
    rig.app.submit("open notes")
    release = threading.Event()
    rig.tasks[0].hang = release

    rig.app.quit()
    release.set()

    assert rig.exits == [1]
    assert any("did not end within" in notice for notice in rig.panel.notices)


def test_quit_after_stop_waits_for_the_stopping_task_and_reports_it_stuck(rig, monkeypatch):
    monkeypatch.setattr(app_module, "SHUTDOWN_WAIT_S", 0.2)
    rig.app.submit("open notes")
    release = threading.Event()
    rig.tasks[0].hang = release
    rig.app.stop()

    rig.app.quit()
    release.set()

    assert rig.exits == [1]
    assert any("did not end within" in notice for notice in rig.panel.notices)


def test_a_task_that_ends_after_quit_leaves_the_panel_and_the_sessions_alone(
    rig, monkeypatch, qtbot
):
    monkeypatch.setattr(app_module, "SHUTDOWN_WAIT_S", 0.2)
    rig.app.submit("open notes")
    release = threading.Event()
    rig.tasks[0].hang = release
    rig.app.stop()
    rig.app.quit()
    works = list(rig.panel.works)
    sessions = sorted(rig.sessions.iterdir())

    with qtbot.waitSignal(rig.app.run_ended, timeout=5000):
        release.set()
    QCoreApplication.processEvents()

    assert rig.panel.works == works
    assert sorted(rig.sessions.iterdir()) == sessions
    events = (sessions[0] / "events.jsonl").read_text()
    assert '"kind": "task_end"' in events


def test_quit_exits_qt_even_when_stop_raises(rig, monkeypatch):
    monkeypatch.setattr(app_module, "SHUTDOWN_WAIT_S", 0.2)
    rig.app.submit("open notes")

    def broken_stop():
        raise RuntimeError("cannot stop")

    rig.tasks[0].stop = broken_stop

    with pytest.raises(RuntimeError, match="cannot stop"):
        rig.app.quit()

    assert rig.exits == [1]
    assert rig.mac.closed == 1


def test_a_microphone_error_raised_by_start_leaves_listening_off(rig):
    rig.microphone.start_error = "Microphone access is off."

    rig.app.toggle_listening()

    assert rig.panel.voices[-1] == VoiceState.OFF
    assert rig.panel.notices == ["Microphone access is off."]


@pytest.mark.parametrize("control", ["panel_button", "escape"])
def test_stop_turns_listening_off_until_the_user_turns_it_back_on(rig, qtbot, control):
    rig.app.start()
    rig.app.toggle_listening()
    rig.app.submit("open notes")

    if control == "panel_button":
        rig.panel.stop_requested.emit()
    else:
        rig.mac.stop()
    qtbot.waitUntil(lambda: rig.tasks[0].finished.is_set(), timeout=5000)

    assert (rig.microphone.stops, rig.microphone.starts) == (1, 1)
    assert rig.panel.voices[-1] == VoiceState.OFF


def test_stop_leaves_a_muted_microphone_alone(rig):
    rig.app.submit("open notes")

    rig.app.stop()

    assert (rig.microphone.stops, rig.microphone.starts) == (0, 0)


def test_speech_transcribed_after_stop_cannot_start_a_new_task(rig):
    rig.microphone.speech_started.emit(1)

    rig.app.stop()
    rig.microphone.finished.emit(1, b"pcm")
    rig.transcriber.updated.emit(heard("start something", final=True))

    assert len(rig.tasks) == 1
    assert rig.tasks[0].stopped.is_set()
    assert rig.tasks[0].sent == []
    assert rig.transcriber.discards == 1


def test_audio_of_an_utterance_from_before_stop_is_never_transcribed(rig):
    rig.app.submit("first task")
    rig.microphone.speech_started.emit(1)

    rig.app.stop()
    rig.microphone.snapshot.emit(1, b"old")
    rig.microphone.finished.emit(1, b"old")

    assert rig.transcriber.listened == []
    assert rig.transcriber.finishes == []
    assert rig.tasks[0].sent == [("first task", None)]


@pytest.mark.parametrize(
    "error", [InputMonitoringMissing("Input Monitoring is missing."), ValueError("bad shortcut")]
)
def test_a_startup_error_shows_in_the_panel_and_blocks_tasks(rig, error):
    rig.mac.start_error = error

    rig.app.start()
    rig.app.submit("open notes")

    assert rig.panel.notices == [str(error), str(error)]
    assert rig.tasks == []
    assert "show" in rig.panel.calls


def test_a_missing_permission_at_startup_shows_in_the_panel(rig):
    rig.mac.start_error = PermissionMissing([Permission.ACCESSIBILITY], "Turn it on.")

    rig.app.start()

    assert rig.panel.notices == ["Accessibility is missing. Turn it on."]


FAKES = Path(__file__).resolve().parents[1] / "dexter" / "tests" / "client"


@dataclass
class StubObservation:
    running: bool
    pending: tuple
    state: str
    jpeg: bytes = b"jpeg"
    active: str | None = None
    held: str | None = None
    results: tuple = ()
    refusals: tuple = ()
    confirming: object = None
    steps: tuple = ()
    pointer_problem: object = None
    pointer_ready: bool = False
    batch_size: int = 0

    @property
    def key(self):
        return f"{self.running}|{self.pending}|{self.results}|{self.jpeg!r}"


class StubDesktop:
    def batch_finished(self):
        return not self.running

    def __init__(self):
        self.calls = []
        self.running = False
        self.news = []
        self.lock = threading.Lock()
        self.closed = threading.Event()

    def open(self):
        self.calls.append("open")

    def observe(self, wait_s):
        deadline = time.monotonic() + wait_s
        while True:
            with self.lock:
                if self.news or time.monotonic() >= deadline:
                    news, self.news = self.news, []
                    break
            time.sleep(0.005)
        return StubObservation(
            self.running,
            ("b",) if self.running else (),
            f"running={self.running}",
            results=tuple(news),
        )

    def apply(self, reply, observation):
        with self.lock:
            self.calls.append(("apply", reply.kind))
            self.running = True
            self.news.append(f"{reply.kind} accepted")

    def submit_actions(self, actions, observation):
        with self.lock:
            self.calls.append(("apply", "submit"))
            self.running = True
            self.news.append("submit accepted")

    def append_actions(self, actions, observation):
        with self.lock:
            self.calls.append(("apply", "append"))

    def board(self):
        return ()

    def look(self, look, observation):
        pass

    def hold_for_question(self):
        self.calls.append("hold_for_question")

    def release_for_answer(self):
        self.calls.append("release_for_answer")

    def stop_batch(self):
        self.calls.append("stop_batch")
        self.running = False

    def close(self):
        self.calls.append("close")
        self.closed.set()


DELTA_CHARS = 16


def event_stream(content):
    pieces = [content[i : i + DELTA_CHARS] for i in range(0, len(content), DELTA_CHARS)]
    events = [
        {"type": "response.output_item.added", "item": {"type": "message"}},
        *[{"type": "response.output_text.delta", "delta": piece} for piece in pieces],
        {"type": "response.completed", "response": responses_payload(content)},
    ]
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def responses_payload(text):
    message = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    return {"status": "completed", "output": [message]}


class ScriptedEndpoint:
    def __init__(self, replies):
        self.replies = replies
        self.requests = []
        self.gates = {}
        self.cancelled = 0

    async def handle(self, request):
        body = json.loads(request.content)
        index = len(self.requests)
        self.requests.append(body)
        try:
            await self._until_reply(index)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        content = json.dumps(self.replies[index])
        return httpx.Response(200, text=event_stream(content))

    async def _until_reply(self, index):
        gate = self.gates.get(index)
        deadline = time.monotonic() + REPLY_WAIT_S
        while self._reply_blocked(index, gate):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no scripted reply {index}")
            await asyncio.sleep(0.02)

    def _reply_blocked(self, index, gate):
        waiting_for_reply = index >= len(self.replies)
        waiting_for_gate = gate is not None and not gate.is_set()
        return waiting_for_reply or waiting_for_gate

    def user_texts(self, index):
        texts = []
        for message in self.requests[index]["input"]:
            if message["role"] == "user":
                content = message["content"]
                texts.append(content if isinstance(content, str) else content[0]["text"])
        return texts


@dataclass
class Stack:
    app: App
    panel: Panel
    mac: FakeMac
    microphone: FakeMicrophone
    transcriber: FakeTranscriber
    endpoint: ScriptedEndpoint
    desktops: list
    caption: FakeCaption

    def notices(self):
        notices = self.panel.notices_window.property("notices")
        shown = [text for text, _, _ in self.caption.shown]
        if notices is None:
            return shown
        return list(notices if isinstance(notices, list) else notices.toVariant()) + shown

    def type_text(self, text):
        field = self.panel.input_window.findChild(QObject, "textField")
        QMetaObject.invokeMethod(self.panel.input_window, "beginTyping")
        field.setProperty("text", text)
        QMetaObject.invokeMethod(field, "accepted")

    def say(self, text, utterance_id=1):
        self.microphone.speech_started.emit(utterance_id)
        self.microphone.finished.emit(utterance_id, b"pcm")
        self.transcriber.updated.emit(heard(text, utterance_id, final=True))

    def press_stop(self):
        QMetaObject.invokeMethod(self.panel.input_window, "stopRequested")


@pytest.fixture
def build_stack(qtbot, monkeypatch, tmp_path):
    stacks = []
    exits = []
    monkeypatch.setattr(QCoreApplication, "exit", staticmethod(exits.append))

    def build(replies, make_desktop):
        settings = Settings(
            openai_base_url="http://model.test/v1",
            openai_api_key=SecretStr("sk-test"),
            openai_model="demo",
            openai_model_params={},
            dexter_server_url="ws://127.0.0.1:8765/ws",
            speech_model="mlx-community/parakeet-tdt-0.6b-v2",
            listen_shortcut="alt_r",
            snapshot_interval_ms=300,
            pause_snapshot_ms=90,
            end_pause_ms=700,
            observe_wait_ms=5,
            sessions_dir=tmp_path / "sessions",
            session_idle_s=SESSION_IDLE_S,
        )
        endpoint = ScriptedEndpoint(replies)
        desktops = []

        def make_task(record):
            desktop = make_desktop()
            desktops.append(desktop)
            model = Model(settings, record, transport=httpx.MockTransport(endpoint.handle))
            return Task(
                desktop,
                model,
                app.conversation,
                settings.timings,
                record,
                max_calls=settings.max_model_calls,
                lookahead_steps=settings.lookahead_steps,
                pointer_notices=app.pointer_notices,
                restore_focus=app.restore_focus_from_task,
            )

        panel = Panel()
        panel.show()
        mac = FakeMac(FakePanel())
        microphone = FakeMicrophone()
        transcriber = FakeTranscriber()
        caption = FakeCaption()
        app = App(
            settings,
            panel,
            mac,
            microphone,
            transcriber,
            make_task,
            caption,
            FakeTray(),
            QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat),
            lambda: Conversation(load_prompt(), reply_schema()),
            Sequences(settings.sessions_dir, settings.session_idle_s, settings.summary),
            lambda: None,
        )
        stacks.append(
            Stack(
                app,
                panel,
                mac,
                microphone,
                transcriber,
                endpoint,
                desktops,
                caption,
            )
        )
        return stacks[-1]

    yield build
    for stack in stacks:
        stack.app.quit()
        QCoreApplication.processEvents()
        stack.panel.close()


SUBMIT_DRAFT = {
    "kind": "submit",
    "plan": [{"id": "goal", "item": "Write draft", "instruction_ids": ["1"], "done": False}],
    "actions": [
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "pointer",
            "instruction": "Click the title field",
        },
        {"id": "b", "plan_item_id": "goal", "tool": "type", "text": "Draft"},
    ],
}


def test_a_typed_task_runs_on_the_real_agent_and_shows_the_models_say(build_stack, qtbot):
    stack = build_stack([SUBMIT_DRAFT, {"kind": "say", "text": "Typing the draft."}], StubDesktop)

    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: "Typing the draft." in stack.notices(), timeout=10000)

    assert stack.desktops[0].calls[:2] == ["open", ("apply", "submit")]
    assert any("Write a heading" in text for text in stack.endpoint.user_texts(0))
    assert stack.panel.input_window.property("running")
    assert stack.mac.focus_restores == 1


def test_a_steer_spoken_during_a_pending_model_call_starts_before_its_reply(
    build_stack, qtbot, caplog
):
    gate = threading.Event()
    replies = [SUBMIT_DRAFT, {"kind": "continue"}, {"kind": "say", "text": "Now Agenda."}]
    stack = build_stack(replies, StubDesktop)
    stack.endpoint.gates[1] = gate
    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: len(stack.endpoint.requests) >= 2, timeout=10000)

    with caplog.at_level("INFO"):
        stack.say("Make the title Agenda")
        qtbot.waitUntil(lambda: "Now Agenda." in stack.notices(), timeout=10000)

    assert not gate.is_set()
    assert stack.endpoint.cancelled == 0
    assert "to the task (answer to None): Make the title Agenda" in caplog.text
    assert not any("Make the title Agenda" in text for text in stack.endpoint.user_texts(1))
    assert any("Make the title Agenda" in text for text in stack.endpoint.user_texts(2))
    assert "stop_batch" not in stack.desktops[0].calls


def test_a_spoken_answer_carries_the_question_id_of_the_open_question(build_stack, qtbot):
    replies = [
        {"kind": "ask", "text": "Which list style?", "choices": ["Bullets", "Numbers"]},
        {"kind": "say", "text": "Using bullets."},
    ]
    stack = build_stack(replies, StubDesktop)
    stack.type_text("Make a list")
    qtbot.waitUntil(
        lambda: stack.panel.input_window.property("questionText") == "Which list style?",
        timeout=10000,
    )

    stack.say("Bullets")
    qtbot.waitUntil(lambda: "Using bullets." in stack.notices(), timeout=10000)

    assert any("Bullets" in text for text in stack.endpoint.user_texts(1))
    assert not stack.panel.input_window.property("questionText")
    assert not any("does not match" in notice for notice in stack.notices())


def test_stop_during_a_pending_model_call_stops_the_batch_and_closes_the_desktop(
    build_stack, qtbot
):
    stack = build_stack([SUBMIT_DRAFT, {"kind": "say", "text": "never shown"}], StubDesktop)
    stack.endpoint.gates[1] = threading.Event()
    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: len(stack.endpoint.requests) >= 2, timeout=10000)

    stack.press_stop()
    qtbot.waitUntil(lambda: stack.desktops[0].closed.is_set(), timeout=10000)
    qtbot.waitUntil(lambda: "Stopped" in stack.notices(), timeout=10000)

    assert "stop_batch" in stack.desktops[0].calls
    assert not stack.panel.input_window.property("running")
    assert stack.endpoint.cancelled == 1
    assert "never shown" not in stack.notices()


FINISH = {"kind": "finish", "text": "All done.", "plan": [dict(SUBMIT_DRAFT["plan"][0], done=True)]}


def test_a_second_task_sends_the_first_tasks_messages_to_the_model(build_stack, qtbot):
    stack = build_stack([FINISH, {"kind": "say", "text": "Adding it."}], StubDesktop)
    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: "All done." in stack.notices(), timeout=10000)
    qtbot.waitUntil(lambda: not stack.panel.input_window.property("running"), timeout=10000)

    stack.type_text("Now add a title")
    qtbot.waitUntil(lambda: "Adding it." in stack.notices(), timeout=10000)

    second_request = "\n".join(stack.endpoint.user_texts(1))
    assert "Write a heading" in second_request
    assert "Now add a title" in second_request
    assert len(stack.desktops) == 2


def test_new_conversation_clears_the_history_for_the_next_task(build_stack, qtbot):
    stack = build_stack([FINISH, {"kind": "say", "text": "Adding it."}], StubDesktop)
    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: "All done." in stack.notices(), timeout=10000)
    qtbot.waitUntil(lambda: not stack.panel.input_window.property("running"), timeout=10000)

    stack.app.new_conversation()
    stack.type_text("Now add a title")
    qtbot.waitUntil(lambda: "Adding it." in stack.notices(), timeout=10000)

    second_request = "\n".join(stack.endpoint.user_texts(1))
    assert "Write a heading" not in second_request
    assert "Now add a title" in second_request


def load_dexter_fakes(monkeypatch):
    loaded = {}
    for name in ("fake_permissions_flow", "fake_desktop", "fake_adapter", "fake_thin"):
        qualified = f"tests.client.{name}"
        spec = importlib.util.spec_from_file_location(qualified, FAKES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, qualified, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return SimpleNamespace(**loaded)


@pytest.fixture
def dexter(monkeypatch, pointer_input):
    fakes = load_dexter_fakes(monkeypatch)
    adapter = fakes.fake_adapter.FakeAdapter()
    factory = fakes.fake_thin.FakeThinFactory(adapter.order)

    def configure(thin):
        thin.ready()
        pointer_input(thin)
        thin.ends_with = PointerHow.COMPLETE

    factory.configure = configure
    monkeypatch.setattr(session_module, "make_thin_session", factory)
    return SimpleNamespace(adapter=adapter, screen=adapter.fake_desktop)


def typed(dexter):
    return [event[1] for event in dexter.screen.events if event[0] == "type"]


def real_desktop(dexter):
    return lambda: Desktop(
        dexter.adapter,
        ServerAddress("ws://127.0.0.1:8765/ws", None),
        3.0,
        1.0,
        4,
        3,
        1.0,
        trace_dir=None,
    )


def test_a_typed_task_runs_a_batch_on_dexters_real_player(build_stack, dexter, qtbot):
    stack = build_stack([SUBMIT_DRAFT, {"kind": "say", "text": "Typed it."}], real_desktop(dexter))

    stack.type_text("Write a heading")
    qtbot.waitUntil(lambda: typed(dexter) == list("Draft"), timeout=15000)
    qtbot.waitUntil(lambda: "Typed it." in stack.notices(), timeout=15000)

    assert "release_all" not in dexter.adapter.order


def test_stop_during_a_drag_releases_all_input_and_never_types_the_queued_text(
    build_stack, dexter, qtbot
):
    dexter.screen.drag_step_s = 0.05
    drag_then_type = {
        "kind": "submit",
        "plan": [{"id": "goal", "item": "Write draft", "instruction_ids": ["1"], "done": False}],
        "actions": [
            {
                "id": "a",
                "plan_item_id": "goal",
                "tool": "drag",
                "x": 0,
                "y": 0,
                "to_x": 900,
                "to_y": 700,
            },
            {"id": "b", "plan_item_id": "goal", "tool": "type", "text": "Draft"},
        ],
    }
    stack = build_stack([drag_then_type], real_desktop(dexter))
    stack.type_text("Move the file")
    assert dexter.screen.drag_started.wait(15)

    stack.press_stop()
    qtbot.waitUntil(lambda: "release_all" in dexter.adapter.order, timeout=15000)

    assert dexter.screen.held_buttons == []
    assert dexter.screen.held_keys == []
    assert typed(dexter) == []
    qtbot.waitUntil(lambda: "Stopped" in stack.notices(), timeout=15000)


def test_typing_holds_the_keyboard_and_closing_the_field_restores_focus_then_releases(rig):
    rig.app.submit("open the notes")
    task = rig.tasks[-1]
    restores = []
    rig.mac.restore_focus = lambda: restores.append(list(task.keyboard))

    rig.panel.typing_changed.emit(True)
    assert task.keyboard == ["hold"]
    assert restores == []

    rig.panel.typing_changed.emit(False)
    assert restores == [["hold"]]
    assert task.keyboard == ["hold", "release"]


def test_a_failed_focus_restore_keeps_the_keyboard_held_and_tells_the_user(rig):
    rig.app.submit("open the notes")
    task = rig.tasks[-1]
    rig.mac.focus_error = RuntimeError("no focus")

    rig.panel.typing_changed.emit(True)
    rig.panel.typing_changed.emit(False)

    assert task.keyboard == ["hold"]
    assert any("no focus" in notice for notice in rig.panel.notices)


def test_typing_with_no_task_running_holds_nothing(rig):
    rig.panel.typing_changed.emit(True)
    rig.panel.typing_changed.emit(False)

    assert rig.tasks == []
    assert rig.mac.focus_restores == 0


def test_an_instruction_the_finishing_task_refuses_goes_to_a_new_task(rig):
    rig.app.submit("draw a box")
    rig.tasks[0].refuses = True

    speak(rig, "make it blue")

    assert rig.tasks[0].sent == [("draw a box", None)]
    assert rig.tasks[1].sent == [("make it blue", None)]
    assert rig.panel.running


def test_a_new_task_starts_only_after_the_finishing_task_ends(rig, qtbot):
    rig.app.submit("draw a box")
    first = rig.tasks[0]
    first.hang = threading.Event()
    first.refuses = True
    first.stop()
    speak(rig, "make it blue")

    assert not rig.tasks[1].started.wait(0.3)
    first.hang.set()
    qtbot.waitUntil(rig.tasks[1].started.is_set, timeout=5000)
    assert first.finished.is_set()


def test_dexter_starts_the_first_instruction_while_speech_goes_on(build_stack, qtbot):
    stack = build_stack([SUBMIT_DRAFT, {"kind": "continue"}, {"kind": "continue"}], StubDesktop)
    stack.microphone.speech_started.emit(1)

    stack.transcriber.updated.emit(heard("Draw three rectangles. Make them"))
    qtbot.waitUntil(lambda: ("apply", "submit") in stack.desktops[0].calls, timeout=10000)

    assert any("Draw three rectangles." in text for text in stack.endpoint.user_texts(0))
    assert not any("Make them" in text for text in stack.endpoint.user_texts(0))


def test_a_spoken_correction_keeps_the_request_in_flight_and_keeps_the_order(build_stack, qtbot):
    replies = [{"kind": "continue"}, {"kind": "say", "text": "Green it is."}]
    stack = build_stack(replies, StubDesktop)
    stack.endpoint.gates[0] = threading.Event()
    stack.microphone.speech_started.emit(1)
    stack.transcriber.updated.emit(heard("Make them blue. Now"))
    qtbot.waitUntil(lambda: len(stack.endpoint.requests) == 1, timeout=10000)

    stack.microphone.finished.emit(1, b"pcm")
    stack.transcriber.updated.emit(
        heard("Make them blue. Actually, green.", revision=2, final=True)
    )
    qtbot.waitUntil(lambda: "Green it is." in stack.notices(), timeout=10000)

    assert stack.endpoint.cancelled == 0
    second = "\n".join(stack.endpoint.user_texts(1))
    assert second.index("Make them blue.") < second.index("Actually, green.")


def test_startup_asks_for_every_permission_and_names_all_missing_ones(rig):
    rig.mac.missing = ["Screen Recording", "Accessibility", "Input Monitoring"]
    rig.microphone.missing = ["Microphone"]

    rig.app.start()
    rig.app.submit("open notes")

    assert rig.mac.permission_requests == 1
    assert rig.microphone.permission_requests == 1
    assert rig.panel.notices[0] == (
        "OpenSkydive needs Screen Recording, Accessibility, Input Monitoring and Microphone. "
        "Allow them in System Settings, Privacy and Security, then start OpenSkydive again."
    )
    assert "mac.start" not in rig.panel.calls
    assert rig.tasks == []


def test_startup_with_every_permission_asks_once_and_starts(rig):
    rig.app.start()

    assert rig.mac.permission_requests == 1
    assert rig.microphone.permission_requests == 1
    assert "mac.start" in rig.panel.calls
    assert rig.panel.notices == []


def test_speech_and_typing_are_recorded_in_one_folder_until_the_idle_time(rig):
    rig.microphone.speech_started.emit(1)
    rig.microphone.finished.emit(1, b"\x00\x00" * 8)
    rig.transcriber.updated.emit(heard("open notes", final=True))
    rig.app.submit("use the blue one")
    rig.app.stop()
    rig.clock.now += SESSION_IDLE_S + 1
    rig.app.submit("later")

    first, second = sorted(
        rig.sessions.iterdir(),
        key=lambda folder: json.loads((folder / "session.json").read_text())["started_at"],
    )
    events = [json.loads(line) for line in (first / "events.jsonl").read_text().splitlines()]
    utterance = next(e for e in events if e["kind"] == "utterance")
    assert utterance["transcript"] == "open notes"
    assert (first / utterance["audio"]).exists()
    messages = [e["instruction"]["text"] for e in events if e["kind"] == "user_message"]
    assert messages == ["open notes", "use the blue one"]
    later = (second / "events.jsonl").read_text()
    assert '"later"' in later


def test_typed_clarification_completes_the_unfinished_speech(rig):
    speak(rig, "Open the")
    assert rig.tasks[0].stopped.is_set()
    assert "Open the" in rig.panel.question[0]
    rig.app.submit("browser")
    assert rig.tasks[1].sent == [("Open the browser", None)]
    assert not rig.panel.question[0]


@pytest.mark.parametrize(
    "error",
    [
        BackendUnavailable("The gigaam speech backend needs gigaam. Run: uv sync --extra gigaam"),
        TranscriptionError("The GigaAM model v4_ctc has no e2e head with punctuation"),
    ],
)
def test_a_speech_backend_that_cannot_load_stops_startup_with_its_message(monkeypatch, error):
    def fail(name, model):
        raise error

    monkeypatch.setattr(app_module, "load_backend", fail)
    settings = SimpleNamespace(speech_backend="gigaam", speech_model="v4_rnnt")

    with pytest.raises(click.ClickException, match=str(error)):
        app_module.open_transcriber(settings)

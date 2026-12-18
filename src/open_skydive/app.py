import asyncio
import logging
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import click
from dexter_client import PermissionMissing
from PySide6.QtCore import Property, QCoreApplication, QObject, QSettings, Signal, Slot
from PySide6.QtWidgets import QApplication

from open_skydive.adapters.mac import (
    FocusError,
    InputMonitoringMissing,
    Mac,
    name_process,
)
from open_skydive.agent.conversation import Conversation, Instruction
from open_skydive.agent.event import PointerNotices, TaskEvent
from open_skydive.agent.model import Model
from open_skydive.agent.reply import load_prompt, reply_schema
from open_skydive.agent.task import CONFIRM_VERDICTS, Task
from open_skydive.desktop import Desktop
from open_skydive.dexter_status import check_dexter
from open_skydive.panel.caption import Caption
from open_skydive.panel.panel import Panel, VoiceState, WorkState
from open_skydive.panel.tray import Tray
from open_skydive.session_record import (
    EventKind,
    Sequences,
    SessionRecord,
    SoundFormat,
    TaskRecord,
)
from open_skydive.settings import Settings, SettingsError
from open_skydive.single_instance import AlreadyRunning, default_lock_path, hold_single_instance
from open_skydive.voice.backends import BackendUnavailable, load_backend
from open_skydive.voice.endpoint import Endpoint, new_instruction_id
from open_skydive.voice.microphone import SAMPLE_BYTES, SAMPLE_RATE, Microphone
from open_skydive.voice.transcription import (
    SpeechUpdate,
    Transcriber,
    TranscriptionError,
    TranscriptionFailure,
)

logger = logging.getLogger(__name__)

APP_NAME = "OpenSkydive"
ORGANIZATION = "Steelman"
SHOW_BATCH_STEPS_KEY = "show_batch_steps"
SHOW_SPEECH_KEY = "show_speech"
STOP_NOTE = (
    "The user stopped the previous task. Its batch was ended, so earlier work may be half done. "
    "Check the screen before you assume anything about it."
)
SHUTDOWN_WAIT_S = 10.0
FOCUS_CALL_WAIT_S = 5.0
MICROPHONE_SOUND = SoundFormat(SAMPLE_RATE, SAMPLE_BYTES)


class PermissionsNeeded(Exception):
    def __init__(self, names: list[str]) -> None:
        listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        super().__init__(
            f"OpenSkydive needs {listed}. Allow them in System Settings, Privacy and Security, "
            "then start OpenSkydive again."
        )


STARTUP_ERRORS = (PermissionMissing, PermissionsNeeded, InputMonitoringMissing, ValueError)


@dataclass(eq=False)
class Run:
    task: Task
    record: TaskRecord
    future: Future | None = None
    question_id: str | None = None
    state: WorkState = WorkState.THINKING
    told: list[str] = field(default_factory=list)
    confirming: bool = False
    choices: tuple[str, ...] = ()
    instructed: bool = False
    released: bool = False


@dataclass(frozen=True)
class Heard:
    utterance_id: int
    run: Run | None
    question_id: str | None
    permission_open: bool


def dexter_line(url: str | None) -> str:
    if url is None:
        return "Dexter is off, so the agent clicks by pixel."
    return f"Dexter gets screen images and pointer instructions from {url}."


class App(QObject):
    event_arrived = Signal(object, object)
    run_ended = Signal(object, object)
    focus_requested = Signal(object)
    show_batch_steps_changed = Signal(bool)
    show_speech_changed = Signal(bool)
    dexter_checked = Signal(object)

    def __init__(
        self,
        settings: Settings,
        panel: Panel,
        mac: Mac,
        microphone: Microphone,
        transcriber: Transcriber,
        make_task: Callable[[TaskRecord], Task],
        caption: Caption,
        tray: Tray,
        preferences: QSettings,
        make_conversation: Callable[[], Conversation],
        sequences: Sequences,
        check_dexter: Callable[[], str | None],
    ) -> None:
        super().__init__()
        self._settings = settings
        self._panel = panel
        self._mac = mac
        self._microphone = microphone
        self._transcriber = transcriber
        self._make_task = make_task
        self._caption = caption
        self._endpoint = Endpoint()
        self._tray = tray
        self._preferences = preferences
        self._make_conversation = make_conversation
        self._sequences = sequences
        self._check_dexter = check_dexter
        self.pointer_notices = PointerNotices()
        self._utterance_pcm: dict[int, bytes] = {}
        self._conversation = make_conversation()
        self._run: Run | None = None
        self._last_pump: Future | None = None
        self._stopping: set[Run] = set()
        self._heard: dict[int, Heard] = {}
        self._listening = False
        self._closed = False
        self._startup_error: str | None = None
        self.event_arrived.connect(self._show_event)
        self.run_ended.connect(self._finish_run)
        self.focus_requested.connect(self._restore_focus_now)
        self.dexter_checked.connect(self._show_dexter_check)
        panel.submitted.connect(self._submit_from_panel)
        panel.choice_picked.connect(self._pick_choice)
        panel.toggle_requested.connect(self.toggle_listening)
        panel.stop_requested.connect(self.stop)
        panel.quit_requested.connect(self.quit)
        panel.typing_changed.connect(self._change_typing)
        tray.toggle_requested.connect(self.toggle_listening)
        tray.show_batch_steps_requested.connect(self._set_show_batch_steps)
        tray.settings_requested.connect(self._open_settings_file)
        tray.quit_requested.connect(self.quit)
        tray.new_conversation_requested.connect(self._new_conversation_from_tray)
        self.show_batch_steps_changed.connect(tray.set_show_batch_steps)
        tray.set_show_batch_steps(self._read_show_batch_steps())
        self.show_batch_steps_changed.connect(panel.set_show_steps)
        panel.set_show_steps(self._read_show_batch_steps())
        tray.show_speech_requested.connect(self._set_show_speech)
        self.show_speech_changed.connect(tray.set_show_speech)
        tray.set_show_speech(self._read_show_speech())
        self.show_speech_changed.connect(panel.set_show_speech)
        panel.set_show_speech(self._read_show_speech())
        microphone.speech_started.connect(self._begin_utterance)
        microphone.snapshot.connect(self._listen)
        microphone.finished.connect(self._finish_utterance)
        microphone.error.connect(self._show_microphone_error)
        transcriber.updated.connect(self._take_update)
        transcriber.failed.connect(self._show_transcription_failure)

    def _run_dexter_check(self) -> None:
        try:
            text = self._check_dexter()
        except Exception as error:
            logger.exception("the Dexter check failed")
            text = (
                f"The Dexter check failed: {error}. The agent clicks by pixel until Dexter works."
            )
        self.dexter_checked.emit(text)

    @Slot(object)
    def _show_dexter_check(self, text: str | None) -> None:
        if text is not None and not self._closed and self.pointer_notices.claim():
            self._panel.notify(text)

    def start(self) -> None:
        self._panel.set_model(
            f"Model {self._settings.openai_model} at {self._settings.openai_base_url}. "
            "Instructions and screenshots go to that endpoint. "
            "Early planning while you speak adds requests to it. "
            "Audio stays on this Mac. " + dexter_line(self._settings.dexter_server_url)
        )
        self._mac.place(self._panel.input_window, self._panel.notices_window)
        self._panel.show()
        self._tray.show()
        threading.Thread(target=self._run_dexter_check, name="dexter-check", daemon=True).start()
        try:
            missing = self._mac.request_permissions() + self._microphone.request_permission()
            if missing:
                raise PermissionsNeeded(missing)
            self._mac.start(
                self._settings.listen_shortcut,
                self.toggle_listening,
                self.stop,
                self._panel.input_window,
                self._panel.notify,
            )
        except STARTUP_ERRORS as error:
            self._startup_error = str(error)
            logger.error("startup stopped: %s", self._startup_error)
            self._panel.notify(self._startup_error)

    def _read_show_batch_steps(self) -> bool:
        return bool(self._preferences.value(SHOW_BATCH_STEPS_KEY, False, type=bool))

    def _write_show_batch_steps(self, value: bool) -> None:  # noqa: FBT001
        if value == self._read_show_batch_steps():
            return
        self._preferences.setValue(SHOW_BATCH_STEPS_KEY, value)
        self._preferences.sync()
        self.show_batch_steps_changed.emit(value)

    show_batch_steps = Property(
        bool, _read_show_batch_steps, _write_show_batch_steps, notify=show_batch_steps_changed
    )

    @Slot(bool)
    def _set_show_batch_steps(self, value: bool) -> None:  # noqa: FBT001
        self._write_show_batch_steps(value)

    def _read_show_speech(self) -> bool:
        return bool(self._preferences.value(SHOW_SPEECH_KEY, True, type=bool))

    def _write_show_speech(self, value: bool) -> None:  # noqa: FBT001
        if value == self._read_show_speech():
            return
        self._preferences.setValue(SHOW_SPEECH_KEY, value)
        self._preferences.sync()
        self.show_speech_changed.emit(value)

    show_speech = Property(bool, _read_show_speech, _write_show_speech, notify=show_speech_changed)

    @Slot(bool)
    def _set_show_speech(self, value: bool) -> None:  # noqa: FBT001
        self._write_show_speech(value)

    @Slot()
    def _open_settings_file(self) -> None:
        path = Path(str(Settings.model_config["env_file"])).resolve()
        try:
            subprocess.run(["open", "-t", str(path)], check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            self._panel.notify(f"The settings file did not open: {error.stderr.strip()}")

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    def new_conversation(self) -> None:
        self._require_open()
        if self._run is not None:
            raise RuntimeError("A task is running. Stop it before you start a new conversation.")
        self._conversation = self._make_conversation()

    @Slot()
    def _new_conversation_from_tray(self) -> None:
        try:
            self.new_conversation()
        except RuntimeError as error:
            self._panel.notify(str(error))

    def idle(self) -> bool:
        return self._run is None

    def restore_focus_from_task(self) -> None:
        future: Future[None] = Future()
        self.focus_requested.emit(future)
        future.result(timeout=FOCUS_CALL_WAIT_S)

    def submit(self, text: str) -> None:
        self._require_open()
        if not text.strip():
            raise ValueError("The message is blank.")
        self._touch_session()
        run = self._run
        if self._endpoint.fragment and (run is None or run.question_id is None):
            text = self._endpoint.complete_fragment(text)
            self._panel.set_question("", [])
            self._show_work()
        instruction = Instruction(new_instruction_id(), text, None)
        self._send_instruction(instruction, None if run is None else run.question_id)

    @Slot()
    def toggle_listening(self) -> None:
        self._require_open()
        logger.info("listening toggle requested, now %s", self._listening)
        if self._listening:
            self._mute()
            self._drop_unfinished_speech()
            self._show_voice()
        else:
            self._listening = True
            self._show_listening()
            self._microphone.start()
        logger.info("listening is now %s", self._listening)

    @Slot()
    def stop(self) -> None:
        run, self._run = self._run, None
        self._panel.set_question("", [])
        self._show_running(False)
        self._panel.set_task("")
        self._caption.clear()
        self._forget_speech()
        if self._listening and not self._closed:
            self._mute()
        if run is not None and run.instructed:
            self._stopping.add(run)
        self._show_voice()
        self._show_work()
        if run is None:
            return
        if not run.instructed:
            self._release(run)
            return
        try:
            run.task.stop()
        except Exception as error:
            self._panel.notify(f"Stop failed: {error}")
            raise
        finally:
            self._conversation.add_user(STOP_NOTE, None)

    @Slot()
    def quit(self) -> None:
        if self._closed:
            return
        self._closed = True
        exit_code = 1
        try:
            exit_code = self._shut_down(self._run)
        finally:
            self._sequences.close()
            QCoreApplication.exit(exit_code)

    def _shut_down(self, run: Run | None) -> int:
        unfinished = False
        try:
            self.stop()
        finally:
            self._close_side_inputs()
            unfinished = self._runs_unfinished(run)
        if unfinished:
            self._notify_stuck_task()
            return 1
        return 0

    def _close_side_inputs(self) -> None:
        if self._listening:
            self._listening = False
            self._microphone.stop()
        self._mac.close()
        self._transcriber.close()
        self._caption.close()
        self._tray.close()

    def _runs_unfinished(self, run: Run | None) -> bool:
        ending = {run, *self._stopping} - {None}
        pending = [ended.future for ended in ending if ended.future is not None]
        _, not_done = wait(pending, timeout=SHUTDOWN_WAIT_S)
        return bool(not_done)

    def _notify_stuck_task(self) -> None:
        self._panel.notify(
            f"The task did not end within {SHUTDOWN_WAIT_S} seconds after Stop. "
            "Input may still be held."
        )

    def _show_running(self, active: bool) -> None:  # noqa: FBT001
        self._panel.set_running(active)
        self._tray.set_task_running(active)

    def _show_listening(self) -> None:
        self._tray.set_listening(self._listening)
        self._show_voice()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("The app has quit.")

    def _touch_session(self) -> SessionRecord:
        return self._sequences.touch(busy=self._run is not None)

    def _open_run(self) -> Run:
        logger.info("task start")
        record = TaskRecord(self._touch_session(), uuid.uuid4().hex[:8])
        record.event(EventKind.TASK_OPEN)
        run = Run(task=self._make_task(record), record=record)
        self._run = run
        self._start_pump(run)
        return run

    def _release(self, run: Run) -> None:
        logger.info("released a task that got no instruction")
        run.record.event(EventKind.TASK_RELEASED)
        run.released = True
        if run is self._run:
            self._run = None
        run.task.stop()

    def _send_instruction(self, instruction: Instruction, question_id: str | None) -> None:
        if self._startup_error is not None:
            self._panel.notify(self._startup_error)
            return
        run = self._run if self._run is not None else self._open_run()
        if not self._send_to_task(run, instruction, question_id):
            logger.info(
                "the finishing task refused %s, a new task takes it", instruction.instruction_id
            )
            run.released = True
            self._run = None
            run = self._open_run()
            if not self._send_to_task(run, instruction, None):
                raise RuntimeError(f"a new task refused instruction {instruction.instruction_id}")
        if not run.instructed:
            run.instructed = True
            self._show_running(True)
            self._set_run_state(run, WorkState.THINKING)

    def _start_pump(self, run: Run) -> None:
        future: Future = Future()
        previous = self._last_pump
        self._last_pump = future

        def run_pump() -> None:
            if previous is not None:
                wait([previous], timeout=SHUTDOWN_WAIT_S)
            try:
                future.set_result(asyncio.run(self._pump(run)))
            except Exception as error:  # noqa: BLE001
                future.set_exception(error)

        run.future = future
        future.add_done_callback(partial(self.run_ended.emit, run))
        threading.Thread(target=run_pump, name="task-loop", daemon=True).start()

    def _send_to_task(self, run: Run, instruction: Instruction, question_id: str | None) -> bool:
        logger.info(
            "message %s to the task (answer to %s): %s",
            instruction.instruction_id,
            question_id,
            instruction.text,
        )
        run.record.event(
            EventKind.USER_MESSAGE,
            instruction=instruction,
            question_id=question_id,
        )
        if not run.task.send(instruction, question_id):
            run.record.event(
                EventKind.USER_MESSAGE_REFUSED, instruction_id=instruction.instruction_id
            )
            return False
        run.told.append(instruction.text)
        self._panel.set_task(" ".join(run.told))
        return True

    async def _pump(self, run: Run) -> None:
        async for event in run.task.run():
            logger.info("task event %s: %s", event.kind, event.text)
            self.event_arrived.emit(run, event)

    @Slot(str)
    def _submit_from_panel(self, text: str) -> None:
        if not text.strip():
            return
        logger.info("typed submit of %d characters", len(text))
        try:
            self._mac.restore_focus()
            self.submit(text)
        except Exception as error:
            logger.exception("typed submit failed")
            self._panel.notify(f"The message was not sent: {error}")

    @Slot(int)
    def _pick_choice(self, index: int) -> None:
        run = self._run
        if run is None or run.question_id is None:
            raise RuntimeError("a choice was picked with no open question")
        if not run.confirming:
            self._submit_from_panel(run.choices[index])
            return
        logger.info("approval choice %d for %s", index, run.question_id)
        self._mac.restore_focus()
        if not run.task.decide_confirm(run.question_id, CONFIRM_VERDICTS[index]):
            self._panel.notify("The answer was not sent: the task no longer takes input.")

    @Slot(object, object)
    def _show_event(self, run: Run, event: TaskEvent) -> None:
        if self._closed:
            return
        self._touch_session()
        if run.released:
            return
        if run is not self._run:
            if event.kind in ("stop", "error"):
                self._panel.notify(event.text)
            return
        handlers = {
            "question": self._show_question,
            "answer_accepted": self._show_answer_accepted,
            "thinking": partial(self._show_run_state, WorkState.THINKING),
            "acting": partial(self._show_run_state, WorkState.ACTING),
            "waiting": partial(self._show_run_state, WorkState.NONE),
            "say": self._show_say,
            "notice": self._show_notice,
            "stop": self._show_notice,
            "finish": partial(self._show_notice_and_state, WorkState.DONE),
            "error": partial(self._show_notice_and_state, WorkState.ERROR),
            "steps": self._show_steps,
        }
        if event.kind not in handlers:
            raise ValueError(f"Unknown task event kind {event.kind!r}.")
        handlers[event.kind](run, event)

    def _show_question(self, run: Run, event: TaskEvent) -> None:
        run.question_id = event.question_id
        run.confirming = event.confirm
        run.choices = event.choices
        self._panel.set_question(event.text, list(event.choices))
        self._set_run_state(run, WorkState.ASKING)

    def _show_answer_accepted(self, run: Run, event: TaskEvent) -> None:
        run.question_id = None
        run.confirming = False
        run.choices = ()
        self._panel.set_question("", [])
        self._set_run_state(run, WorkState.THINKING)

    def _show_run_state(self, state: WorkState, run: Run, event: TaskEvent) -> None:
        self._set_run_state(run, state)

    def _show_say(self, run: Run, event: TaskEvent) -> None:
        x, y = self._mac.cursor()
        self._caption.show(event.text, x, y)

    def _show_steps(self, run: Run, event: TaskEvent) -> None:
        self._panel.set_steps(event.steps)

    def _show_notice(self, run: Run, event: TaskEvent) -> None:
        self._panel.notify(event.text)

    def _show_notice_and_state(self, state: WorkState, run: Run, event: TaskEvent) -> None:
        self._panel.notify(event.text)
        self._set_run_state(run, state)

    @Slot(object, object)
    def _finish_run(self, run: Run, future: Future) -> None:
        error = future.exception()
        run.record.event(EventKind.TASK_END, error=None if error is None else repr(error))
        if error is not None:
            logger.error("task ended with an exception", exc_info=error)
        else:
            logger.info("task ended")
        if self._closed:
            return
        self._touch_session()
        if error is not None:
            self._panel.notify(f"The task failed: {error}")
            run.state = WorkState.ERROR
        if run in self._stopping:
            self._stopping.discard(run)
            self._show_work()
            return
        if run.released:
            return
        if run is self._run:
            self._run = None
            self._panel.set_question("", [])
            self._show_running(False)
            self._panel.set_task("")
            self._caption.clear()
            if run.state in (WorkState.DONE, WorkState.ERROR) and not self._stopping:
                self._panel.set_work(run.state)
            else:
                self._show_work()

    def _set_run_state(self, run: Run, state: WorkState) -> None:
        run.state = state
        self._show_work()

    def _show_work(self) -> None:
        run = self._run
        if self._endpoint.fragment and not self._heard:
            self._panel.set_work(WorkState.ASKING)
        elif run is not None and run.instructed:
            self._panel.set_work(run.state)
        elif self._stopping:
            self._panel.set_work(WorkState.STOPPING)
        else:
            self._panel.set_work(WorkState.NONE)

    def _show_voice(self) -> None:
        if any(utterance_id not in self._utterance_pcm for utterance_id in self._heard):
            self._panel.set_voice(VoiceState.HEARING)
        elif self._utterance_pcm:
            self._panel.set_voice(VoiceState.TRANSCRIBING)
        elif self._listening:
            self._panel.set_voice(VoiceState.LISTENING)
        else:
            self._panel.set_voice(VoiceState.OFF)

    @Slot(bool)
    def _change_typing(self, typing: bool) -> None:  # noqa: FBT001
        run = self._run
        if run is None:
            return
        if typing:
            run.task.hold_keyboard()
            return
        try:
            self._mac.restore_focus()
        except (FocusError, RuntimeError) as error:
            logger.exception("focus was not restored after typing")
            self._panel.notify(
                f"Dexter keyboard steps stay held because focus was not restored: {error}. "
                "Press Stop to end the task."
            )
            return
        run.task.release_keyboard()

    @Slot(object)
    def _restore_focus_now(self, future: Future) -> None:
        try:
            self._mac.restore_focus()
        except (FocusError, RuntimeError) as error:
            future.set_exception(error)
        else:
            future.set_result(None)

    @Slot(int)
    def _begin_utterance(self, utterance_id: int) -> None:
        run = self._run
        if run is None and self._startup_error is None:
            run = self._open_run()
        heard = Heard(
            utterance_id=utterance_id,
            run=run,
            question_id=None if run is None else run.question_id,
            permission_open=run is not None and run.confirming,
        )
        self._heard[utterance_id] = heard
        self._touch_session()
        self._endpoint.begin(
            utterance_id,
            permission_open=heard.permission_open or heard.question_id is not None,
        )
        self._show_voice()
        self._show_work()

    @Slot(int, bytes)
    def _listen(self, utterance_id: int, pcm: bytes) -> None:
        if utterance_id in self._heard:
            self._transcriber.listen(utterance_id, pcm)

    @Slot(int, bytes)
    def _finish_utterance(self, utterance_id: int, pcm: bytes) -> None:
        if utterance_id in self._heard:
            self._utterance_pcm[utterance_id] = pcm
            self._show_voice()
            self._transcriber.finish(utterance_id, pcm)

    @Slot(object)
    def _take_update(self, update: SpeechUpdate) -> None:
        heard = self._heard.get(update.utterance_id)
        if heard is None or self._closed:
            logger.info("dropped an update of discarded utterance %d", update.utterance_id)
            return
        fragment = self._endpoint.fragment
        self._deliver(heard, self._endpoint.update(update))
        if fragment and not self._endpoint.fragment:
            self._panel.set_question("", [])
        if update.final:
            self._record_utterance(update)
            del self._heard[update.utterance_id]
            self._release_unused_run()
            self._show_speech_end()
        else:
            self._show_work()

    def _show_speech_end(self) -> None:
        if self._endpoint.fragment and not self._heard:
            self._panel.set_question(f"How should I complete ‘{self._endpoint.fragment}’?", [])
        self._show_voice()
        self._show_work()

    def _record_utterance(self, update: SpeechUpdate) -> None:
        record = self._touch_session()
        pcm = self._utterance_pcm.pop(update.utterance_id)
        record.event(
            EventKind.UTTERANCE,
            utterance_id=update.utterance_id,
            audio=record.audio(update.utterance_id, pcm, MICROPHONE_SOUND),
            transcript=update.text,
            words=(*update.stable, *update.uncertain),
        )

    def _deliver(self, heard: Heard, instructions: list[Instruction]) -> None:
        for instruction in instructions:
            question_id = heard.question_id if heard.run is self._run else None
            self._send_instruction(instruction, question_id)

    def _release_unused_run(self) -> None:
        run = self._run
        if run is not None and not run.instructed and not self._heard:
            self._release(run)

    def _mute(self) -> None:
        self._listening = False
        self._show_listening()
        self._microphone.stop()
        logger.info("listening is now False")

    def _drop_unfinished_speech(self) -> None:
        if self._endpoint.fragment:
            self._panel.set_question("", [])
        self._forget_speech()
        self._show_work()
        run = self._run
        if run is None:
            return
        if not run.instructed:
            self._release(run)

    def _forget_speech(self) -> None:
        self._heard.clear()
        self._utterance_pcm.clear()
        self._endpoint.discard()
        self._transcriber.discard()

    @Slot(object)
    def _show_transcription_failure(self, failure: TranscriptionFailure) -> None:
        logger.error("transcription of utterance %d failed: %s", failure.utterance_id, failure.text)
        self._panel.notify(f"Transcription failed: {failure.text}")
        if failure.final and failure.utterance_id in self._heard:
            self._drop_utterance(failure.utterance_id)

    def _drop_utterance(self, utterance_id: int) -> None:
        del self._heard[utterance_id]
        del self._utterance_pcm[utterance_id]
        self._endpoint.drop(utterance_id)
        self._release_unused_run()
        self._show_speech_end()

    @Slot(str)
    def _show_microphone_error(self, text: str) -> None:
        self._listening = False
        self._drop_unfinished_speech()
        self._show_listening()
        self._panel.notify(text)


def open_transcriber(settings: Settings) -> Transcriber:
    try:
        return Transcriber(lambda: load_backend(settings.speech_backend, settings.speech_model))
    except (BackendUnavailable, TranscriptionError) as error:
        raise click.ClickException(str(error)) from error


@click.command()
def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        instance = hold_single_instance(default_lock_path())
    except AlreadyRunning as error:
        raise click.ClickException(str(error)) from error
    try:
        settings = Settings.load()
    except SettingsError as error:
        raise click.ClickException(str(error)) from error

    name_process(APP_NAME)
    qt = QApplication(sys.argv)
    mac = Mac()
    address = settings.dexter_address
    prompt = load_prompt()
    schema = reply_schema()

    def make_task(record: TaskRecord) -> Task:
        model = Model(settings, record)
        return Task(
            Desktop(
                mac.adapter,
                address,
                settings.dexter_pointer_timeout_s,
                settings.dexter_idle_timeout_s,
                settings.dexter_pointer_retries,
                settings.dexter_idle_replays,
                settings.wait_still_s,
                trace_dir=record.pointer_dir,
            ),
            model,
            app.conversation,
            settings.timings,
            record,
            max_calls=settings.max_model_calls,
            lookahead_steps=settings.lookahead_steps,
            pointer_notices=app.pointer_notices,
            restore_focus=lambda: app.restore_focus_from_task(),
        )

    transcriber = open_transcriber(settings)
    panel = Panel()
    tray = Tray()
    app = App(
        settings,
        panel,
        mac,
        Microphone(settings.timings),
        transcriber,
        make_task,
        Caption(),
        tray,
        QSettings(ORGANIZATION, APP_NAME),
        lambda: Conversation(
            prompt, schema, compact_tokens=settings.compact_tokens, keep_turns=settings.keep_turns
        ),
        Sequences(settings.sessions_dir, settings.session_idle_s, settings.summary),
        partial(check_dexter, address),
    )
    app.start()
    qt.aboutToQuit.connect(app.quit)
    exit_code = qt.exec()
    panel.close()
    instance.close()
    sys.exit(exit_code)

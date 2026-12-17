from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from dexter_client import StaleFrame, UserTookControl

from open_skydive.agent import stream
from open_skydive.agent.calls import (
    SUPERSEDED_NOTE,
    Call,
    CallOutput,
    Confirm,
    Message,
    Route,
    check_to_supersede,
    ended_batch_checks,
    observation_fields,
    progress_checks,
)
from open_skydive.agent.compression import Compression
from open_skydive.agent.conversation import Instruction
from open_skydive.agent.event import PhaseFilter, PointerNotices, TaskEvent
from open_skydive.agent.model import ModelError, Purpose, Verdict
from open_skydive.agent.plan import Conflict, Plan, Resolution
from open_skydive.agent.reply import (
    Ask,
    Continue,
    Edit,
    Finish,
    Reply,
    ReplyError,
    Say,
    StopBatch,
    Submit,
    action_ids,
    parse_reply,
    proposed_actions,
    streamed_reply,
)
from open_skydive.desktop import ActionRefused, ApprovalStale, report_lines
from open_skydive.session_record import EventKind, call_fields

if TYPE_CHECKING:
    from open_skydive.agent.conversation import Conversation
    from open_skydive.agent.model import Model, ModelReply, VerdictReading
    from open_skydive.agent.reply import DesktopAction
    from open_skydive.desktop import BatchStep, ConfirmRequest, Desktop, Observation
    from open_skydive.session_record import TaskRecord
    from open_skydive.settings import Timings

logger = logging.getLogger(__name__)

QUESTION_PAUSE_NOTE = "The batch is paused until the user answers your question."
STALE_FRAME_NOTE = (
    "The display changed after you saw the frame. Nothing was sent. "
    "Look at the new frame and reply again."
)
CONFIRM_CHOICES = ("Yes", "No")
CONFIRM_VERDICTS = (Verdict.APPROVE, Verdict.REJECT)
REST_SUFFIX = "-rest"
NO_WAIT_S = 0.0
MS_PER_S = 1000


class _Stopped(Exception):
    pass


class Task:
    def __init__(
        self,
        desktop: Desktop,
        model: Model,
        conversation: Conversation,
        timings: Timings,
        record: TaskRecord,
        *,
        max_calls: int,
        lookahead_steps: int,
        pointer_notices: PointerNotices,
        restore_focus: Callable[[], None] | None = None,
    ) -> None:
        self._desktop = desktop
        self._record = record
        self._observed: dict | None = None
        self._restore_focus = restore_focus
        self._observe_wait_s = timings.observe_wait_ms / MS_PER_S
        self._max_calls = max_calls
        self._lookahead_steps = lookahead_steps
        self._looked_ahead: str | None = None
        self._unheard = False
        self._confirm: Confirm | None = None
        self._verdicts: list[tuple[Verdict, Confirm]] = []
        self._readings: dict[asyncio.Task[VerdictReading], tuple[Message, Confirm]] = {}
        self._picked: list[tuple[str, Verdict]] = []
        self._model = model
        self._conversation = conversation
        self._lock = threading.Lock()
        self._desktop_lock = threading.Lock()
        self._stopped = threading.Event()
        self._inbox: list[Message] = []
        self._counter = 0
        self._output: asyncio.Queue[CallOutput] = asyncio.Queue()
        self._calls: dict[int, Call] = {}
        self._accepted: list[Message] = []
        self._instructions: list[Instruction] = []
        self._plan = Plan()
        self._origins: dict[str, dict] = {}
        self._conflicts: list[Conflict] = []
        self._running = False
        self._pointer_notices = pointer_notices
        self._ended_batch = False
        self._refresh = False
        self._consumed = 0
        self._reported = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_signal = asyncio.Event()
        self._inbox_signal = asyncio.Event()
        self._events: asyncio.Queue[TaskEvent | None] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._release: Future[None] | None = None
        self._opened = False
        self._ready = False
        self._ended = False
        self._intake_closed = False
        self._owes_turn = False
        self._steps: tuple[BatchStep, ...] = ()
        self._phases = PhaseFilter()
        self._release_reported = False
        self._question: str | None = None
        self._carried: list[str] = []
        self._compression = Compression(
            conversation,
            model,
            self._lock,
            lambda: self._stopped.is_set() or self._intake_closed,
            lambda text: self._emit(TaskEvent("notice", text)),
        )

    def send(self, instruction: Instruction, question_id: str | None) -> bool:
        with self._lock:
            if self._stopped.is_set() or self._intake_closed:
                return False
            self._inbox.append(Message(instruction, question_id))
            self._wake(self._inbox_signal)
            return True

    def decide_confirm(self, question_id: str, verdict: Verdict) -> bool:
        with self._lock:
            if self._stopped.is_set() or self._intake_closed:
                return False
            self._picked.append((question_id, verdict))
            self._wake(self._inbox_signal)
            return True

    def stop(self) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            self._stopped.set()
            self._wake(self._stop_signal)
        self._request_release(stop_batch=True)

    def hold_keyboard(self) -> None:
        self._desktop.hold_keyboard()

    def release_keyboard(self) -> None:
        self._desktop.release_keyboard()

    async def run(self) -> AsyncIterator[TaskEvent]:
        with self._lock:
            self._loop = asyncio.get_running_loop()
            if self._stopped.is_set():
                self._stop_signal.set()
            if self._inbox:
                self._inbox_signal.set()
        driver = asyncio.create_task(self._drive())
        failure: Exception | None = None
        try:
            while (event := await self._events.get()) is not None:
                yield event
            await driver
        except Exception as exc:
            failure = exc
            raise
        finally:
            self._close_intake()
            driver.cancel()
            release = self._request_release(stop_batch=True)
            await self._compression.cancel()
            release_failure = await asyncio.to_thread(release.exception)
            if release_failure is not None and failure is not None and not self._release_reported:
                failure.add_note(
                    f"Could not release the desktop, input may still be held: {release_failure}"
                )
            await self._model.aclose()
            with self._lock:
                self._loop = None
            self._executor.shutdown(wait=False)

    def _wake(self, signal: asyncio.Event) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(signal.set)

    def _request_release(self, *, stop_batch: bool) -> Future[None]:
        with self._lock:
            if self._release is None:
                self._release = self._executor.submit(self._release_desktop, stop_batch=stop_batch)
            return self._release

    def _release_desktop(self, *, stop_batch: bool) -> None:
        with self._lock:
            opened = self._opened
        if not opened:
            return
        try:
            if stop_batch and self._ready:
                with self._desktop_lock:
                    self._desktop.stop_batch()
        finally:
            self._desktop.close()

    async def _drive(self) -> None:
        try:
            await self._converse()
        except _Stopped:
            await self._finish_stop()
        except UserTookControl as exc:
            await self._end(TaskEvent("error", str(exc)), stop_batch=False)
        except ModelError as exc:
            await self._end(TaskEvent("error", str(exc)), stop_batch=True)
        finally:
            self._events.put_nowait(None)

    async def _converse(self) -> None:
        await self._call(self._open_desktop)
        watcher = asyncio.create_task(self._watch_steps())
        try:
            await self._play()
        finally:
            watcher.cancel()
            futures: list[asyncio.Task] = [
                c.future for c in self._calls.values() if c.future is not None
            ]
            futures.extend(self._readings)
            for call in self._calls.values():
                self._record.event(
                    EventKind.PROPOSAL,
                    **call.fields,
                    decision="stopped" if self._stopped.is_set() else "closed",
                )
            for future in futures:
                future.cancel()
            await asyncio.gather(watcher, *futures, return_exceptions=True)

    async def _watch_steps(self) -> None:
        while True:
            steps = await asyncio.to_thread(self._desktop.board)
            if steps != self._steps:
                self._steps = steps
                self._emit(TaskEvent("steps", f"{len(steps)} steps", steps=steps))
            await asyncio.sleep(self._observe_wait_s)

    async def _play(self) -> None:
        while not self._ended:
            await self._wait_for_event()
            ready = not self._output.empty()
            observation = await self._observe()
            await self._schedule(observation)
            if ready:
                await self._process(self._output.get_nowait(), observation)

    def _show_phase(self) -> None:
        if self._question is not None or not self._instructions:
            return
        if self._calls:
            self._emit(TaskEvent("thinking", "Thinking"))
        elif self._running:
            self._emit(TaskEvent("acting", "Dexter is acting."))
        else:
            self._emit(TaskEvent("waiting", "Waiting for your next message."))

    async def _wait_for_event(self) -> None:
        self._inbox_signal.clear()
        if self._input_pending() or not self._output.empty() or self._refresh:
            return
        free = not self._slots_full()
        if free and (self._owes_turn or self._unheard or self._can_reconcile()):
            return
        if any(f.done() for f in self._readings):
            return
        self._show_phase()
        if self._running:
            try:
                async with asyncio.timeout(self._observe_wait_s):
                    await self._guard(self._inbox_signal.wait())
            except TimeoutError:
                return
        else:
            await self._guard(self._inbox_signal.wait())

    async def _observe(self) -> Observation:
        wait = NO_WAIT_S if self._input_pending() or self._refresh else self._observe_wait_s
        observation = await self._call(self._desktop.observe, wait)
        self._refresh = False
        self._record_observation(observation)
        if (notice := self._pointer_notices.event_for(observation)) is not None:
            self._emit(notice)
        self._track_progress(await self._call(self._desktop.board))
        self._track_confirm(observation)
        self._carried.extend(report_lines(observation))
        self._ended_batch = self._running and not observation.running and not observation.held
        self._running = observation.running
        return observation

    def _track_progress(self, steps: tuple[BatchStep, ...]) -> None:
        for step in steps:
            if step.id not in self._origins or self._plan.progress[step.id] == step.state:
                continue
            self._plan.progress[step.id] = step.state
            self._record.event(
                EventKind.ACTION_PROGRESS,
                **self._origins[step.id],
                action_id=step.id,
                state=step.state,
            )

    def _can_reconcile(self) -> bool:
        open_calls = (call for call in self._calls.values() if not call.superseded)
        return bool(self._conflicts) and not any(call.conflicts for call in open_calls)

    async def _schedule(self, observation: Observation) -> None:
        self._route_messages()
        await self._answer_confirm()
        pending, self._accepted = self._accepted, []
        for message in pending:
            self._instructions.append(message.instruction)
            self._add_message(message)
            self._unheard = True
        self._make_room_for_speech()
        if not self._instructions or self._slots_full():
            return
        conflicts = []
        if self._can_reconcile():
            conflicts, self._conflicts = self._plan.unresolved(self._conflicts), []
        if conflicts or self._unheard:
            await self._launch(observation, conflicts or None)
        elif self._question is None:
            await self._check(observation)

    async def _check(self, observation: Observation) -> None:
        tail = ()
        if not any(call.taken for call in self._calls.values()):
            tail = stream.lookahead_tail(observation, self._lookahead_steps, self._looked_ahead)
        for check in progress_checks(self._calls.values()) if tail else ():
            self._supersede(check)
        if tail or self._needs_check(observation):
            await self._launch(observation, lookahead=tail)

    def _make_room_for_speech(self) -> None:
        if self._unheard and self._slots_full():
            self._supersede(check_to_supersede(self._calls.values()))

    def _slots_full(self) -> bool:
        return sum(not call.superseded for call in self._calls.values()) >= self._max_calls

    def _supersede(self, call: Call | None) -> None:
        if call is None:
            return
        assert call.future is not None
        call.superseded, call.declined, call.failure = True, True, SUPERSEDED_NOTE
        call.future.cancel()
        self._conflicts[:0] = call.conflicts or []
        self._record.event(EventKind.PROPOSAL, **call.fields, decision="superseded")

    def _needs_check(self, observation: Observation) -> bool:
        streaming = any(call.taken for call in self._calls.values())
        if self._owes_turn or (self._ended_batch and not streaming):
            return True
        if streaming or self._reported >= self._consumed + len(self._carried):
            return False
        if observation.running:
            return not any(call.checking for call in self._calls.values())
        return True

    async def _launch(
        self,
        observation: Observation,
        conflicts: list[Conflict] | None = None,
        lookahead: tuple[str, ...] = (),
    ) -> None:
        screen, jpeg = await self._call(self._read_screen, observation)
        self._counter += 1
        seq = len(self._instructions)
        for_speech, self._unheard = self._unheard, False
        carried = [line for line in self._carried if line not in report_lines(observation)]
        state = "\n".join([screen, *carried, f"Through instruction {seq}", self._plan.describe()])
        if self._question is not None:
            state += f"\n{QUESTION_PAUSE_NOTE}"
        if lookahead:
            state += f"\n{stream.lookahead_note(lookahead)}"
            self._looked_ahead = lookahead[-1]
        if conflicts:
            state += (
                "\nReconcile these unexecuted proposals against the current screen:\n"
                + "\n".join(c.describe() for c in conflicts)
            )
        messages = self._conversation.messages(state, jpeg)
        call = Call(
            self._counter,
            seq,
            self._plan.snapshot(),
            observation,
            state,
            messages,
            self._consumed + len(self._carried),
            self._owes_turn,
            conflicts,
            for_speech,
            lookahead,
        )
        self._owes_turn = False
        self._reported = call.feedback
        self._calls[call.id] = call
        self._emit(TaskEvent("thinking", "Thinking"))
        self._record.event(
            EventKind.CALL_STARTED,
            **call.fields,
            base_revision=call.base.revision,
            conflicts=[c.call_id for c in conflicts or []],
        )
        call.future = asyncio.create_task(self._request(call))

    async def _request(self, call: Call) -> ModelReply:
        async def receive(text: str) -> None:
            if call.declined or call.failure:
                return
            prefix = streamed_reply(text)
            if prefix is None or len(proposed_actions(prefix)) <= len(call.taken):
                return
            event = CallOutput(call, prefix)
            self._output.put_nowait(event)
            self._inbox_signal.set()
            await event.handled.wait()

        call_fields.set(call.fields)
        purpose = Purpose.RECONCILE if call.conflicts else Purpose.TURN
        handler = None if call.observation.held else receive
        try:
            return await self._model.complete(call.messages, purpose, handler)
        finally:
            self._output.put_nowait(CallOutput(call))
            self._inbox_signal.set()

    async def _process(self, event: CallOutput, observation: Observation) -> None:
        call = event.call
        if event.prefix:
            try:
                await self._stream_actions(call, event.prefix, observation)
            finally:
                event.handled.set()
            return
        await self._complete(call, observation)

    async def _complete(self, call: Call, observation: Observation) -> None:
        del self._calls[call.id]
        self._refresh = True
        if call.superseded:
            return
        assert call.future is not None
        try:
            await self._decide(call, await call.future, observation)
        except ModelError as error:
            self._record.event(EventKind.REPLY_REFUSED, **call.fields, note=str(error))
            if (
                call.seq == len(self._instructions)
                and not self._input_pending()
                and not self._calls
            ):
                raise
        except (ActionRefused, ReplyError) as exc:
            self._refuse_reply(call, str(exc))
        except StaleFrame:
            self._refuse_reply(call, STALE_FRAME_NOTE)
        finally:
            self._record.event(
                EventKind.PROPOSAL,
                **call.fields,
                decision=call.resolution,
                revision=self._plan.revision,
            )

    def _record_observation(self, observation: Observation) -> None:
        fields = observation_fields(observation)
        if fields == self._observed:
            return
        self._observed = fields
        self._record.event(EventKind.OBSERVATION, **fields)

    async def _decide(self, call: Call, result: ModelReply, current: Observation) -> None:
        reply = self._parse(call, result)
        self._first_action(call, reply)
        if call.failure:
            raise ActionRefused(call.failure)
        resolution = self._resolution(call, reply, current)
        if resolution != Resolution.ACCEPT:
            call.resolution = resolution
            return
        await self._call(self._desktop.look, reply.look, call.observation)
        if isinstance(reply, Submit | Edit):
            accepted = await self._execute(call, reply, current)
            if accepted != reply:
                result = replace(result, text=accepted.model_dump_json(by_alias=True))
                reply = accepted
        else:
            await self._control(call, reply, current)
        if not call.taken:
            self._commit_plan(call, reply)
        call.resolution = Resolution.ACCEPT
        count = max(0, call.feedback - self._consumed)
        del self._carried[:count]
        self._consumed += count
        self._add_reply(result, call.state)

    def _parse(self, call: Call, result: ModelReply) -> Reply:
        try:
            reply = parse_reply(result.text)
        except ReplyError as exc:
            self._record.event(
                EventKind.REPLY_INVALID, **call.fields, error=str(exc), text=result.text
            )
            self._emit(TaskEvent("notice", f"The model sent an invalid reply: {exc}"))
            raise ReplyError(f"Your last reply was invalid: {exc}") from exc
        self._record.event(
            EventKind.REPLY_PARSED,
            **call.fields,
            reply=reply.model_dump(mode="json", by_alias=True),
        )
        return reply

    def _commit_plan(self, call: Call, reply: Reply) -> None:
        self._plan.accept(reply, call.base, call.seq)
        for action in proposed_actions(reply):
            self._origins[action.id] = call.fields
        self._record.event(
            EventKind.PLAN_CHANGED,
            **call.fields,
            revision=self._plan.revision,
            items=[item.model_dump() for item in self._plan.items.values()],
        )
        if isinstance(reply, Finish):
            self._record.event(EventKind.SCREEN_VERIFIED, **call.fields)

    def _first_action(self, call: Call, reply: Reply) -> None:
        if proposed_actions(reply) and not call.first_action:
            call.first_action = True
            self._record.event(
                EventKind.FIRST_ACTION, **call.fields, action_id=proposed_actions(reply)[0].id
            )

    def _resolution(self, call: Call, reply: Reply, current: Observation) -> Resolution:
        if call.base.batch < self._plan.closed_batch:
            return Resolution.COVERED
        if not isinstance(reply, Submit | Edit):
            return self._control_resolution(call, reply, current)
        resolution = self._plan.resolve(reply, call.base, call.seq)
        if call.taken and call.base.revision != self._plan.revision:
            resolution = Resolution.RECONCILE
        if resolution == Resolution.RECONCILE:
            self._conflicts.append(Conflict(call.id, call.seq, call.base, reply))
        return resolution

    def _control_resolution(self, call: Call, reply: Reply, current: Observation) -> Resolution:
        if call.seq != len(self._instructions) or call.base.revision != self._plan.revision:
            return Resolution.COVERED
        if self._input_pending() or (call.checking and not current.running):
            return Resolution.COVERED
        self._plan.validate(reply, call.base, call.seq)
        if isinstance(reply, Finish):
            self._plan.verify(reply)
            if current.running or current.held or self._confirm or current.pending:
                raise ActionRefused("Wait for the batch to end before verifying.")
        return Resolution.ACCEPT

    async def _control(self, call: Call, reply: Reply, current: Observation) -> None:
        match reply:
            case Finish():
                await self._finish(reply)
            case Ask():
                self._on_ask(reply)
            case StopBatch():
                await self._stop_current(current)
            case Say() | Continue():
                if isinstance(reply, Say):
                    self._emit(TaskEvent("say", reply.text))
                self._leave_batch_alone(current, call)

    async def _finish(self, reply: Finish) -> None:
        if not self._close_intake_unless_unread():
            raise ActionRefused("A new instruction arrived before verification.")
        await self._end(TaskEvent("finish", reply.text), stop_batch=True)

    async def _stop_current(self, current: Observation) -> None:
        if current.running or current.held:
            await self._call(self._desktop.stop_batch)
            self._withdraw_confirm()
            self._plan.close_batch()
        self._owes_turn = True

    def _refuse_reply(self, call: Call, note: str) -> None:
        self._record.event(EventKind.REPLY_REFUSED, **call.fields, note=note)
        self._carried.append(note)
        self._owes_turn = True

    def _add_reply(self, model_reply: ModelReply, state: str) -> None:
        with self._lock:
            if self._stopped.is_set():
                raise _Stopped
            self._conversation.add_reply(model_reply, state)
        self._compression.start()

    def _send_streamed(
        self,
        actions: list[DesktopAction],
        observation: Observation,
        new_batch: bool,  # noqa: FBT001
    ) -> None:
        with self._desktop_lock:
            if self._stopped.is_set():
                raise _Stopped
            if new_batch:
                self._desktop.submit_actions(actions, observation)
            else:
                self._desktop.append_actions(actions, observation)

    def _leave_batch_alone(self, observation: Observation, call: Call) -> None:
        if observation.running:
            return
        if call.owed:
            self._emit(TaskEvent("notice", "The agent is waiting for you."))
            return
        self._owes_turn = True
        if observation.held is not None:
            self._carried.append(f"Batch held at {observation.held}. Rewrite or remove it.")
        else:
            self._carried.append("No batch is running.")

    def _close_intake_unless_unread(self) -> bool:
        with self._lock:
            if self._inbox:
                return False
            self._intake_closed = True
            return True

    def _close_intake(self) -> None:
        with self._lock:
            self._intake_closed = True

    def _on_ask(self, reply: Ask) -> None:
        self._desktop.hold_for_question()
        self._question = uuid.uuid4().hex
        self._emit(TaskEvent("question", reply.text, self._question, tuple(reply.choices)))

    def _may_stream(self, call: Call, current: Observation, reply: Submit | Edit) -> bool:
        if call.failure or call.base.revision != self._plan.revision:
            return False
        if call.taken:
            return True
        if current.held or any(c.taken for c in self._calls.values()):
            return False
        if isinstance(reply, Edit):
            return current.running or self._may_follow_ended_batch(call)
        return not current.running

    async def _stream_actions(self, call: Call, reply: Submit | Edit, current: Observation) -> None:
        if not self._may_stream(call, current, reply):
            call.declined = True
            return
        try:
            self._plan.validate(reply, call.base, call.seq)
        except ReplyError as exc:
            call.declined = not call.taken
            call.failure = str(exc) if call.taken else None
            return
        try:
            self._first_action(call, reply)
            await self._forward(call, reply)
        except StaleFrame:
            call.failure = STALE_FRAME_NOTE
        except (ActionRefused, ReplyError) as exc:
            call.failure = str(exc)

    async def _forward(self, call: Call, reply: Submit | Edit) -> None:
        fresh = stream.fresh_actions(call, reply, self._plan.sent)
        call.declined = stream.stream_stopped(call, reply, fresh)
        if not fresh:
            return
        portion = stream.streamed_portion(call, reply, fresh)
        await self._call(self._send_streamed, fresh, call.observation, isinstance(portion, Submit))
        self._commit_plan(call, portion)
        call.base = self._plan.snapshot()
        call.taken.update({action.id: action for action in fresh})
        self._refresh = True
        self._record.event(
            EventKind.ACTIONS_STREAMED, **call.fields, ids=[action.id for action in fresh]
        )
        if call.lookahead:
            for stale in ended_batch_checks(self._calls.values()):
                self._supersede(stale)

    async def _finish_edit(self, call: Call, reply: Edit) -> Edit:
        rest = stream.edit_rest(call, reply)
        taken = list(call.taken.values())
        if not (rest.set_ or rest.remove):
            if taken and reply.plan is not None and reply.plan != list(self._plan.items.values()):
                self._commit_plan(call, Continue(kind="continue", plan=reply.plan))
            return reply
        stream.require_no_coordinates(call, rest.set_)
        apply = partial(self._apply_unless_stopped, keep_hold=True)
        applied = await self._call(apply, rest, call.observation)
        if taken:
            self._commit_plan(call, applied)
        return applied.model_copy(update={"set_": [*taken, *applied.set_]})

    async def _execute(
        self, call: Call, reply: Submit | Edit, current: Observation
    ) -> Submit | Edit:
        stream.require_no_coordinates(call, proposed_actions(reply))
        if call.taken:
            await self._forward(call, reply)
            if isinstance(reply, Edit):
                reply = await self._finish_edit(call, reply)
        else:
            problem = self._plan.step_problem(
                reply, current.pending, current.held, running=current.running
            )
            if problem:
                raise ActionRefused(problem)
            if isinstance(reply, Edit) and current.held is None:
                reply = await self._execute_edit(call, reply, current)
            else:
                seen = call.observation.held == current.held
                apply = partial(self._apply_unless_stopped, keep_hold=not seen)
                reply = await self._call(apply, reply, call.observation)
            self._record.event(
                EventKind.ACTIONS_APPLIED,
                **call.fields,
                operation=reply.kind,
                ids=action_ids(proposed_actions(reply)),
            )
            self._refresh = True
        self._emit(TaskEvent("acting", f"Sent {len(proposed_actions(reply))} steps."))
        return reply

    async def _execute_edit(self, call: Call, reply: Edit, current: Observation) -> Edit:
        if not current.running and not self._may_follow_ended_batch(call):
            raise ActionRefused("The batch ended. Verify the current screen.")
        await self._forward(call, reply)
        return await self._finish_edit(call, reply)

    def _may_follow_ended_batch(self, call: Call) -> bool:
        seen = any(
            not c.observation.running and not c.observation.held for c in self._calls.values()
        )
        return bool(self._plan.sent) and (bool(call.lookahead) or not seen)

    @staticmethod
    def _read_screen(observation: Observation) -> tuple[str, bytes]:
        return observation.state, observation.jpeg

    def _apply_unless_stopped(
        self, reply: Submit | Edit, observation: Observation, *, keep_hold: bool = False
    ) -> Submit | Edit:
        with self._desktop_lock:
            if self._stopped.is_set():
                raise _Stopped
            if isinstance(reply, Edit):
                return self._desktop.apply_check(reply, observation, keep_hold=keep_hold)
            self._desktop.apply(reply, observation)
            return reply

    def _open_desktop(self) -> None:
        with self._lock:
            if self._stopped.is_set():
                raise _Stopped
            self._opened = True
        logger.info("desktop open")
        self._record.event(EventKind.DESKTOP_OPEN)
        self._desktop.open()
        self._ready = True
        logger.info("desktop ready")
        self._record.event(EventKind.DESKTOP_READY)

    def _route_messages(self) -> None:
        with self._lock:
            messages, self._inbox = self._inbox, []
            picked, self._picked = self._picked, []
        for question_id, verdict in picked:
            confirm = self._confirm
            if confirm is not None and confirm.question_id == question_id:
                self._verdicts.append((verdict, confirm))
                self._record.event(
                    EventKind.MESSAGE_ROUTED, question_id=question_id, route=Route.VERDICT
                )
        for message in messages:
            confirm = self._confirm
            if confirm is not None and message.question_id == confirm.question_id:
                self._route_confirm_answer(message, confirm)
                continue
            self._accepted.append(message)

    def _route_confirm_answer(self, message: Message, confirm: Confirm) -> None:
        reading = asyncio.create_task(
            self._model.read_verdict(confirm.request.question, message.instruction.text)
        )
        self._readings[reading] = message, confirm
        reading.add_done_callback(lambda _: self._inbox_signal.set())
        self._record_route(message, Route.SPOKEN_VERDICT)

    def _record_route(self, message: Message, route: Route) -> None:
        self._record.event(
            EventKind.MESSAGE_ROUTED,
            instruction_id=message.instruction.instruction_id,
            instruction_seq=len(self._instructions),
            question_id=message.question_id,
            route=route,
        )

    def _add_message(self, message: Message) -> None:
        instruction = message.instruction
        if self._question is not None:
            self._record_route(message, Route.ANSWER)
            self._answer_question(instruction, self._question)
            return
        self._record_route(message, Route.INSTRUCTION)
        self._conversation.add_instruction(instruction, len(self._instructions))

    def _answer_question(self, instruction: Instruction, question_id: str) -> None:
        self._conversation.add_answer(instruction, question_id, len(self._instructions))
        self._emit(TaskEvent("answer_accepted", instruction.text, question_id))
        self._question = None
        self._desktop.release_for_answer()

    def _track_confirm(self, observation: Observation) -> None:
        request = observation.confirming
        current = self._confirm
        if request is None:
            self._withdraw_confirm()
            return
        if (
            current is not None
            and current.request.action is request.action
            and current.request.question == request.question
        ):
            return
        self._withdraw_confirm()
        self._confirm = Confirm(uuid.uuid4().hex, request)
        self._emit(
            TaskEvent(
                "question",
                request.question,
                self._confirm.question_id,
                CONFIRM_CHOICES,
                confirm=True,
            )
        )

    def _withdraw_confirm(self) -> None:
        confirm, self._confirm = self._confirm, None
        if confirm is not None:
            self._emit(TaskEvent("answer_accepted", "The request ended.", confirm.question_id))

    def _read_verdict_answers(self) -> None:
        for future in [f for f in self._readings if f.done()]:
            message, confirm = self._readings.pop(future)
            reading = future.result()
            if self._confirm is not confirm:
                continue
            answer = message.instruction.text
            self._record.event(
                EventKind.VERDICT_READ, answer=answer, verdict=reading.verdict, rest=reading.rest
            )
            if reading.verdict is Verdict.UNCLEAR:
                self._emit(TaskEvent("notice", "Say yes or no to answer the question."))
                self._accepted.append(message)
                continue
            self._verdicts.append((reading.verdict, confirm))
            if reading.rest:
                rest_id = f"{message.instruction.instruction_id}{REST_SUFFIX}"
                self._accepted.append(Message(Instruction(rest_id, reading.rest, None), None))

    async def _answer_confirm(self) -> None:
        self._read_verdict_answers()
        verdicts, self._verdicts = self._verdicts, []
        for verdict, confirm in verdicts:
            if self._confirm is not confirm:
                continue
            self._confirm = None
            request = confirm.request
            self._record.event(
                EventKind.CONFIRM_VERDICT, verdict=verdict, question=request.question
            )
            try:
                if verdict is Verdict.APPROVE:
                    await self._call(self._approve, request)
                else:
                    await self._call(self._reject, request)
            except ApprovalStale as exc:
                self._carried.append(
                    f"The user answered {verdict} to {request.question!r} but it no longer "
                    f"applied: {exc}. Nothing ran for it."
                )
                self._emit(TaskEvent("notice", f"The answer no longer applies: {exc}"))
                continue
            self._emit(TaskEvent("answer_accepted", verdict, confirm.question_id))
            self._owes_turn = bool(self._calls)
            if verdict is Verdict.REJECT:
                self._plan.close_batch()
                self._carried.append(
                    f"The user rejected {request.question!r}. The rest of the batch was dropped."
                )
                self._owes_turn = True

    def _approve(self, request: ConfirmRequest) -> None:
        self._desktop.approve(request, self._prepare_approved)

    def _prepare_approved(self) -> None:
        if self._stopped.is_set():
            raise _Stopped
        if self._restore_focus is not None:
            self._restore_focus()
        if self._stopped.is_set():
            raise _Stopped

    def _reject(self, request: ConfirmRequest) -> None:
        with self._desktop_lock:
            if self._stopped.is_set():
                raise _Stopped
            self._desktop.reject(request)

    def _input_pending(self) -> bool:
        with self._lock:
            return bool(self._inbox) or bool(self._picked)

    async def _call(self, function, *args):
        return await self._guard(asyncio.to_thread(function, *args))

    async def _guard(self, awaitable):
        if self._stopped.is_set():
            awaitable.close()
            raise _Stopped
        work = asyncio.ensure_future(awaitable)
        stop_wait = asyncio.ensure_future(self._stop_signal.wait())
        try:
            await asyncio.wait({work, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
            if self._stopped.is_set():
                raise _Stopped
            return work.result()
        finally:
            stop_wait.cancel()
            work.cancel()

    def _emit(self, event: TaskEvent) -> None:
        if not self._stopped.is_set() and self._phases.admit(event):
            self._put(event)

    def _put(self, event: TaskEvent) -> None:
        self._record.event(EventKind.TASK_EVENT, event=event)
        self._events.put_nowait(event)

    async def _end(self, final: TaskEvent, *, stop_batch: bool) -> None:
        if self._stopped.is_set():
            raise _Stopped
        self._close_intake()
        await self._report_release_failure(stop_batch=stop_batch)
        self._put(final)
        self._ended = True

    async def _finish_stop(self) -> None:
        await self._report_release_failure(stop_batch=True)
        self._put(TaskEvent("stop", "Stopped"))
        self._ended = True

    async def _report_release_failure(self, *, stop_batch: bool) -> None:
        self._release_reported = True
        release = self._request_release(stop_batch=stop_batch)
        failure = await asyncio.to_thread(release.exception)
        if failure is not None:
            self._put(TaskEvent("error", f"Could not release the desktop: {failure}"))

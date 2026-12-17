from __future__ import annotations

from typing import TYPE_CHECKING

from open_skydive.agent.reply import Edit, Submit, action_ids, leading_additions
from open_skydive.desktop import ActionRefused

if TYPE_CHECKING:
    from open_skydive.agent.calls import Call
    from open_skydive.agent.reply import DesktopAction
    from open_skydive.desktop import Observation

ONE_LEFT = "{ids} is the last action of the batch. Plan the steps after it as if it succeeds."
SOME_LEFT = "{ids} are the last actions of the batch. Plan the steps after them as if they succeed."
LOOKAHEAD_RULES = (
    "Add the steps with edit under new ids, and they play right after the batch. "
    "The screenshot is from before those actions, so use only pointer, type, press_key and wait, "
    "never coordinates. Reply continue if the steps depend on what those actions will show."
)
COORDINATE_TOOLS = frozenset({"click", "drag", "move", "scroll"})
LOOKAHEAD_COORDINATES = (
    "Nothing after the batch was sent. A lookahead step cannot use coordinates, "
    "because the screen changes before it plays: {}"
)


def streamable(reply: Submit | Edit, sent: set[str]) -> list[DesktopAction]:
    if isinstance(reply, Submit):
        return reply.actions
    return leading_additions(reply, sent)


def stream_stopped(call: Call, reply: Submit | Edit, fresh: list[DesktopAction]) -> bool:
    return isinstance(reply, Edit) and len(call.taken) + len(fresh) < len(reply.set_)


def uses_coordinates(action: DesktopAction) -> bool:
    inner = action.action if action.tool == "confirm" else action
    return inner.tool in COORDINATE_TOOLS


def require_no_coordinates(call: Call, actions: list[DesktopAction]) -> None:
    placed = [action.id for action in actions if uses_coordinates(action)]
    if call.lookahead and placed:
        raise ActionRefused(LOOKAHEAD_COORDINATES.format(", ".join(placed)))


def fresh_actions(call: Call, reply: Submit | Edit, sent: set[str]) -> list[DesktopAction]:
    taken = len(call.taken)
    actions = streamable(reply, sent - call.taken.keys())
    if taken and isinstance(reply, Submit) and reply.plan != list(call.base.items.values()):
        raise ActionRefused("The plan changed after streaming began.")
    if list(call.taken.values()) != actions[:taken]:
        raise ActionRefused(
            f"The streamed actions already play. Your reply changed them: {', '.join(call.taken)}"
        )
    fresh = actions[taken:]
    used = sent.intersection(action_ids(fresh))
    if used:
        raise ActionRefused(f"These ids were used before: {', '.join(used)}")
    require_no_coordinates(call, fresh)
    return fresh


def streamed_portion(call: Call, reply: Submit | Edit, fresh: list[DesktopAction]) -> Submit | Edit:
    if not call.taken and isinstance(reply, Submit):
        return reply
    return Edit(kind="edit", set=fresh, plan=None if call.taken else reply.plan)


def edit_rest(call: Call, reply: Edit) -> Edit:
    return reply.model_copy(update={"set_": reply.set_[len(call.taken) :]})


def lookahead_tail(observation: Observation, steps: int, last: str | None) -> tuple[str, ...]:
    left = (*((observation.active,) if observation.active else ()), *observation.pending)
    if not observation.running or not left or left[-1] == last:
        return ()
    if len(left) > steps or observation.batch_size <= steps:
        return ()
    return left


def lookahead_note(tail: tuple[str, ...]) -> str:
    template = ONE_LEFT if len(tail) == 1 else SOME_LEFT
    return f"Lookahead: {template.format(ids=', '.join(tail))} {LOOKAHEAD_RULES}"

import json
import re
from collections.abc import Iterator, Sequence
from importlib import resources
from typing import Annotated, Any, Literal, Self

from dexter_client import MAX_WAIT_S
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

ActionId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
Text = Annotated[str, Field(min_length=1)]
Pixel = Annotated[int, Field(strict=True)]

CODE_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n(.*)\n```\Z", re.DOTALL | re.IGNORECASE)
VALUE_ERROR_PREFIX = "Value error, "
TOKENS = re.compile(r'"(?:[^"\\]|\\.)*(?:"|\\?\Z)|[{}\[\]]', re.DOTALL)
ARRAY_OPENS = re.compile(r"\s*:\s*\[")
NESTING = {"{": 1, "[": 1, "}": -1, "]": -1}
TOP_LEVEL = 1
ACTIONS_KEY = '"actions"'
SET_KEY = '"set"'


class ReplyError(ValueError):
    pass


class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Action(Strict):
    plan_item_id: Text | None = None


class Look(Strict):
    x: int = Field(strict=True, ge=0)
    y: int = Field(strict=True, ge=0)
    w: int = Field(strict=True, gt=0)
    h: int = Field(strict=True, gt=0)


class PointerAction(Action):
    id: ActionId
    tool: Literal["pointer"]
    instruction: str = Field(min_length=1)
    window: Pixel | None = None
    area: Look | None = None


class ClickAction(Action):
    id: ActionId
    tool: Literal["click"]
    x: Pixel
    y: Pixel
    button: Literal["left", "right"]
    count: int = Field(strict=True, ge=1, le=3)


class DragAction(Action):
    id: ActionId
    tool: Literal["drag"]
    x: Pixel
    y: Pixel
    to_x: Pixel
    to_y: Pixel


class MoveAction(Action):
    id: ActionId
    tool: Literal["move"]
    x: Pixel
    y: Pixel


class ScrollAction(Action):
    id: ActionId
    tool: Literal["scroll"]
    x: Pixel
    y: Pixel
    notches: Pixel

    @model_validator(mode="after")
    def require_nonzero_notches(self) -> Self:
        if self.notches == 0:
            raise ValueError("notches must not be 0")
        return self


class TypeAction(Action):
    id: ActionId
    tool: Literal["type"]
    text: str = Field(min_length=1)


class PressKeyAction(Action):
    id: ActionId
    tool: Literal["press_key"]
    keys: list[Text] = Field(min_length=1)


class WaitAction(Action):
    id: ActionId
    tool: Literal["wait"]
    seconds: float = Field(gt=0, le=MAX_WAIT_S)


BasicAction = Annotated[
    PointerAction
    | ClickAction
    | DragAction
    | MoveAction
    | ScrollAction
    | TypeAction
    | PressKeyAction
    | WaitAction,
    Field(discriminator="tool"),
]


class ConfirmAction(Action):
    id: ActionId
    tool: Literal["confirm"]
    question: str = Field(min_length=1)
    action: BasicAction


DesktopAction = Annotated[
    PointerAction
    | ClickAction
    | DragAction
    | MoveAction
    | ScrollAction
    | TypeAction
    | PressKeyAction
    | WaitAction
    | ConfirmAction,
    Field(discriminator="tool"),
]


def action_ids(actions: Sequence[Any]) -> list[str]:
    ids: list[str] = []
    for action in actions:
        ids.append(action.id)
        if action.tool == "confirm":
            ids.append(action.action.id)
    return ids


def require_unique_ids(ids: Sequence[str]) -> None:
    repeated = sorted({item for item in ids if ids.count(item) > 1})
    if repeated:
        raise ValueError(f"duplicate action ids: {', '.join(repeated)}")


class PlanItem(Strict):
    id: Text
    instruction_ids: list[Text] = Field(min_length=1)
    item: Text
    done: bool = Field(strict=True)


class Decision(Strict):
    look: Look | None = None
    plan: list[PlanItem] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_unique_items(self) -> Self:
        ids = [item.id for item in self.plan or []]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate plan item ids")
        return self


class Submit(Decision):
    kind: Literal["submit"]
    actions: list[DesktopAction] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_action_ids(self) -> Self:
        require_unique_ids(action_ids(self.actions))
        return self


class Edit(Decision):
    kind: Literal["edit"]
    set_: list[DesktopAction] = Field(default_factory=list, alias="set")
    remove: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_a_consistent_change(self) -> Self:
        if not self.set_ and not self.remove:
            raise ValueError("an edit needs at least one action in set or one id in remove")
        set_ids = action_ids(self.set_)
        require_unique_ids(set_ids)
        both = sorted(set(set_ids) & set(self.remove))
        if both:
            raise ValueError(f"ids in both set and remove: {', '.join(both)}")
        return self


class Continue(Decision):
    kind: Literal["continue"]


class StopBatch(Decision):
    kind: Literal["stop_batch"]


class Ask(Decision):
    kind: Literal["ask"]
    text: Text
    choices: list[Text] = Field(default_factory=list)


class Say(Decision):
    kind: Literal["say"]
    text: Text


class Finish(Decision):
    kind: Literal["finish"]
    text: Text


Reply = Annotated[
    Submit | Edit | Continue | StopBatch | Ask | Say | Finish,
    Field(discriminator="kind"),
]

REPLY_ADAPTER: TypeAdapter[Any] = TypeAdapter(Reply)


def parse_reply(text: str) -> Reply:
    document = parse_json_object(unwrap_code_fence(text.strip()))
    try:
        reply = REPLY_ADAPTER.validate_python(document)
        validate_references(reply)
        return reply
    except ValidationError as error:
        raise ReplyError(describe_validation_error(error)) from error


def proposed_actions(reply: Reply) -> list[DesktopAction]:
    if isinstance(reply, Submit):
        return reply.actions
    if isinstance(reply, Edit):
        return reply.set_
    return []


def validate_references(reply: Reply) -> None:
    items = {item.id for item in reply.plan or []}
    for action in proposed_actions(reply):
        if not action.plan_item_id:
            raise ReplyError("Each top-level action needs a plan_item_id")
        if items and action.plan_item_id not in items:
            raise ReplyError(f"Unknown plan_item_id {action.plan_item_id}")


def reply_schema() -> dict:
    return REPLY_ADAPTER.json_schema(by_alias=True)


def load_prompt() -> str:
    return resources.files("open_skydive.agent").joinpath("prompt.md").read_text("utf-8")


def unwrap_code_fence(text: str) -> str:
    fenced = CODE_FENCE.match(text)
    return fenced.group(1).strip() if fenced else text


def parse_json_object(text: str) -> dict:
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise ReplyError(
            f"The reply is not one JSON object: {error.msg} at line {error.lineno} "
            f"column {error.colno}. Send one JSON object and no other text."
        ) from error
    if not isinstance(document, dict):
        raise ReplyError("The reply must be one JSON object.")
    return document


def describe_validation_error(error: ValidationError) -> str:
    lines = []
    for item in error.errors(include_url=False, include_input=False, include_context=False):
        place = ".".join(str(part) for part in item["loc"])
        message = item["msg"].removeprefix(VALUE_ERROR_PREFIX)
        lines.append(f"{place}: {message}" if place else message)
    return "The reply is invalid. Nothing ran. Fix these and send it again:\n" + "\n".join(lines)


ACTION_ADAPTER: TypeAdapter[Any] = TypeAdapter(DesktopAction)


def closed_actions(text: str, key: str = ACTIONS_KEY) -> list[Any]:
    actions: list[Any] = []
    for source in closed_objects(text, key):
        try:
            action = ACTION_ADAPTER.validate_python(json.loads(source))
        except (json.JSONDecodeError, ValidationError):
            break
        if action.id in {done.id for done in actions}:
            break
        actions.append(action)
    return actions


def closed_objects(text: str, key: str) -> list[str]:
    start = actions_start(text, key)
    if start is None:
        return []
    found: list[str] = []
    begin = 0
    for token, depth in array_tokens(text, start):
        if depth == 0 and token.group() == "{":
            begin = token.start()
        elif depth == 0 and token.group() == "}":
            found.append(text[begin : token.end()])
    return found


def actions_start(text: str, key: str) -> int | None:
    depth = 0
    for token in TOKENS.finditer(text):
        if token.group() == key and depth == TOP_LEVEL:
            opened = ARRAY_OPENS.match(text, token.end())
            if opened:
                return opened.end()
        depth += NESTING.get(token.group(), 0)
    return None


def array_tokens(text: str, start: int) -> Iterator[tuple[re.Match[str], int]]:
    depth = 0
    for token in TOKENS.finditer(text, start):
        depth += min(NESTING.get(token.group(), 0), 0)
        if depth < 0:
            return
        yield token, depth
        depth += max(NESTING.get(token.group(), 0), 0)


def streamed_reply(text: str) -> Submit | Edit | None:
    key = ACTIONS_KEY if actions_start(text, ACTIONS_KEY) is not None else SET_KEY
    objects = closed_objects(text, key)
    if not objects:
        return None
    end = text.index(objects[-1], actions_start(text, key)) + len(objects[-1])
    try:
        reply = parse_reply(text[:end] + "]}")
    except ReplyError:
        return None
    if isinstance(reply, Submit) and not reply.plan:
        return None
    return reply if isinstance(reply, Submit | Edit) else None


def leading_additions(reply: Edit, used: set[str]) -> list[DesktopAction]:
    additions: list[DesktopAction] = []
    for action in reply.set_:
        if action.id in used:
            break
        additions.append(action)
    return additions

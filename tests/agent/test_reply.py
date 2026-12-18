import json
import re

import pytest
from dexter_client import MAX_WAIT_S

from open_skydive.agent.reply import (
    Ask,
    ClickAction,
    Continue,
    DragAction,
    Edit,
    Finish,
    Look,
    MoveAction,
    PlanItem,
    PointerAction,
    PressKeyAction,
    ReplyError,
    Say,
    ScrollAction,
    StopBatch,
    Submit,
    TypeAction,
    WaitAction,
    load_prompt,
    parse_reply,
    reply_schema,
)

SHARED_EXAMPLES = [
    '{"kind":"submit","actions":[{"id":"a","plan_item_id":"goal","tool":"pointer","instruction":"Click the title field"},{"id":"b","plan_item_id":"goal","tool":"type","text":"Draft"}]}',
    '{"kind":"edit","set":[{"id":"b","plan_item_id":"goal","tool":"type","text":"Agenda"}],"remove":[]}',
    '{"kind":"continue"}',
    '{"kind":"stop_batch"}',
    '{"kind":"ask","text":"Which title should I use?","choices":["Draft","Agenda"]}',
    '{"kind":"say","text":"The title field is open."}',
    '{"kind":"finish","text":"The title is Agenda."}',
]


def submit_text(*actions: dict) -> str:
    return json.dumps({"kind": "submit", "actions": list(actions)})


def test_shared_examples_parse_to_their_decision_kinds():
    kinds = [type(parse_reply(text)) for text in SHARED_EXAMPLES]

    assert kinds == [Submit, Edit, Continue, StopBatch, Ask, Say, Finish]


def test_submit_with_all_eight_actions_parses():
    text = submit_text(
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "pointer",
            "instruction": "Click the search field",
        },
        {
            "id": "b",
            "plan_item_id": "goal",
            "tool": "click",
            "x": 10,
            "y": 20,
            "button": "right",
            "count": 2,
        },
        {"id": "c", "plan_item_id": "goal", "tool": "drag", "x": 1, "y": 2, "to_x": 30, "to_y": 40},
        {"id": "d", "plan_item_id": "goal", "tool": "move", "x": 5, "y": 6},
        {"id": "e", "plan_item_id": "goal", "tool": "scroll", "x": 5, "y": 6, "notches": -3},
        {"id": "f", "plan_item_id": "goal", "tool": "type", "text": "hello"},
        {"id": "g", "plan_item_id": "goal", "tool": "press_key", "keys": ["cmd", "a"]},
        {"id": "h", "plan_item_id": "goal", "tool": "wait", "seconds": 1.5},
    )

    reply = parse_reply(text)

    assert [type(action) for action in reply.actions] == [
        PointerAction,
        ClickAction,
        DragAction,
        MoveAction,
        ScrollAction,
        TypeAction,
        PressKeyAction,
        WaitAction,
    ]
    assert reply.actions[4].notches == -3
    assert reply.actions[6].keys == ["cmd", "a"]


def test_reply_inside_one_code_fence_parses():
    fenced = "```json\n" + SHARED_EXAMPLES[2] + "\n```"

    assert isinstance(parse_reply(fenced), Continue)


def test_edit_uses_set_alias_and_exposes_set_underscore():
    reply = parse_reply(SHARED_EXAMPLES[1])

    assert reply.set_[0].id == "b"
    assert reply.remove == []


def test_edit_with_only_remove_parses():
    reply = parse_reply('{"kind":"edit","remove":["b"]}')

    assert reply.set_ == []
    assert reply.remove == ["b"]


def test_ask_without_choices_has_empty_choices():
    reply = parse_reply('{"kind":"ask","text":"Which one?"}')

    assert reply.choices == []


def test_wait_at_the_client_maximum_parses():
    text = submit_text({"id": "a", "plan_item_id": "goal", "tool": "wait", "seconds": MAX_WAIT_S})

    assert parse_reply(text).actions[0].seconds == MAX_WAIT_S


def test_schema_uses_the_set_alias_and_lists_every_kind():
    schema = json.dumps(reply_schema())

    assert '"set"' in schema
    assert '"set_"' not in schema
    for kind in ["submit", "edit", "continue", "stop_batch", "ask", "say", "finish"]:
        assert f'"{kind}"' in schema


def test_malformed_final_action_rejects_the_whole_reply():
    text = submit_text(
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "pointer",
            "instruction": "Click the title field",
        },
        {"id": "b", "plan_item_id": "goal", "tool": "click", "x": 10, "button": "left", "count": 1},
    )

    with pytest.raises(ReplyError, match=r"actions\.1"):
        parse_reply(text)


@pytest.mark.parametrize("bad", ["../a", "a b", ".a", "a/b", ""])
def test_an_action_id_must_name_a_folder(bad):
    text = submit_text({"id": bad, "plan_item_id": "goal", "tool": "type", "text": "one"})

    with pytest.raises(ReplyError, match="id"):
        parse_reply(text)


def test_duplicate_ids_in_a_submit_are_rejected():
    text = submit_text(
        {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "one"},
        {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "two"},
    )

    with pytest.raises(ReplyError, match="duplicate"):
        parse_reply(text)


def test_duplicate_ids_in_an_edit_set_are_rejected():
    text = json.dumps(
        {
            "kind": "edit",
            "set": [
                {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "one"},
                {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "two"},
            ],
        }
    )

    with pytest.raises(ReplyError, match="duplicate"):
        parse_reply(text)


def test_edit_that_sets_and_removes_one_id_is_rejected():
    text = json.dumps(
        {
            "kind": "edit",
            "set": [{"id": "a", "plan_item_id": "goal", "tool": "type", "text": "one"}],
            "remove": ["a"],
        }
    )

    with pytest.raises(ReplyError, match="both"):
        parse_reply(text)


def test_empty_edit_is_rejected():
    with pytest.raises(ReplyError, match="at least one"):
        parse_reply('{"kind":"edit","set":[],"remove":[]}')


def test_empty_submit_is_rejected():
    with pytest.raises(ReplyError):
        parse_reply('{"kind":"submit","actions":[]}')


def test_unknown_action_tool_is_rejected():
    text = submit_text({"id": "a", "plan_item_id": "goal", "tool": "hover", "x": 1, "y": 2})

    with pytest.raises(ReplyError, match="hover"):
        parse_reply(text)


def test_unknown_decision_kind_is_rejected():
    with pytest.raises(ReplyError, match="retry"):
        parse_reply('{"kind":"retry"}')


@pytest.mark.parametrize(
    "action",
    [
        {"id": "", "plan_item_id": "goal", "tool": "type", "text": "x"},
        {"id": "a", "plan_item_id": "goal", "tool": "type", "text": ""},
        {"id": "a", "plan_item_id": "goal", "tool": "press_key", "keys": []},
        {"id": "a", "plan_item_id": "goal", "tool": "scroll", "x": 1, "y": 2, "notches": 0},
        {"id": "a", "plan_item_id": "goal", "tool": "wait", "seconds": 0},
        {"id": "a", "plan_item_id": "goal", "tool": "wait", "seconds": MAX_WAIT_S + 1},
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "click",
            "x": 1,
            "y": 2,
            "button": "middle",
            "count": 1,
        },
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "click",
            "x": 1,
            "y": 2,
            "button": "left",
            "count": 4,
        },
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "click",
            "x": 1.5,
            "y": 2,
            "button": "left",
            "count": 1,
        },
        {
            "id": "a",
            "plan_item_id": "goal",
            "tool": "click",
            "x": True,
            "y": 2,
            "button": "left",
            "count": 1,
        },
        {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "x", "extra": 1},
        {"plan_item_id": "goal", "tool": "type", "text": "x"},
    ],
)
def test_invalid_action_fields_are_rejected(action):
    with pytest.raises(ReplyError):
        parse_reply(submit_text(action))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '"continue"',
        '{"kind":"continue"} {"kind":"continue"}',
        '{"kind":"continue","note":"x"}',
        'Here is my answer: {"kind":"continue"}',
        '```json\n{"kind":"continue"}\n```\n```json\n{"kind":"continue"}\n```',
    ],
)
def test_text_that_is_not_exactly_one_json_object_is_rejected(text):
    with pytest.raises(ReplyError):
        parse_reply(text)


def test_error_message_does_not_echo_the_rejected_input():
    text = submit_text(
        {"id": "a", "plan_item_id": "goal", "tool": "type", "text": "secret-password", "extra": 1}
    )

    with pytest.raises(ReplyError) as error:
        parse_reply(text)

    assert "secret-password" not in str(error.value)


def prompt_examples() -> list[str]:
    return re.findall(r"```json\n(.*?)\n```", load_prompt(), flags=re.DOTALL)


def test_every_prompt_example_parses():
    examples = prompt_examples()

    assert examples
    for example in examples:
        parse_reply(example)


def test_prompt_examples_cover_every_decision_kind_and_action():
    parsed = [parse_reply(example) for example in prompt_examples()]
    kinds = {reply.kind for reply in parsed}
    tools = {
        action.tool
        for reply in parsed
        for action in [*getattr(reply, "actions", []), *getattr(reply, "set_", [])]
    }

    assert kinds == {"submit", "edit", "continue", "stop_batch", "ask", "say", "finish"}
    assert tools == {
        "pointer",
        "click",
        "drag",
        "move",
        "scroll",
        "type",
        "press_key",
        "wait",
        "confirm",
    }


def confirm_text(**changes) -> str:
    action = {
        "id": "send_click",
        "plan_item_id": "goal",
        "tool": "pointer",
        "instruction": 'Click the "Send" button',
    }
    step = {
        "id": "send_ok",
        "plan_item_id": "goal",
        "tool": "confirm",
        "question": "Send this draft to Alex?",
        "action": action,
    }
    return submit_text({**step, **changes})


def test_confirm_holds_one_desktop_action_and_a_question():
    reply = parse_reply(confirm_text())

    assert reply.actions[0].tool == "confirm"
    assert reply.actions[0].question == "Send this draft to Alex?"
    assert reply.actions[0].action.id == "send_click"


@pytest.mark.parametrize(
    "changes",
    [
        {"question": ""},
        {"action": None},
        {
            "action": {
                "id": "x",
                "plan_item_id": "goal",
                "tool": "confirm",
                "question": "q",
                "action": {"id": "y", "plan_item_id": "goal", "tool": "wait", "seconds": 1},
            }
        },
        {"action": {"id": "send_ok", "plan_item_id": "goal", "tool": "wait", "seconds": 1}},
        {"extra": 1},
    ],
)
def test_confirm_rejects_a_missing_question_a_nested_confirm_and_a_repeated_id(changes):
    with pytest.raises(ReplyError):
        parse_reply(confirm_text(**changes))


def test_prompt_uses_no_dexter_tool_names_for_actions():
    assert '"key"' not in load_prompt()


@pytest.mark.parametrize(
    "text",
    [
        '{"kind":"ask","text":""}',
        '{"kind":"ask","text":"Which?","choices":["Draft",""]}',
        '{"kind":"say","text":""}',
        '{"kind":"finish","text":""}',
        '{"kind":"edit","remove":[""]}',
        '{"kind":"submit","actions":[{"id":"a","plan_item_id":"goal","tool":"press_key","keys":["cmd",""]}]}',
    ],
)
def test_empty_strings_are_rejected(text):
    with pytest.raises(ReplyError):
        parse_reply(text)


@pytest.mark.parametrize("label", ["JSON", "Json", "json", ""])
def test_code_fence_label_is_accepted_in_any_letter_case(label):
    fenced = f"```{label}\n" + SHARED_EXAMPLES[2] + "\n```"

    assert isinstance(parse_reply(fenced), Continue)


def test_prompt_states_the_dexter_hold_and_placement_rules():
    prompt = load_prompt()

    assert "held at the head of the queue" in prompt
    assert "next to the first rewritten action" in prompt
    assert "never act yourself" not in prompt


def test_prompt_edit_examples_do_not_mix_a_rewrite_with_an_addition():
    edits = [parse_reply(example) for example in prompt_examples()]
    edits = [reply for reply in edits if isinstance(reply, Edit)]

    assert edits
    assert all(not (reply.set_ and len(reply.set_) > 1) for reply in edits)


LOOK = {"x": 10, "y": 20, "w": 30, "h": 40}
KIND_TEXTS = {
    "submit": {"actions": [{"id": "a", "plan_item_id": "goal", "tool": "wait", "seconds": 1}]},
    "edit": {"set": [], "remove": ["a"]},
    "continue": {},
    "stop_batch": {},
    "ask": {"text": "Which title should I use?"},
    "say": {"text": "The title field is open."},
    "finish": {"text": "The title is Agenda."},
}


@pytest.mark.parametrize("kind", KIND_TEXTS)
def test_every_reply_kind_may_carry_a_look(kind):
    reply = parse_reply(json.dumps({"kind": kind, **KIND_TEXTS[kind], "look": LOOK}))

    assert reply.look == Look(x=10, y=20, w=30, h=40)


@pytest.mark.parametrize("kind", KIND_TEXTS)
def test_a_reply_without_a_look_has_none(kind):
    assert parse_reply(json.dumps({"kind": kind, **KIND_TEXTS[kind]})).look is None


@pytest.mark.parametrize(
    "look",
    [
        {"x": 0, "y": 0, "w": 0, "h": 5},
        {"x": 0, "y": 0, "w": 5, "h": 0},
        {"x": -1, "y": 0, "w": 5, "h": 5},
        {"x": 0, "y": -1, "w": 5, "h": 5},
        {"x": 1.5, "y": 0, "w": 5, "h": 5},
        {"x": "1", "y": 0, "w": 5, "h": 5},
        {"x": 0, "y": 0, "w": 5},
        {"x": 0, "y": 0, "w": 5, "h": 5, "z": 1},
        None,
    ][:-1],
)
def test_a_malformed_look_is_refused(look):
    with pytest.raises(ReplyError, match="look"):
        parse_reply(json.dumps({"kind": "continue", "look": look}))


def test_a_look_inside_an_action_is_refused():
    action = {"id": "a", "plan_item_id": "goal", "tool": "wait", "seconds": 1, "look": LOOK}

    with pytest.raises(ReplyError, match="look"):
        parse_reply(submit_text(action))


def test_the_schema_offers_look_on_every_reply_kind():
    schema = reply_schema()

    for name in ("Submit", "Edit", "Continue", "StopBatch", "Ask", "Say", "Finish"):
        assert "look" in schema["$defs"][name]["properties"]


def test_the_prompt_tells_the_model_about_look():
    assert '"look"' in load_prompt()


PLAN = [
    {"id": "open", "instruction_ids": ["1"], "item": "Open the dialog", "done": True},
    {"id": "goal", "instruction_ids": ["1"], "item": "Fill the form", "done": False},
]


@pytest.mark.parametrize("kind", KIND_TEXTS)
def test_every_reply_kind_may_carry_a_plan(kind):
    reply = parse_reply(json.dumps({"kind": kind, **KIND_TEXTS[kind], "plan": PLAN}))

    assert reply.plan == [
        PlanItem(id="open", instruction_ids=["1"], item="Open the dialog", done=True),
        PlanItem(id="goal", instruction_ids=["1"], item="Fill the form", done=False),
    ]


@pytest.mark.parametrize("kind", KIND_TEXTS)
def test_a_reply_without_a_plan_has_none(kind):
    assert parse_reply(json.dumps({"kind": kind, **KIND_TEXTS[kind]})).plan is None


@pytest.mark.parametrize(
    "plan",
    [
        [],
        [{"item": "", "done": False}],
        [{"item": "Fill the form"}],
        [{"item": "Fill the form", "done": "yes"}],
        [{"item": "Fill the form", "done": 1}],
        [{"item": "Fill the form", "done": False, "note": "x"}],
        "Fill the form",
    ],
)
def test_a_malformed_plan_is_refused(plan):
    with pytest.raises(ReplyError, match="plan"):
        parse_reply(json.dumps({"kind": "continue", "plan": plan}))


def test_the_prompt_marks_items_done_only_from_a_screenshot():
    prompt = load_prompt()

    assert '"plan"' in prompt
    assert "Mark an item done only when a screenshot shows it done." in prompt
    assert "A step result is Dexter's report, not proof." in prompt


def test_the_prompt_puts_dexter_first_and_coordinates_only_when_it_fails_or_for_precision():
    prompt = load_prompt()

    assert "Use Dexter first for all mouse work." in prompt
    assert "Dexter failed on that target." in prompt
    assert "pixel-perfect precision" in prompt
    assert "often wrong" not in prompt


def test_action_needs_a_reference_to_the_proposed_outcome():
    action = {"id": "a", "tool": "type", "text": "Draft"}
    with pytest.raises(ReplyError, match="plan_item_id"):
        parse_reply(submit_text(action))
    with pytest.raises(ReplyError, match="plan_item_id"):
        parse_reply(
            json.dumps(
                {"kind": "submit", "plan": PLAN, "actions": [dict(action, plan_item_id="other")]}
            )
        )

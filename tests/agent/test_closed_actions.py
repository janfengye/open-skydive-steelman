import json

from open_skydive.agent.reply import (
    Edit,
    closed_actions,
    leading_additions,
    parse_reply,
    streamed_reply,
)

REPLY = {
    "plan": [
        {"id": "goal", "instruction_ids": ["1"], "item": "Open the {menu} [x]", "done": False}
    ],
    "kind": "submit",
    "actions": [
        {
            "id": "a1",
            "plan_item_id": "goal",
            "tool": "pointer",
            "instruction": 'Click the "File {x}" menu',
        },
        {"id": "a2", "plan_item_id": "goal", "tool": "type", "text": 'a "quoted" ] } text'},
        {
            "id": "a3",
            "plan_item_id": "goal",
            "tool": "confirm",
            "question": "Send?",
            "action": {"id": "a3k", "tool": "press_key", "keys": ["enter"]},
        },
    ],
}


def ids(text):
    return [action.id for action in closed_actions(text)]


def test_each_prefix_holds_only_the_actions_whose_object_closed():
    text = json.dumps(REPLY)
    seen = [ids(text[:end]) for end in range(len(text) + 1)]

    assert seen[0] == []
    assert seen[-1] == ["a1", "a2", "a3"]
    firsts = [seen.index(expected) for expected in (["a1"], ["a1", "a2"], ["a1", "a2", "a3"])]
    assert firsts == sorted(firsts)
    a1_closes = text.index('menu"}') + len('menu"}')
    assert seen[a1_closes - 1] == []
    assert seen[a1_closes] == ["a1"]
    assert [action.id for action in parse_reply(text).actions] == ["a1", "a2", "a3"]


def test_the_streamed_actions_equal_the_parsed_ones():
    text = json.dumps(REPLY)

    assert closed_actions(text) == parse_reply(text).actions


def test_an_actions_key_below_the_top_level_is_not_taken():
    text = json.dumps(
        {"kind": "edit", "set": [{"id": "x", "tool": "wait", "seconds": 1, "actions": []}]}
    )

    assert closed_actions(text) == []


def test_an_edit_set_is_not_streamed():
    text = json.dumps({"kind": "edit", "set": [{"id": "x", "tool": "wait", "seconds": 1}]})

    assert closed_actions(text) == []


def test_an_invalid_object_ends_the_list():
    text = json.dumps(
        {
            "kind": "submit",
            "actions": [
                {"id": "a1", "tool": "wait", "seconds": 1},
                {"id": "a2", "tool": "nope"},
                {"id": "a3", "tool": "wait", "seconds": 1},
            ],
        }
    )

    assert ids(text) == ["a1"]


def test_a_repeated_id_ends_the_list():
    text = json.dumps(
        {
            "kind": "submit",
            "actions": [
                {"id": "a1", "tool": "wait", "seconds": 1},
                {"id": "a1", "tool": "wait", "seconds": 2},
            ],
        }
    )

    assert ids(text) == ["a1"]


def test_a_fenced_reply_streams_too():
    text = "```json\n" + json.dumps(REPLY)

    assert ids(text) == ["a1", "a2", "a3"]


EDIT = {
    "kind": "edit",
    "plan": REPLY["plan"],
    "set": [REPLY["actions"][1], {**REPLY["actions"][0], "instruction": "Click the menu"}],
    "remove": ["a3"],
}


def test_an_unfinished_edit_streams_each_closed_action_of_its_set():
    text = json.dumps(EDIT)
    first_closes = text.index('text"}') + len('text"}')

    assert streamed_reply(text[: first_closes - 1]) is None
    streamed = streamed_reply(text[:first_closes])
    assert isinstance(streamed, Edit)
    assert [action.id for action in streamed.set_] == ["a2"]
    assert [action.id for action in streamed_reply(text).set_] == ["a2", "a1"]


def test_a_submit_streams_only_once_its_plan_is_written():
    late_plan = {"kind": "submit", "actions": REPLY["actions"][:1], "plan": REPLY["plan"]}

    assert streamed_reply(json.dumps(late_plan)[:-80]) is None


def test_the_additions_of_an_edit_end_at_the_first_used_id():
    edit = parse_reply(json.dumps(EDIT))

    assert [action.id for action in leading_additions(edit, {"a1"})] == ["a2"]
    assert [action.id for action in leading_additions(edit, {"a2"})] == []
    assert [action.id for action in leading_additions(edit, set())] == ["a2", "a1"]

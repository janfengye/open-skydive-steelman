import json
import re
import wave

import pytest

from open_skydive.session_record import (
    EventKind,
    Sequences,
    SessionRecord,
    SoundFormat,
    TaskRecord,
    Usage,
)

IDLE_S = 300


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def read_events(folder):
    return [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]


def test_a_sequence_writes_its_summary_events_images_and_audio(tmp_path):
    clock = Clock()
    sequences = Sequences(tmp_path, IDLE_S, {"openai_model": "m"}, clock)
    record = sequences.touch(busy=False)
    task = TaskRecord(record, "t1")

    task.event(EventKind.TASK_OPEN)
    first = task.image(b"\xff\xd8one")
    again = task.image(b"\xff\xd8one")
    sound = record.audio(4, b"\x00\x01" * 160, SoundFormat(16000, 2))
    clock.now += 5
    sequences.close()

    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{6}", record.folder.name)
    assert first == again
    assert (record.folder / first).read_bytes() == b"\xff\xd8one"
    with wave.open(str(record.folder / sound)) as recorded:
        assert recorded.getframerate() == 16000
        assert recorded.getnframes() == 160
    summary = json.loads((record.folder / "session.json").read_text())
    assert summary == {
        "openai_model": "m",
        "started_at": 1000.0,
        "ended_at": 1005.0,
        "usage": {},
    }
    assert [(e["kind"], e["task"]) for e in read_events(record.folder)] == [("task_open", "t1")]


def test_activity_after_the_idle_time_starts_a_new_folder_unless_a_task_runs(tmp_path):
    clock = Clock()
    sequences = Sequences(tmp_path, IDLE_S, {}, clock)
    first = sequences.touch(busy=False)
    clock.now += IDLE_S + 1
    assert sequences.touch(busy=True) is first
    clock.now += IDLE_S + 1
    second = sequences.touch(busy=False)
    sequences.close()

    assert second is not first
    assert json.loads((first.folder / "session.json").read_text())["ended_at"] == 1000.0 + 2 * (
        IDLE_S + 1
    )


def test_a_value_that_cannot_be_written_fails_loud(tmp_path):
    record = SessionRecord(tmp_path / "s", {}, Clock())

    with pytest.raises(TypeError):
        record.event(EventKind.TASK_OPEN, value=object())


def test_usage_totals_add_up_per_purpose_and_land_in_the_summary_file(tmp_path):
    sequences = Sequences(tmp_path, IDLE_S, {}, Clock())
    record = sequences.touch(busy=False)
    task = TaskRecord(record, "t1")

    task.add_usage("turn", Usage(100, 40, 10, 4))
    task.add_usage("turn", Usage(200, None, 20, None))
    task.add_usage("draft", Usage(None, None, None, None))

    usage = json.loads((record.folder / "session.json").read_text())["usage"]
    assert usage["turn"] == {
        "requests": 2,
        "input_tokens": 300,
        "cached_tokens": 40,
        "output_tokens": 30,
        "reasoning_tokens": 4,
    }
    assert usage["draft"] == {
        "requests": 1,
        "input_tokens": None,
        "cached_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
    }
    assert not list(record.folder.glob("*.tmp"))


def test_a_task_traces_its_pointers_under_the_session_folder(tmp_path):
    record = TaskRecord(SessionRecord(tmp_path / "session", {}, Clock()), "task-1")
    assert record.pointer_dir == tmp_path / "session" / "pointer_frames" / "task-1"

import time

import pytest
from dexter_client import MouseButton, Press, ScreenPoint

from open_skydive.session_record import SessionRecord, TaskRecord


@pytest.fixture
def task_record(tmp_path):
    return TaskRecord(SessionRecord(tmp_path / "session", {}, time.time), "task-1")


@pytest.fixture
def pointer_input():
    def enable(thin):
        thin.end_presses = (Press(ScreenPoint(120, 80), MouseButton.LEFT),)

    return enable

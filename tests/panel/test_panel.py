import gc
import os
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtQml import QQmlEngine
from PySide6.QtTest import QTest

from open_skydive.panel import panel as panel_module
from open_skydive.panel.panel import Panel, VoiceState, WorkState

LONG_TEXT = "I want to test this tool, so tell me something about the calendar for Friday and then open the agenda file, read the first three items out loud and ask me which one I want to move to next week."


@pytest.fixture
def panel(qapp):
    created = Panel()
    created.show()
    yield created
    created.close()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def find_item(window, name):
    items = find_items(window, name)
    assert len(items) == 1, name
    return items[0]


def find_items(window, name):
    found = []
    pending = [window.contentItem()]
    while pending:
        item = pending.pop()
        if item.objectName() == name:
            found.append(item)
        pending.extend(item.childItems())
    return sorted(found, key=lambda item: (item.mapToScene(QPointF(0, 0)).y(), item.x()))


def center(item):
    return item.mapToScene(item.boundingRect().center()).toPoint()


def click(qtbot, window, name):
    qtbot.mouseClick(window, Qt.MouseButton.LeftButton, pos=center(find_item(window, name)))


def type_text(window, text):
    for character in text:
        QTest.keyClick(window, character)


def right_click(qtbot, window, name):
    qtbot.mouseClick(window, Qt.MouseButton.RightButton, pos=center(find_item(window, name)))


def open_field(qtbot, panel):
    click(qtbot, panel.input_window, "keyboardButton")


def collect(signal):
    received = []
    signal.connect(received.append)
    return received


def test_both_windows_load_as_windows(panel):
    assert isinstance(panel.input_window, QWindow)
    assert isinstance(panel.notices_window, QWindow)


def test_input_window_floats_above_other_apps_without_a_frame(panel):
    flags = panel.input_window.flags()

    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint


def test_notices_window_never_takes_focus_or_clicks(panel):
    flags = panel.notices_window.flags()

    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowTransparentForInput


def test_input_window_does_not_take_focus_until_the_user_opens_the_field(qtbot, panel):
    assert panel.input_window.flags() & Qt.WindowType.WindowDoesNotAcceptFocus

    open_field(qtbot, panel)

    assert not panel.input_window.flags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert find_item(panel.input_window, "textField").property("activeFocus")


def test_input_window_gives_up_focus_again_after_submitting(qtbot, panel):
    open_field(qtbot, panel)

    type_text(panel.input_window, "hello")
    QTest.keyClick(panel.input_window, Qt.Key.Key_Return)

    assert panel.input_window.flags() & Qt.WindowType.WindowDoesNotAcceptFocus


def test_the_panel_reports_the_field_opening_and_closing(qtbot, panel):
    changes = collect(panel.typing_changed)

    open_field(qtbot, panel)
    QTest.keyClick(panel.input_window, Qt.Key.Key_Escape)

    assert changes == [True, False]


def test_escape_closes_the_field_and_gives_up_focus(qtbot, panel):
    submitted = collect(panel.submitted)
    open_field(qtbot, panel)
    type_text(panel.input_window, "half")

    QTest.keyClick(panel.input_window, Qt.Key.Key_Escape)

    assert submitted == []
    assert panel.input_window.flags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert not find_item(panel.input_window, "textField").isVisible()


def test_at_rest_only_the_orb_shows(qtbot, panel):
    visible = {
        name
        for name in ("orb", "stopButton", "statusPill", "quitButton", "textField")
        if find_item(panel.input_window, name).isVisible()
    }

    assert visible == {"orb"}
    assert find_item(panel.input_window, "keyboardButton").opacity() == 0


def test_the_keyboard_button_fades_in_while_the_pointer_is_on_the_orb_row(qtbot, panel):
    keyboard = find_item(panel.input_window, "keyboardButton")

    QTest.mouseMove(panel.input_window, center(find_item(panel.input_window, "orb")))

    qtbot.waitUntil(lambda: keyboard.opacity() == 1, timeout=2000)


def test_the_keyboard_button_stays_shown_while_typing(qtbot, panel):
    keyboard = find_item(panel.input_window, "keyboardButton")
    open_field(qtbot, panel)

    QTest.mouseMove(panel.input_window, QPoint(2, panel.input_window.height() - 2))
    qtbot.waitUntil(lambda: keyboard.opacity() == 1, timeout=2000)

    assert keyboard.opacity() == 1


def test_the_orb_does_not_move_when_the_keyboard_button_appears(qtbot, panel):
    orb = find_item(panel.input_window, "orb")
    keyboard = find_item(panel.input_window, "keyboardButton")
    before = orb.mapToScene(QPointF(0, 0))

    QTest.mouseMove(panel.input_window, center(orb))
    qtbot.waitUntil(lambda: keyboard.opacity() == 1, timeout=2000)

    assert orb.mapToScene(QPointF(0, 0)) == before


def test_the_resting_orb_is_solid_blue(panel):
    disc = find_item(panel.input_window, "orb").childItems()[0]

    assert disc.property("color").name() == "#0a84ff"


NOT_RESTING = [(voice, WorkState.NONE) for voice in VoiceState if voice is not VoiceState.OFF] + [
    (VoiceState.OFF, work) for work in WorkState if work is not WorkState.NONE
]


@pytest.mark.parametrize(("voice", "work"), NOT_RESTING)
def test_no_other_state_uses_the_resting_blue(panel, voice, work):
    panel.set_voice(voice)
    panel.set_work(work)
    disc = find_item(panel.input_window, "orb").childItems()[0]

    assert disc.property("color").name() != "#0a84ff"


def test_left_click_on_the_orb_requests_a_toggle(qtbot, panel):
    toggles = []
    panel.toggle_requested.connect(lambda: toggles.append(True))

    click(qtbot, panel.input_window, "orb")

    assert toggles == [True]


def drag_orb(qtbot, window, distance):
    start = center(find_item(window, "orb"))
    QTest.mousePress(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(window, start + QPoint(distance, 0))
    QTest.mouseRelease(
        window,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        start + QPoint(distance, 0),
    )


def test_dragging_the_orb_past_the_threshold_moves_instead_of_toggling(qtbot, panel):
    toggles = []
    panel.toggle_requested.connect(lambda: toggles.append(True))
    threshold = QGuiApplication.styleHints().startDragDistance()

    drag_orb(qtbot, panel.input_window, threshold + 10)

    assert toggles == []
    assert find_item(panel.input_window, "orbArea").property("dragging") is True


def test_a_small_wobble_on_the_orb_still_toggles(qtbot, panel):
    toggles = []
    panel.toggle_requested.connect(lambda: toggles.append(True))
    threshold = QGuiApplication.styleHints().startDragDistance()

    drag_orb(qtbot, panel.input_window, threshold - 1)

    assert toggles == [True]


def test_a_click_after_a_drag_toggles_again(qtbot, panel):
    toggles = []
    panel.toggle_requested.connect(lambda: toggles.append(True))
    drag_orb(qtbot, panel.input_window, QGuiApplication.styleHints().startDragDistance() + 10)

    click(qtbot, panel.input_window, "orb")

    assert toggles == [True]


def test_stop_button_shows_and_works_while_a_task_runs(qtbot, panel):
    stops = []
    panel.stop_requested.connect(lambda: stops.append(True))

    panel.set_running(True)
    click(qtbot, panel.input_window, "stopButton")

    assert stops == [True]


def test_stop_button_hides_when_no_task_runs(panel):
    panel.set_running(True)

    panel.set_running(False)

    assert not find_item(panel.input_window, "stopButton").isVisible()


def test_stop_button_stays_clickable_while_a_question_is_open(qtbot, panel):
    stops = []
    panel.stop_requested.connect(lambda: stops.append(True))
    panel.set_running(True)

    panel.set_question("Which title?", ["Draft", "Agenda"])
    click(qtbot, panel.input_window, "stopButton")

    assert stops == [True]


def test_stop_button_stays_clickable_while_the_field_has_focus(qtbot, panel):
    stops = []
    panel.stop_requested.connect(lambda: stops.append(True))
    panel.set_running(True)

    open_field(qtbot, panel)
    click(qtbot, panel.input_window, "stopButton")

    assert stops == [True]


def test_quit_is_hidden_until_a_right_click_on_the_orb(qtbot, panel):
    quits = []
    panel.quit_requested.connect(lambda: quits.append(True))
    assert not find_item(panel.input_window, "quitButton").isVisible()

    right_click(qtbot, panel.input_window, "orb")
    qtbot.wait(50)
    click(qtbot, panel.input_window, "quitButton")

    assert quits == [True]
    assert not find_item(panel.input_window, "quitButton").isVisible()


def test_right_click_on_the_orb_does_not_toggle_listening(qtbot, panel):
    toggles = []
    panel.toggle_requested.connect(lambda: toggles.append(True))

    right_click(qtbot, panel.input_window, "orb")

    assert toggles == []


def test_enter_in_the_field_submits_the_text_and_clears_it(qtbot, panel):
    submitted = collect(panel.submitted)

    open_field(qtbot, panel)
    type_text(panel.input_window, "open the agenda")
    QTest.keyClick(panel.input_window, Qt.Key.Key_Return)

    assert submitted == ["open the agenda"]
    assert find_item(panel.input_window, "textField").property("text") == ""


def test_enter_in_an_empty_field_submits_nothing(qtbot, panel):
    submitted = collect(panel.submitted)

    open_field(qtbot, panel)
    QTest.keyClick(panel.input_window, Qt.Key.Key_Return)

    assert submitted == []


def test_question_shows_one_button_per_choice(qtbot, panel):
    panel.set_question("Which title?", ["Draft", "Agenda"])
    qtbot.wait(50)

    buttons = find_items(panel.input_window, "choiceButton")

    assert [button.property("text") for button in buttons] == ["Draft", "Agenda"]
    assert find_item(panel.input_window, "questionText").property("text") == "Which title?"


def test_choice_button_sends_its_place_once_and_closes_the_question(qtbot, panel):
    submitted = collect(panel.submitted)
    picked = collect(panel.choice_picked)
    panel.set_question("Which title?", ["Draft", "Agenda"])
    qtbot.wait(50)
    second = find_items(panel.input_window, "choiceButton")[1]

    qtbot.mouseClick(panel.input_window, Qt.MouseButton.LeftButton, pos=center(second))

    assert picked == [1]
    assert submitted == []
    assert find_items(panel.input_window, "choiceButton") == []
    assert find_item(panel.input_window, "questionText").property("text") == ""


def test_question_without_choices_shows_only_the_text(panel):
    panel.set_question("What should the file be called?", [])

    assert find_items(panel.input_window, "choiceButton") == []
    assert (
        find_item(panel.input_window, "questionText").property("text")
        == "What should the file be called?"
    )


def test_empty_question_text_clears_the_question(panel):
    panel.set_question("Which title?", ["Draft", "Agenda"])

    panel.set_question("", [])

    assert find_items(panel.input_window, "choiceButton") == []
    assert find_item(panel.input_window, "questionText").property("text") == ""


def test_choices_without_a_question_text_are_rejected(panel):
    with pytest.raises(ValueError, match="question"):
        panel.set_question("", ["Draft"])


def visible_texts(window):
    found = []
    pending = [window.contentItem()]
    while pending:
        item = pending.pop()
        if item.isVisible() and isinstance(item.property("text"), str):
            found.append(item.property("text"))
        pending.extend(item.childItems())
    return found


def test_the_panel_has_no_place_for_the_users_speech(panel):
    assert panel.input_window.property("transcript") is None
    assert find_items(panel.input_window, "transcriptText") == []


def test_model_text_shows_nothing(panel):
    panel.set_model("Model gpt at https://example.test/v1. Transcripts go to that endpoint.")

    assert not find_item(panel.input_window, "statusPill").isVisible()
    assert not any("Model gpt" in text for text in visible_texts(panel.input_window))


def test_the_pill_shows_only_the_task_text(panel):
    panel.set_running(True)
    panel.set_work(WorkState.ACTING)

    panel.set_task("open the calendar")

    assert find_item(panel.input_window, "pillText").property("text") == "open the calendar"
    assert find_item(panel.input_window, "statusPill").isVisible()


def test_the_pill_hides_when_the_task_is_cleared(panel):
    panel.set_work(WorkState.ACTING)
    panel.set_task("open the calendar")

    panel.set_task("")

    assert not find_item(panel.input_window, "statusPill").isVisible()


def test_hiding_speech_hides_the_pill_and_showing_it_brings_the_text_back(panel):
    panel.set_running(True)
    panel.set_work(WorkState.ACTING)
    panel.set_task("open the calendar")

    panel.set_show_speech(False)

    assert not find_item(panel.input_window, "statusPill").isVisible()

    panel.set_show_speech(True)

    assert find_item(panel.input_window, "statusPill").isVisible()
    assert find_item(panel.input_window, "pillText").property("text") == "open the calendar"


def test_the_pill_hides_when_there_is_no_task(panel):
    panel.set_work(WorkState.ACTING)

    assert find_item(panel.input_window, "pillText").property("text") == ""
    assert not find_item(panel.input_window, "statusPill").isVisible()


VOICE_NAMES = [
    (VoiceState.OFF, "Idle"),
    (VoiceState.LISTENING, "Listening"),
    (VoiceState.HEARING, "Hearing you"),
    (VoiceState.TRANSCRIBING, "Transcribing"),
]
WORK_NAMES = [
    (WorkState.THINKING, "Thinking"),
    (WorkState.ACTING, "Dexter is acting"),
    (WorkState.ASKING, "Waiting for you"),
    (WorkState.STOPPING, "Stopping"),
    (WorkState.DONE, "Done"),
    (WorkState.ERROR, "Failed"),
]


@pytest.mark.parametrize(("voice", "name"), VOICE_NAMES)
def test_each_voice_with_no_work_names_only_the_voice_in_the_tooltip(panel, voice, name):
    panel.set_voice(voice)

    assert panel.input_window.property("voice") == voice.value
    assert find_item(panel.input_window, "orbTooltipText").property("text") == name


@pytest.mark.parametrize(("work", "name"), WORK_NAMES)
def test_each_work_with_the_voice_off_names_only_the_work_in_the_tooltip(panel, work, name):
    panel.set_work(work)

    assert panel.input_window.property("work") == work.value
    assert find_item(panel.input_window, "orbTooltipText").property("text") == name


def test_the_tooltip_names_the_work_then_the_voice(panel):
    panel.set_voice(VoiceState.HEARING)
    panel.set_work(WorkState.THINKING)

    assert (
        find_item(panel.input_window, "orbTooltipText").property("text") == "Thinking, hearing you"
    )


@pytest.mark.parametrize(("work", "name"), WORK_NAMES)
def test_the_pill_never_shows_the_state_name(panel, work, name):
    panel.set_task("open the calendar")

    panel.set_work(work)

    assert find_item(panel.input_window, "pillText").property("text") == "open the calendar"


def test_the_tooltip_shows_after_hovering_the_orb(qtbot, panel):
    panel.input_window.setProperty("tooltipDelayMs", 30)
    panel.set_voice(VoiceState.HEARING)
    tooltip = find_item(panel.input_window, "orbTooltip")
    assert not tooltip.isVisible()

    QTest.mouseMove(panel.input_window, center(find_item(panel.input_window, "orb")))

    qtbot.waitUntil(tooltip.isVisible, timeout=2000)


def test_the_tooltip_stays_hidden_away_from_the_orb(qtbot, panel):
    panel.input_window.setProperty("tooltipDelayMs", 30)

    QTest.mouseMove(panel.input_window, QPoint(5, 5))
    qtbot.wait(100)

    assert not find_item(panel.input_window, "orbTooltip").isVisible()


def test_a_long_task_wraps_and_grows_the_status_pill(qtbot, panel):
    panel.set_work(WorkState.ACTING)
    panel.set_task("open the calendar")
    pill = find_item(panel.input_window, "statusPill")
    short_height = pill.height()

    panel.set_task(LONG_TEXT)
    qtbot.wait(10)

    task = find_item(panel.input_window, "pillText")
    assert task.property("lineCount") > 1
    assert task.property("truncated") is False
    assert pill.height() > short_height


def right_edge(item):
    return item.mapToScene(QPointF(item.width(), 0)).x()


def left_edge(item):
    return item.mapToScene(QPointF(0, 0)).x()


@pytest.mark.parametrize("work", list(WorkState))
def test_a_long_task_pill_fits_inside_the_window(qtbot, panel, work):
    panel.set_running(True)
    panel.set_work(work)
    panel.set_task(LONG_TEXT + " " + LONG_TEXT)
    qtbot.wait(10)
    window_width = panel.input_window.width()

    for name in ("statusPill",):
        item = find_item(panel.input_window, name)
        assert left_edge(item) >= 0, name
        assert right_edge(item) <= window_width, name


@pytest.mark.parametrize("work", list(WorkState))
def test_a_long_question_fits_inside_the_window(qtbot, panel, work):
    panel.set_running(True)
    panel.set_work(work)
    panel.set_question(LONG_TEXT, [LONG_TEXT, "No"])
    qtbot.wait(10)
    window_width = panel.input_window.width()

    items = [
        find_item(panel.input_window, "questionText"),
        *find_items(panel.input_window, "choiceButton"),
    ]

    for item in items:
        assert left_edge(item) >= 0
        assert right_edge(item) <= window_width


def test_a_window_moved_to_the_screen_edge_stays_where_it_was_put(qtbot, panel):
    screen = panel.input_window.screen().geometry()
    x = screen.right() - panel.input_window.width() // 2
    y = screen.top() + 30

    panel.input_window.setPosition(x, y)
    qtbot.wait(20)

    assert panel.input_window.x() == x
    assert panel.input_window.y() == y


def test_a_long_question_shows_in_full(qtbot, panel):
    panel.set_question(LONG_TEXT, ["Yes", "No"])
    qtbot.wait(10)

    question = find_item(panel.input_window, "questionText")
    assert question.property("text") == LONG_TEXT
    assert question.property("lineCount") > 1
    assert question.property("truncated") is False


def test_a_long_notice_shows_in_full(qtbot, panel):
    panel.notify(LONG_TEXT)
    qtbot.wait(10)

    label = find_item(panel.notices_window, "noticeText")

    assert label.property("text") == LONG_TEXT
    assert label.property("lineCount") > 2
    assert label.property("truncated") is False


@pytest.mark.parametrize(
    ("work", "spins"),
    [(work, work in (WorkState.THINKING, WorkState.ACTING)) for work in WorkState],
)
def test_only_thinking_and_acting_spin(panel, work, spins):
    panel.set_work(work)

    assert find_item(panel.input_window, "spinner").isVisible() is spins


def test_the_spinner_shows_over_the_hearing_color(panel):
    panel.set_voice(VoiceState.HEARING)
    panel.set_work(WorkState.ACTING)
    disc = find_item(panel.input_window, "orb").childItems()[0]

    assert find_item(panel.input_window, "spinner").isVisible()
    assert disc.property("color").name() == "#ff9f0a"


def test_a_running_task_alone_does_not_spin(panel):
    panel.set_running(True)

    assert not find_item(panel.input_window, "spinner").isVisible()


def test_done_settles_back_to_no_work_and_clears_the_task(qtbot, panel):
    panel.input_window.setProperty("settleLifetimeMs", 30)
    panel.set_task("open the calendar")

    panel.set_work(WorkState.DONE)

    qtbot.waitUntil(lambda: panel.input_window.property("work") == "none", timeout=2000)
    assert find_item(panel.input_window, "pillText").property("text") == ""


def test_a_new_work_before_the_settle_time_keeps_it(qtbot, panel):
    panel.input_window.setProperty("settleLifetimeMs", 30)
    panel.set_work(WorkState.DONE)

    panel.set_work(WorkState.THINKING)
    qtbot.wait(100)

    assert panel.input_window.property("work") == "thinking"


def test_the_end_of_a_run_changes_neither_voice_nor_work(panel):
    panel.set_running(True)
    panel.set_voice(VoiceState.LISTENING)
    panel.set_work(WorkState.STOPPING)

    panel.set_running(False)

    assert panel.input_window.property("voice") == "listening"
    assert panel.input_window.property("work") == "stopping"
    assert not find_item(panel.input_window, "stopButton").isVisible()


def test_notices_stack_downward_with_the_newest_at_the_bottom(qtbot, panel):
    panel.notify("first")
    panel.notify("second")
    panel.notify("third")
    qtbot.wait(50)

    notices = find_items(panel.notices_window, "notice")

    assert [notice.property("text") for notice in notices] == ["first", "second", "third"]


def test_notices_window_is_hidden_until_there_is_a_notice(panel):
    assert not panel.notices_window.isVisible()

    panel.notify("hello")

    assert panel.notices_window.isVisible()


def test_notices_expire_and_the_window_hides(qtbot, panel, monkeypatch):
    monkeypatch.setattr(panel_module, "NOTICE_LIFETIME_MS", 30)

    panel.notify("short lived")

    qtbot.waitUntil(lambda: find_items(panel.notices_window, "notice") == [], timeout=2000)
    qtbot.waitUntil(lambda: not panel.notices_window.isVisible(), timeout=2000)


def test_a_notice_leaves_the_input_window_unfocused(qtbot, panel):
    panel.notify("progress")
    qtbot.wait(50)

    assert not panel.input_window.isActive()
    assert panel.notices_window.flags() & Qt.WindowType.WindowDoesNotAcceptFocus


def test_clicks_on_the_notices_window_are_not_handled(qtbot, panel):
    submitted = collect(panel.submitted)
    panel.notify("progress")

    qtbot.mouseClick(panel.notices_window, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))

    assert submitted == []


def test_importing_the_panel_loads_no_mac_framework():
    program = (
        "import sys\n"
        "import open_skydive.panel.panel\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'AppKit', 'Foundation', 'objc', 'Quartz'})\n"
        "assert not bad, bad\n"
    )

    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_a_missing_qml_file_fails_loudly(qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(panel_module, "QML_DIRECTORY", tmp_path)

    with pytest.raises(RuntimeError, match="Input.qml"):
        Panel()


def test_close_can_run_twice_and_stops_pending_notice_timers(qtbot, qapp, monkeypatch):
    monkeypatch.setattr(panel_module, "NOTICE_LIFETIME_MS", 10)
    closed = Panel()
    closed.show()
    closed.notify("pending")

    closed.close()
    closed.close()
    qtbot.wait(50)

    assert closed.findChildren(QObject) == []


def test_an_unclosed_panel_can_be_collected(qapp):
    abandoned = Panel()
    abandoned.show()
    abandoned.notify("left open")

    del abandoned
    gc.collect()
    qapp.processEvents()


def test_the_qml_engine_is_destroyed_after_both_windows(panel):
    children = panel.children()

    engine_position = next(i for i, child in enumerate(children) if isinstance(child, QQmlEngine))

    assert children.index(panel.input_window) < engine_position
    assert children.index(panel.notices_window) < engine_position

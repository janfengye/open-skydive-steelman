import logging
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

import AppKit as _AppKit
import Quartz as _Quartz
from dexter_adapter_mac import MacAdapter
from dexter_client import ensure_permissions
from pynput import keyboard
from PySide6.QtCore import QCoreApplication, QObject, QThread, Signal, Slot
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtQuick import QQuickWindow

from open_skydive.adapters.panel_mouse import PanelMouse

AppKit: Any = _AppKit
Quartz: Any = _Quartz

logger = logging.getLogger(__name__)

FOCUS_WAIT_S = 2.0
FOCUS_POLL_S = 0.02
STOP_WINDOW_S = 1.0
INPUT_MONITORING = "Input Monitoring"
MONITORING_TEXT = (
    "Input Monitoring is missing, so the shortcut and the double Escape cannot work. "
    "Turn it on for this program in System Settings, Privacy and Security, "
    "then start the app again."
)
LISTENER_SETTLE_S = 0.2

PynputKey = keyboard.Key | keyboard.KeyCode | None
ListenerFactory = Callable[..., Any]
PanelMouseFactory = Callable[[QQuickWindow, int], Any]


MICROPHONE_REASON = "OpenSkydive listens to your voice to hear the task you ask it to do."


def name_process(name: str) -> None:
    info = AppKit.NSBundle.mainBundle().infoDictionary()
    info["CFBundleName"] = name
    info["NSMicrophoneUsageDescription"] = MICROPHONE_REASON
    AppKit.NSProcessInfo.processInfo().setProcessName_(name)


class FocusError(RuntimeError):
    pass


class InputMonitoringMissing(RuntimeError):
    pass


class InputMonitoring(Protocol):
    def granted(self) -> bool: ...

    def request(self) -> None: ...


class QuartzInputMonitoring:
    def granted(self) -> bool:
        return bool(Quartz.CGPreflightListenEventAccess())

    def request(self) -> None:
        Quartz.CGRequestListenEventAccess()


class Workspace(Protocol):
    def frontmost(self) -> Any: ...

    def activate(self, application: Any) -> bool: ...

    def observe_activations(self, callback: Callable[[Any], None]) -> Any: ...

    def stop_observing(self, token: Any) -> None: ...


class AppKitWorkspace:
    def frontmost(self) -> Any:
        return AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()

    def activate(self, application: Any) -> bool:
        return bool(application.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps))

    def observe_activations(self, callback: Callable[[Any], None]) -> Any:
        def received(notification: Any) -> None:
            callback(notification.userInfo()[AppKit.NSWorkspaceApplicationKey])

        return (
            AppKit.NSWorkspace.sharedWorkspace()
            .notificationCenter()
            .addObserverForName_object_queue_usingBlock_(
                AppKit.NSWorkspaceDidActivateApplicationNotification, None, None, received
            )
        )

    def stop_observing(self, token: Any) -> None:
        AppKit.NSWorkspace.sharedWorkspace().notificationCenter().removeObserver_(token)


class MainThreadCalls(QObject):
    requested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.requested.connect(self.run)
        self.closed = False

    def post(self, call: Callable[[], None]) -> None:
        self.requested.emit(call)

    @Slot(object)
    def run(self, call: Callable[[], None]) -> None:
        if not self.closed:
            call()


def parse_shortcut(shortcut: str) -> Any:
    name = shortcut.removeprefix("<").removesuffix(">")
    if name not in keyboard.Key.__members__:
        raise ValueError(
            f"The shortcut {shortcut!r} is not a pynput key name. Use a name such as alt_r."
        )
    return keyboard.Key[name].value


def raw_key(key: PynputKey) -> Any:
    return key.value if isinstance(key, keyboard.Key) else key


class ShortcutTap:
    def __init__(self, shortcut_key: Any, tapped: Callable[[], None]) -> None:
        self.shortcut_key = shortcut_key
        self.tapped = tapped
        self.armed = False

    def press(self, key: PynputKey) -> None:
        self.armed = raw_key(key) == self.shortcut_key

    def release(self, key: PynputKey) -> None:
        if raw_key(key) != self.shortcut_key:
            return
        armed, self.armed = self.armed, False
        if armed:
            self.tapped()


class EscapePair:
    def __init__(self, clock: Callable[[], float], fired: Callable[[], None]) -> None:
        self.clock = clock
        self.fired = fired
        self.down = False
        self.first_press_at: float | None = None

    def press(self, key: PynputKey) -> None:
        if key != keyboard.Key.esc or self.down:
            return
        self.down = True
        now = self.clock()
        if self.first_press_at is not None and now - self.first_press_at <= STOP_WINDOW_S:
            self.first_press_at = None
            self.fired()
        else:
            self.first_press_at = now

    def release(self, key: PynputKey) -> None:
        if key == keyboard.Key.esc:
            self.down = False


class Mac:
    def __init__(
        self,
        *,
        adapter: MacAdapter | None = None,
        listener_factory: ListenerFactory = keyboard.Listener,
        clock: Callable[[], float] = time.monotonic,
        workspace: Workspace | None = None,
        input_monitoring: InputMonitoring | None = None,
        own_pid: int | None = None,
        panel_mouse_factory: PanelMouseFactory = PanelMouse,
    ) -> None:
        self.own_pid = os.getpid() if own_pid is None else own_pid
        self.adapter = MacAdapter(hidden_app_pid=self.own_pid) if adapter is None else adapter
        self.listener_factory = listener_factory
        self.clock = clock
        self.workspace = AppKitWorkspace() if workspace is None else workspace
        self.input_monitoring = (
            QuartzInputMonitoring() if input_monitoring is None else input_monitoring
        )
        self.panel_mouse_factory = panel_mouse_factory
        self.panel_mouse: Any = None
        self.activation_observer: Any = None
        self.target: Any = None
        self.listener: Any = None
        self.calls: MainThreadCalls | None = None
        self.started = False
        self.closed = False

    def start(
        self,
        shortcut: str,
        toggle: Callable[[], None],
        stop: Callable[[], None],
        panel: QQuickWindow,
        panel_mouse_failed: Callable[[str], None],
    ) -> None:
        if self.closed:
            raise RuntimeError("The Mac integration is closed.")
        if self.started:
            raise RuntimeError("The Mac integration already started.")
        shortcut_key = parse_shortcut(shortcut)
        with self.adapter.permissions() as permissions:
            ensure_permissions(permissions)
        self.require_input_monitoring()
        self.started = True
        self.remember_target()
        self.activation_observer = self.workspace.observe_activations(self.note_activation)
        calls = MainThreadCalls()
        self.calls = calls
        tap = ShortcutTap(shortcut_key, lambda: self.post_logged("shortcut tap", calls, toggle))
        escapes = EscapePair(self.clock, lambda: self.post_logged("double escape", calls, stop))
        self.listener = self.listener_factory(
            on_press=lambda key: self.route_press(key, tap, escapes),
            on_release=lambda key: self.route_release(key, tap, escapes),
        )
        self.listener.start()
        self.require_listening()
        self.panel_mouse = self.panel_mouse_factory(panel, self.own_pid)
        self.panel_mouse.failed.connect(panel_mouse_failed)
        self.panel_mouse.start()

    def place(self, panel: QWindow, notices: QWindow) -> None:
        area = QGuiApplication.primaryScreen().availableGeometry()
        panel.setPosition(area.x() + (area.width() - panel.width()) // 2, area.y())
        notices.setPosition(area.x() + area.width() - notices.width(), area.y())

    def restore_focus(self) -> None:
        if not QThread.isMainThread():
            raise RuntimeError("AppKit calls run on the main thread.")
        if self.target is None:
            self.remember_target()
        if self.target is None:
            raise FocusError("No application was in front before the panel was used.")
        if not self.workspace.activate(self.target):
            raise FocusError("The application that was in front did not come forward.")
        self.require_in_front(self.target)
        logger.info("focus restored to pid %d", self.target.processIdentifier())

    def require_in_front(self, application: Any) -> None:
        deadline = time.monotonic() + FOCUS_WAIT_S
        while True:
            front = self.workspace.frontmost()
            if front is not None and front.processIdentifier() == application.processIdentifier():
                return
            if time.monotonic() >= deadline:
                raise FocusError(
                    f"The application with pid {application.processIdentifier()} did not "
                    "reach the front, so typing would go to another application."
                )
            QCoreApplication.processEvents()
            time.sleep(FOCUS_POLL_S)

    def cursor(self) -> tuple[float, float]:
        if not QThread.isMainThread():
            raise RuntimeError("AppKit calls run on the main thread.")
        location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return location.x, location.y

    def close(self) -> None:
        self.closed = True
        if self.calls is not None:
            self.calls.closed = True
        if self.activation_observer is not None:
            self.workspace.stop_observing(self.activation_observer)
            self.activation_observer = None
        if self.listener is not None:
            self.listener.stop()
            self.listener = None
        if self.panel_mouse is not None:
            self.panel_mouse.close()
            self.panel_mouse = None

    def request_permissions(self) -> list[str]:
        with self.adapter.permissions() as permissions:
            missing = list(permissions.missing())
            for permission in missing:
                permissions.request(permission)
        names = [permission.value for permission in missing]
        if not self.input_monitoring.granted():
            self.input_monitoring.request()
            names.append(INPUT_MONITORING)
        return names

    def require_input_monitoring(self) -> None:
        if self.input_monitoring.granted():
            return
        self.input_monitoring.request()
        raise InputMonitoringMissing(MONITORING_TEXT)

    def require_listening(self) -> None:
        self.listener.wait()
        self.listener.join(LISTENER_SETTLE_S)
        if not self.listener.is_alive():
            self.close()
            raise InputMonitoringMissing(MONITORING_TEXT)

    def note_activation(self, application: Any) -> None:
        if application.processIdentifier() != self.own_pid:
            self.target = application
            logger.info("target is now pid %d", application.processIdentifier())

    def route_press(self, key: PynputKey, tap: ShortcutTap, escapes: EscapePair) -> None:
        tap.press(key)
        escapes.press(key)

    def route_release(self, key: PynputKey, tap: ShortcutTap, escapes: EscapePair) -> None:
        tap.release(key)
        escapes.release(key)

    def post_logged(self, name: str, calls: MainThreadCalls, callback: Callable[[], None]) -> None:
        logger.info("%s received", name)
        self.post(calls, callback)

    def post(self, calls: MainThreadCalls, callback: Callable[[], None]) -> None:
        def run() -> None:
            self.remember_target()
            callback()

        calls.post(run)

    def remember_target(self) -> None:
        front = self.workspace.frontmost()
        if front is not None and front.processIdentifier() != self.own_pid:
            self.target = front
            logger.info("target is now pid %d", front.processIdentifier())

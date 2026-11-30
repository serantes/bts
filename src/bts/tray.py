"""System tray icon that controls a running BTS daemon.

The icon runs in its own process (``python -m bts.tray``) and talks to the
daemon through the same Unix socket as ``bts daemon ...``, so a problem in
the graphical session never affects the daemon, and the daemon never loads
Qt. The daemon starts it with ``bts daemon start --tray`` and stops it when
it shuts down; ``bts daemon tray`` shows it for a daemon that is already
running. The icon also quits on its own when the daemon disappears.

While the icon is shown, the daemon ignores its inactivity timeout; the
countdown starts when the icon is hidden or closed.

The menu offers every daemon command: pause, resume, stop, next, the task
queue (move up, move down, move to a position, delete), status and
shutdown. A left click on the icon pauses or resumes the processing.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import signal
import sys
from functools import partial

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRunnable,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QIcon,
    QPainter,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QMenu,
    QMessageBox,
    QSystemTrayIcon,
)

from bts.client import attach_tray, daemon_query
from bts.daemon import _STATE_DIR, LOG_PATH

logger = logging.getLogger(__name__)

#: Milliseconds between two status queries.
POLL_INTERVAL_MS = 1500

#: Consecutive failed queries after which the daemon is considered gone.
MAX_MISSED_POLLS = 3

#: Seconds to wait for an answer from the daemon.
QUERY_TIMEOUT = 3.0

#: Lock that keeps a single tray icon per user session.
TRAY_LOCK_PATH = _STATE_DIR / "tray.lock"

_STATE_COLORS = {
    "idle": QColor("#5c7cfa"),
    "processing": QColor("#2f9e44"),
    "paused": QColor("#f08c00"),
    "unknown": QColor("#868e96"),
}

_STATE_THEME_ICONS = {
    "idle": "audio-volume-high",
    "processing": "media-playback-start",
    "paused": "media-playback-pause",
    "unknown": "audio-volume-muted",
}


def _drawn_icon(state: str) -> QIcon:
    """Draw a state icon, used when the icon theme lacks one."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QColor(0, 0, 0, 0))
        painter.setBrush(_STATE_COLORS.get(state, _STATE_COLORS["unknown"]))
        painter.drawEllipse(2, 2, size - 4, size - 4)
        painter.setBrush(QColor("white"))
        if state == "paused":
            painter.drawRect(20, 18, 9, 28)
            painter.drawRect(35, 18, 9, 28)
        elif state == "processing":
            painter.drawPolygon(
                QPolygonF([QPointF(24, 16), QPointF(24, 48), QPointF(48, 32)])
            )
        else:
            painter.drawEllipse(24, 24, 16, 16)
    finally:
        painter.end()
    return QIcon(pixmap)


def state_icon(state: str) -> QIcon:
    """Return the tray icon for a daemon state."""
    return QIcon.fromTheme(
        _STATE_THEME_ICONS.get(state, _STATE_THEME_ICONS["unknown"]),
        _drawn_icon(state),
    )


class _QuerySignals(QObject):
    """Signals of a :class:`_Query`.

    Signals:
        finished(str, object): The action and the daemon's final response
            (a dict), or None if the daemon could not be reached.
        snapshot(object): A ``{"status": dict, "list": dict}`` mapping, or
            None if the daemon could not be reached.
    """

    finished = Signal(str, object)
    snapshot = Signal(object)


class _Query(QRunnable):
    """Send one request (or a status snapshot) to the daemon off-thread."""

    def __init__(
        self, action: str | None, parameters: dict | None = None
    ) -> None:
        super().__init__()
        self.signals = _QuerySignals()
        self._action = action
        self._parameters = parameters or {}

    def run(self) -> None:
        result = None
        try:
            if self._action is None:
                status = daemon_query("status", timeout=QUERY_TIMEOUT)
                tasks = (
                    daemon_query("list", timeout=QUERY_TIMEOUT)
                    if status is not None else None
                )
                if status is not None:
                    result = {"status": status, "list": tasks or {}}
            else:
                result = daemon_query(
                    self._action, timeout=QUERY_TIMEOUT, **self._parameters
                )
        except Exception:  # noqa: BLE001 - never kill the pool thread
            logger.exception("Daemon query failed")
        try:
            if self._action is None:
                self.signals.snapshot.emit(result)
            else:
                self.signals.finished.emit(self._action, result)
        except RuntimeError:
            # The application is shutting down and the receiver is gone.
            pass


class DaemonTray(QObject):
    """Tray icon and menu bound to the BTS daemon."""

    def __init__(self, parent: QObject | None = None) -> None:
        """Create the icon, its menu and the status polling timer."""
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        self._queries: set[_Query] = set()
        self._poll_in_flight = False
        self._missed_polls = 0
        self._state = "unknown"
        self._tasks: list[dict] = []
        self._status_message = "Connecting to the BTS daemon…"
        self._keepalive = None
        self._quitting = False

        self._tray = QSystemTrayIcon(state_icon("unknown"), self)
        self._tray.setToolTip("BTS daemon")
        self._tray.activated.connect(self.on_tray_activated)

        self._menu = QMenu()
        self._build_menu()
        self._tray.setContextMenu(self._menu)

        self._timer = QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS)
        self._timer.timeout.connect(self.poll)

    # ------------------------------------------------------------------
    # Menu
    # ------------------------------------------------------------------

    def _action(
        self, text: str, icon: str, slot, menu: QMenu | None = None
    ) -> QAction:
        action = QAction(QIcon.fromTheme(icon), text, self)
        action.triggered.connect(slot)
        (menu or self._menu).addAction(action)
        return action

    def _build_menu(self) -> None:
        self._status_action = QAction(self._status_message, self)
        self._status_action.setEnabled(False)
        self._menu.addAction(self._status_action)
        self._menu.addSeparator()

        self._pause_action = self._action(
            "Pause", "media-playback-pause", partial(self.send, "pause")
        )
        self._resume_action = self._action(
            "Resume", "media-playback-start", partial(self.send, "resume")
        )
        self._stop_action = self._action(
            "Stop current task", "media-playback-stop",
            partial(self.send, "stop"),
        )
        self._next_action = self._action(
            "Next task", "media-skip-forward", partial(self.send, "next")
        )
        self._menu.addSeparator()

        self._queue_menu = self._menu.addMenu(
            QIcon.fromTheme("view-list-details"), "Task queue"
        )
        self._queue_menu.aboutToShow.connect(self.on_queue_menu_about_to_show)
        self._action(
            "Status…", "dialog-information", self.on_show_status_triggered
        )
        self._action("Open log", "text-x-log", self.on_open_log_triggered)
        self._menu.addSeparator()

        self._action("Hide icon", "window-close", self.on_hide_triggered)
        self._action(
            "Shut down daemon…", "system-shutdown",
            self.on_shutdown_triggered,
        )
        self._update_actions()

    def _update_actions(self) -> None:
        connected = self._state != "unknown"
        active = any(task["state"] == "running" for task in self._tasks)
        queued = any(task["state"] == "pending" for task in self._tasks)
        self._pause_action.setEnabled(connected and self._state != "paused")
        self._resume_action.setEnabled(self._state == "paused")
        self._stop_action.setEnabled(active)
        self._next_action.setEnabled(active or queued)
        self._queue_menu.setTitle(
            f"Task queue ({len(self._tasks)})" if self._tasks
            else "Task queue"
        )

    @Slot()
    def on_queue_menu_about_to_show(self) -> None:
        """Rebuild the queue submenu from the latest snapshot."""
        menu = self._queue_menu
        menu.clear()
        if not self._tasks:
            empty = menu.addAction("The queue is empty.")
            empty.setEnabled(False)
            return
        pending = [t for t in self._tasks if t["state"] == "pending"]
        first_pending = pending[0]["position"] if pending else 0
        last_position = self._tasks[-1]["position"]
        for task in self._tasks:
            label = f"{task['position']}. {task['description']}"
            if task["state"] == "running":
                item = menu.addAction(
                    QIcon.fromTheme("media-playback-start"), label
                )
                item.setEnabled(False)
                continue
            number = task["position"]
            submenu = menu.addMenu(label)
            up = self._action(
                "Move up", "go-up",
                partial(self.send, "up", number=number), submenu,
            )
            up.setEnabled(number > first_pending)
            down = self._action(
                "Move down", "go-down",
                partial(self.send, "down", number=number), submenu,
            )
            down.setEnabled(number < last_position)
            top = self._action(
                "Move to front", "go-top",
                partial(
                    self.send, "move", **{"from": number, "to": first_pending}
                ),
                submenu,
            )
            top.setEnabled(number > first_pending)
            self._action(
                "Move to position…", "transform-move",
                partial(self.on_move_triggered, number), submenu,
            )
            submenu.addSeparator()
            self._action(
                "Delete", "edit-delete",
                partial(self.send, "delete", number=number), submenu,
            )

    # ------------------------------------------------------------------
    # Daemon communication
    # ------------------------------------------------------------------

    def _start(self, query: _Query) -> None:
        if self._quitting:
            # A signal handler may call quit() at the start of a slot that
            # then tries to start a query: never outlive the event loop.
            return
        # Keep a reference until the query reports back, so that its
        # signals object is not garbage-collected while the thread runs.
        self._queries.add(query)
        query.setAutoDelete(False)
        self._pool.start(query)

    def _forget(self) -> None:
        sender = self.sender()
        self._queries = {q for q in self._queries if q.signals is not sender}

    def start(self) -> None:
        """Show the icon, keep the daemon alive and start polling it."""
        # A quick local connection, made once before the event loop runs.
        self._keepalive = attach_tray(QUERY_TIMEOUT)
        if self._keepalive is None:
            logger.warning("Cannot register the tray icon with the daemon.")
        self._tray.show()
        self._timer.start()
        self.poll()

    @Slot()
    def poll(self) -> None:
        """Ask the daemon for its status and task list."""
        if self._poll_in_flight or self._quitting:
            return
        self._poll_in_flight = True
        query = _Query(None)
        query.signals.snapshot.connect(self.on_snapshot)
        self._start(query)

    def send(self, action: str, **parameters) -> None:
        """Send a control *action* to the daemon in the background."""
        query = _Query(action, parameters)
        query.signals.finished.connect(self.on_command_finished)
        self._start(query)

    @Slot(object)
    def on_snapshot(self, snapshot: dict | None) -> None:
        """Update the icon, tooltip and menu from a status snapshot."""
        self._forget()
        self._poll_in_flight = False
        if snapshot is None:
            self._missed_polls += 1
            if self._missed_polls >= MAX_MISSED_POLLS:
                logger.info("The BTS daemon is gone; closing the tray icon.")
                self.quit()
                return
            self._set_state("unknown", "The BTS daemon is not responding.")
            return
        self._missed_polls = 0
        status = snapshot["status"]
        self._tasks = list(snapshot["list"].get("tasks") or [])
        state = status.get("state") or "idle"
        message = status.get("message") or f"BTS daemon {state}"
        self._set_state(state, message, status)

    def _set_state(
        self, state: str, message: str, status: dict | None = None
    ) -> None:
        if state != self._state:
            self._tray.setIcon(state_icon(state))
        self._state = state
        self._status_message = message
        self._status_action.setText(_elide(message, 70))
        tooltip = [f"BTS daemon: {state}"]
        if status and status.get("active"):
            tooltip.append(f"Now: {_elide(status['active'], 60)}")
        if status and status.get("queued"):
            tooltip.append(f"Queued tasks: {status['queued']}")
        self._tray.setToolTip("\n".join(tooltip))
        self._update_actions()

    @Slot(str, object)
    def on_command_finished(self, action: str, response: dict | None) -> None:
        """Report the result of a command and refresh the status."""
        self._forget()
        if response is None:
            self._notify(
                "No answer from the BTS daemon.", QSystemTrayIcon.Warning
            )
        else:
            message = str(response.get("message") or "Done.")
            failed = response.get("status") == "error"
            if failed or action not in {"pause", "resume"}:
                self._notify(
                    message,
                    QSystemTrayIcon.Warning if failed
                    else QSystemTrayIcon.Information,
                )
        if action == "shutdown":
            QTimer.singleShot(500, self.quit)
            return
        self.poll()

    def _notify(self, message: str, icon) -> None:
        self._tray.showMessage("BTS daemon", message, icon, 4000)

    # ------------------------------------------------------------------
    # User actions
    # ------------------------------------------------------------------

    @Slot(QSystemTrayIcon.ActivationReason)
    def on_tray_activated(self, reason) -> None:
        """Toggle pause on a left click; a middle click skips the task."""
        if reason == QSystemTrayIcon.Trigger:
            if self._state == "paused":
                self.send("resume")
            elif self._state in {"idle", "processing"}:
                self.send("pause")
        elif reason == QSystemTrayIcon.MiddleClick:
            self.send("next")

    def on_move_triggered(self, number: int) -> None:
        """Ask for the new position of a pending task and move it."""
        last = self._tasks[-1]["position"] if self._tasks else number
        position, accepted = QInputDialog.getInt(
            None, "Move task", f"New position for task {number}:",
            number, 1, max(last, 1),
        )
        if accepted and position != number:
            self.send("move", **{"from": number, "to": position})

    @Slot()
    def on_show_status_triggered(self) -> None:
        """Show the status and the task queue in a dialog."""
        lines = [self._status_message, ""]
        if self._tasks:
            lines.append("Task queue:")
            lines.extend(
                f"  {t['position']}. [{t['state']}] {t['description']}"
                for t in self._tasks
            )
        else:
            lines.append("The queue is empty.")
        QMessageBox.information(None, "BTS daemon", "\n".join(lines))

    @Slot()
    def on_open_log_triggered(self) -> None:
        """Open the daemon log with the desktop's default application."""
        if not LOG_PATH.exists():
            self._notify(
                "There is no daemon log yet.", QSystemTrayIcon.Warning
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_PATH)))

    @Slot()
    def on_hide_triggered(self) -> None:
        """Close the icon; the daemon keeps running until its timeout."""
        self.quit()

    @Slot()
    def on_shutdown_triggered(self) -> None:
        """Ask for confirmation and shut the daemon down."""
        busy = bool(self._tasks)
        text = "Shut down the BTS daemon?"
        if busy:
            text += (
                f"\n\n{len(self._tasks)} task(s) in the queue will be "
                "cancelled."
            )
        answer = QMessageBox.question(
            None, "BTS daemon", text,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.send("shutdown")

    def quit(self) -> None:
        """Stop polling, hide the icon and leave the event loop."""
        self._quitting = True
        self._timer.stop()
        self._tray.hide()
        if self._keepalive is not None:
            with contextlib.suppress(OSError):
                self._keepalive.close()
            self._keepalive = None
        self._pool.waitForDone(int(QUERY_TIMEOUT * 1000) + 500)
        QApplication.quit()


def _elide(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _acquire_single_instance_lock():
    """Return an open lock file, or None if another icon is running."""
    _STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_file = TRAY_LOCK_PATH.open("a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    return lock_file


def main(argv: list[str] | None = None) -> int:
    """Run the tray icon until the daemon stops or the icon is closed."""
    logging.basicConfig(
        level=logging.INFO, format="[BTS tray] %(message)s", stream=sys.stderr
    )
    lock_file = _acquire_single_instance_lock()
    if lock_file is None:
        logger.info("The tray icon is already shown.")
        return 0
    try:
        app = QApplication(sys.argv if argv is None else argv)
        app.setApplicationName("bts")
        app.setApplicationDisplayName("BTS - Book To Speech")
        app.setQuitOnLastWindowClosed(False)
        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.error("No system tray is available in this session.")
            return 1

        # Qt's event loop does not run Python signal handlers by itself;
        # the polling timer gives the interpreter a chance to run them.
        tray = DaemonTray()
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: tray.quit())
        tray.start()
        logger.info("Tray icon shown.")
        status = app.exec()
        tray.quit()  # Idempotent; waits for queries still in flight.
        logger.info("Tray icon closed.")
        return status
    finally:
        with contextlib.suppress(OSError):
            lock_file.close()


if __name__ == "__main__":
    sys.exit(main())

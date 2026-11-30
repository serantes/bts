"""Tray icon logic, run headless (``QT_QPA_PLATFORM=offscreen``)."""

import os

import pytest

pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from bts import tray  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def icon(app, monkeypatch):
    sent = []
    widget = tray.DaemonTray()
    monkeypatch.setattr(
        widget, "send", lambda action, **params: sent.append((action, params))
    )
    widget.sent = sent
    yield widget
    widget._timer.stop()


def snapshot(state, tasks, active=None):
    return {
        "status": {
            "state": state,
            "message": f"BTS daemon {state} (PID 1)",
            "active": active,
            "queued": sum(t["state"] == "pending" for t in tasks),
        },
        "list": {"tasks": tasks},
    }


TASKS = [
    {"position": 1, "state": "running", "description": "play: hola"},
    {"position": 2, "state": "pending", "description": "save: a.mp3"},
    {"position": 3, "state": "pending", "description": "epub: b.epub"},
]


def test_snapshot_updates_actions_and_tooltip(icon):
    icon.on_snapshot(snapshot("processing", TASKS, active="play: hola"))
    assert icon._pause_action.isEnabled()
    assert not icon._resume_action.isEnabled()
    assert icon._stop_action.isEnabled()
    assert icon._next_action.isEnabled()
    assert "Now: play: hola" in icon._tray.toolTip()
    assert icon._queue_menu.title() == "Task queue (3)"

    icon.on_snapshot(snapshot("paused", []))
    assert icon._resume_action.isEnabled()
    assert not icon._pause_action.isEnabled()
    assert not icon._stop_action.isEnabled()


def test_queue_menu_offers_reordering_for_pending_tasks(icon):
    icon.on_snapshot(snapshot("processing", TASKS))
    icon.on_queue_menu_about_to_show()
    entries = icon._queue_menu.actions()
    assert [a.text() for a in entries] == [
        "1. play: hola", "2. save: a.mp3", "3. epub: b.epub",
    ]
    assert not entries[0].isEnabled()  # The running task cannot be moved.

    last = {a.text(): a for a in entries[2].menu().actions()}
    assert not last["Move down"].isEnabled()
    last["Move to front"].trigger()
    last["Delete"].trigger()
    assert icon.sent == [
        ("move", {"from": 3, "to": 2}),
        ("delete", {"number": 3}),
    ]


def test_left_click_toggles_pause(icon):
    icon.on_snapshot(snapshot("processing", TASKS))
    icon.on_tray_activated(tray.QSystemTrayIcon.Trigger)
    icon.on_snapshot(snapshot("paused", TASKS))
    icon.on_tray_activated(tray.QSystemTrayIcon.Trigger)
    assert icon.sent == [("pause", {}), ("resume", {})]


def test_icon_quits_after_the_daemon_disappears(icon, monkeypatch):
    quits = []
    monkeypatch.setattr(icon, "quit", lambda: quits.append(True))
    for _ in range(tray.MAX_MISSED_POLLS - 1):
        icon.on_snapshot(None)
    assert not quits
    assert not icon._pause_action.isEnabled()
    icon.on_snapshot(None)
    assert quits == [True]


def test_state_icons_are_never_null(app):
    for state in ("idle", "processing", "paused", "unknown"):
        assert not tray.state_icon(state).isNull()


def test_hiding_the_icon_releases_the_daemon(icon, monkeypatch):
    import socket

    keepalive, peer = socket.socketpair()
    icon._keepalive = keepalive
    monkeypatch.setattr(tray.QApplication, "quit", lambda: None)
    icon.on_hide_triggered()
    try:
        assert icon._keepalive is None
        assert peer.recv(1) == b""  # The daemon sees the connection close.
    finally:
        peer.close()


def test_no_query_starts_after_quit(icon, monkeypatch):
    monkeypatch.setattr(tray.QApplication, "quit", lambda: None)
    icon.quit()
    icon.poll()
    assert not icon._queries
    assert not icon._poll_in_flight

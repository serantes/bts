"""Tests for responsive daemon control and queued requests."""

import json
import socket
import threading
import time
from contextlib import nullcontext

import pytest

from bts import cli
from bts.daemon import BTSDaemon
from bts.settings import current_settings


def dispatch(daemon, request):
    server, client = socket.socketpair()
    try:
        owns_connection = daemon._dispatch(request, server)
        reader = client.makefile("r")
        try:
            response = json.loads(reader.readline())
        finally:
            reader.close()
        return owns_connection, response, server, client
    except Exception:
        server.close()
        client.close()
        raise


def enqueue(daemon, *requests):
    pairs = []
    with daemon._queue_condition:
        for request in requests:
            server, client = socket.socketpair()
            daemon._work_queue.append((request, server))
            pairs.append((server, client))
    return pairs


def task_texts(daemon):
    return [request["text"] for request, _ in daemon._work_queue]


def test_build_lexicon_uses_default_dictionary(tmp_path, monkeypatch):
    from bts import daemon as daemon_module

    dictionary = tmp_path / "default.dict"
    dictionary.write_text("hola|adios\n", encoding="utf-8")
    monkeypatch.setattr(
        daemon_module, "DEFAULT_DICTIONARY_PATH", dictionary
    )

    lexicon = BTSDaemon()._build_lexicon({"dictionary": None})
    assert lexicon.apply("hola") == "adios"


def test_build_lexicon_disabled_ignores_default_dictionary(
    tmp_path, monkeypatch
):
    from bts import daemon as daemon_module

    dictionary = tmp_path / "default.dict"
    dictionary.write_text("hola|adios\n", encoding="utf-8")
    monkeypatch.setattr(
        daemon_module, "DEFAULT_DICTIONARY_PATH", dictionary
    )

    lexicon = BTSDaemon()._build_lexicon(
        {"dictionary": None, "dictionary_disabled": True}
    )
    assert lexicon.apply("hola") == "hola"


def run_command(daemon, request):
    owns_connection, response, server, client = dispatch(daemon, request)
    server.close()
    client.close()
    assert not owns_connection
    return response


def test_status_responds_while_a_request_is_active():
    daemon = BTSDaemon()
    daemon._active_action = "play"

    owns_connection, response, server, client = dispatch(
        daemon, {"action": "status"}
    )
    try:
        assert not owns_connection
        assert response["status"] == "ok"
        assert "processing" in response["message"]
        assert "current request: play" in response["message"]
    finally:
        server.close()
        client.close()


def test_synthesis_requests_are_queued():
    daemon = BTSDaemon()
    owns_connection, response, server, client = dispatch(
        daemon, {"action": "play", "text": "hola"}
    )
    try:
        assert owns_connection
        assert response["status"] == "progress"
        assert "queued" in response["message"]
        assert len(daemon._work_queue) == 1
    finally:
        server.close()
        client.close()


def test_play_handler_resolves_auto_device(monkeypatch):
    from contextlib import nullcontext

    import bts.device
    import bts.synthesis

    daemon = BTSDaemon()
    captured = {}

    def resolve_device(requested):
        captured["requested_device"] = requested
        return "cpu"

    def synthesize(text, **kwargs):
        captured["text"] = text
        captured.update(kwargs)

    monkeypatch.setattr(bts.device, "resolve_device", resolve_device)
    monkeypatch.setattr(bts.synthesis, "synthesize_and_play", synthesize)
    monkeypatch.setattr(daemon, "_capture_stdout", lambda conn: nullcontext())

    server, client = socket.socketpair()
    try:
        daemon._handle_play({"text": "hola"}, server)
        response = json.loads(client.recv(4096))
        assert response["status"] == "ok"
        assert captured["requested_device"] == "auto"
        assert captured["device"] == "cpu"
    finally:
        server.close()
        client.close()


def test_worker_applies_and_resets_settings_per_request(monkeypatch):
    daemon = BTSDaemon()
    daemon._running = True
    seen = []
    done = threading.Event()
    pairs = enqueue(
        daemon,
        {"action": "play", "text": "first", "settings": {
            "repo_id": "custom/model", "title_speed": 0.4,
        }},
        {"action": "play", "text": "second"},
    )

    def handle(request, conn):
        settings = current_settings()
        seen.append((settings.repo_id, settings.title_speed))
        if len(seen) == 2:
            done.set()

    monkeypatch.setattr(daemon, "_handle_play", handle)
    monkeypatch.setattr(daemon, "_capture_stdout", lambda conn: nullcontext())
    worker = threading.Thread(target=daemon._work_loop)
    worker.start()
    try:
        assert done.wait(timeout=3)
        assert seen == [
            ("custom/model", 0.4), ("hexgrad/Kokoro-82M", 0.8),
        ]
    finally:
        with daemon._queue_condition:
            daemon._running = False
            daemon._queue_condition.notify_all()
        worker.join(timeout=3)
        for server, client in pairs:
            server.close()
            client.close()
    assert not worker.is_alive()


def test_play_and_resume_only_resume_a_paused_conversion():
    daemon = BTSDaemon()
    _, started, server, client = dispatch(daemon, {"action": "start"})
    assert started["message"] == "Daemon is already running."
    server.close()
    client.close()

    _, ignored, server, client = dispatch(daemon, {"action": "play"})
    assert ignored["message"] == "No paused processing to resume."
    server.close()
    client.close()

    _, paused, server, client = dispatch(daemon, {"action": "pause"})
    assert paused["message"] == "Processing paused."
    server.close()
    client.close()

    _, resumed, server, client = dispatch(daemon, {"action": "resume"})
    try:
        assert resumed["message"] == "Processing resumed."
        assert daemon._resume_event.is_set()
    finally:
        server.close()
        client.close()

    _, paused, server, client = dispatch(daemon, {"action": "pause"})
    assert paused["message"] == "Processing paused."
    server.close()
    client.close()

    _, played, server, client = dispatch(daemon, {"action": "play"})
    try:
        assert played["message"] == "Processing resumed."
        assert daemon._resume_event.is_set()
    finally:
        server.close()
        client.close()


def test_stop_cancels_the_active_request():
    daemon = BTSDaemon()
    daemon._active_action = "save"
    _, response, server, client = dispatch(daemon, {"action": "stop"})
    try:
        assert response["message"] == "Stopping current request."
        assert daemon._cancel_current.is_set()
    finally:
        server.close()
        client.close()


def test_next_skips_active_task_and_resumes_queue():
    daemon = BTSDaemon()
    daemon._active_action = "play"
    daemon._active_request = {"action": "play", "text": "running"}
    daemon._paused = True
    daemon._resume_event.clear()
    pairs = enqueue(daemon, {"action": "play", "text": "next"})

    try:
        _, response, server, client = dispatch(daemon, {"action": "next"})
        try:
            assert response["message"] == (
                "Current task skipped; moving to the next task."
            )
            assert daemon._cancel_current.is_set()
            assert not daemon._paused
            assert daemon._resume_event.is_set()
            assert task_texts(daemon) == ["next"]
        finally:
            server.close()
            client.close()
    finally:
        for server, client in pairs:
            server.close()
            client.close()


def test_list_includes_active_and_pending_tasks():
    daemon = BTSDaemon()
    daemon._active_action = "play"
    daemon._active_request = {"action": "play", "text": "speaking"}
    pairs = enqueue(
        daemon,
        {"action": "play", "text": "first"},
        {"action": "play", "text": "second"},
    )
    _, response, server, client = dispatch(daemon, {"action": "list"})
    try:
        assert response["status"] == "ok"
        assert "1. [running] play: speaking" in response["message"]
        assert "2. [pending] play: first" in response["message"]
        assert "3. [pending] play: second" in response["message"]
    finally:
        server.close()
        client.close()
        for pair in pairs:
            pair[0].close()
            pair[1].close()


def test_up_down_and_move_reorder_pending_tasks():
    daemon = BTSDaemon()
    pairs = enqueue(
        daemon,
        {"action": "play", "text": "a"},
        {"action": "play", "text": "b"},
        {"action": "play", "text": "c"},
    )
    try:
        run_command(daemon, {"action": "up", "number": 3})
        assert task_texts(daemon) == ["a", "c", "b"]
        run_command(daemon, {"action": "down", "number": 1})
        assert task_texts(daemon) == ["c", "a", "b"]
        run_command(daemon, {"action": "move", "from": 2, "to": 999})
        assert task_texts(daemon) == ["c", "b", "a"]
        run_command(daemon, {"action": "move", "from": 3, "to": 1})
        assert task_texts(daemon) == ["a", "c", "b"]
    finally:
        for server, client in pairs:
            server.close()
            client.close()


def test_move_to_running_task_places_pending_task_next():
    daemon = BTSDaemon()
    daemon._active_action = "play"
    daemon._active_request = {"action": "play", "text": "running"}
    pairs = enqueue(
        daemon,
        {"action": "play", "text": "first"},
        {"action": "play", "text": "second"},
    )
    try:
        owns_connection, response, server, client = dispatch(
            daemon, {"action": "move", "from": 3, "to": 1}
        )
        try:
            assert not owns_connection
            assert response["message"] == "Task 3 moved to position 2."
            assert task_texts(daemon) == ["second", "first"]
        finally:
            server.close()
            client.close()
    finally:
        for server, client in pairs:
            server.close()
            client.close()


def test_delete_removes_pending_task_and_completes_its_client():
    daemon = BTSDaemon()
    pairs = enqueue(
        daemon,
        {"action": "play", "text": "remove"},
        {"action": "play", "text": "keep"},
    )
    try:
        owns_connection, response, server, client = dispatch(
            daemon, {"action": "delete", "number": 1}
        )
        try:
            assert not owns_connection
            assert response["message"] == "Task 1 deleted."
            assert task_texts(daemon) == ["keep"]
            removed = json.loads(pairs[0][1].makefile("r").readline())
            assert removed["status"] == "error"
            assert removed["done"] is True
        finally:
            server.close()
            client.close()
    finally:
        for server, client in pairs:
            server.close()
            client.close()


def test_running_task_cannot_be_deleted_or_moved():
    daemon = BTSDaemon()
    daemon._active_action = "play"
    daemon._active_request = {"action": "play", "text": "running"}
    for request in (
        {"action": "delete", "number": 1},
        {"action": "move", "from": 1, "to": 2},
    ):
        _, response, server, client = dispatch(daemon, request)
        try:
            assert response["status"] == "error"
            assert "running task cannot" in response["message"]
        finally:
            server.close()
            client.close()


def test_cli_exposes_queue_commands(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli, "_daemon_control",
        lambda action, **params: calls.append((action, params)) or 0,
    )
    assert cli._handle_daemon_command(["list"]) == 0
    assert cli._handle_daemon_command(["delete", "2"]) == 0
    assert cli._handle_daemon_command(["up", "3"]) == 0
    assert cli._handle_daemon_command(["down", "4"]) == 0
    assert cli._handle_daemon_command(["move", "5", "2"]) == 0
    assert cli._handle_daemon_command(["next"]) == 0
    assert cli._handle_daemon_command(["play"]) == 0
    assert cli._handle_daemon_command(["resume"]) == 0
    assert calls == [
        ("list", {}),
        ("delete", {"number": 2}),
        ("up", {"number": 3}),
        ("down", {"number": 4}),
        ("move", {"from": 5, "to": 2}),
        ("next", {}),
        ("play", {}),
        ("resume", {}),
    ]


def test_daemon_help_is_available_with_or_without_help_command(capsys):
    assert cli._handle_daemon_command(["help"]) == 0
    explicit_help = capsys.readouterr().out
    assert "list" in explicit_help
    assert "resume" in explicit_help
    assert "next" in explicit_help

    assert cli._handle_daemon_command([]) == 0
    implicit_help = capsys.readouterr().out
    assert "list" in implicit_help
    assert "resume" in implicit_help
    assert "next" in implicit_help


def test_main_help_lists_daemon_commands(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "Daemon commands:" in help_text
    assert "bts daemon next" in help_text


# ---------------------------------------------------------------------------
# Inactivity, paths, output routing, disconnection, locking
# ---------------------------------------------------------------------------


def test_inactivity_timeout_never_interrupts_a_running_task():
    daemon = BTSDaemon(inactivity_timeout=1)
    daemon._running = True
    daemon._active_request = {"action": "epub", "epub_path": "book.epub"}
    daemon._last_activity -= 3600
    daemon._check_inactivity()
    assert daemon._running

    daemon._active_request = None
    daemon._check_inactivity()  # The countdown restarted when it was busy.
    assert daemon._running

    daemon._last_activity -= 3600
    daemon._check_inactivity()
    assert not daemon._running


def test_inactivity_timeout_zero_disables_shutdown():
    daemon = BTSDaemon(inactivity_timeout=0)
    daemon._running = True
    daemon._last_activity -= 10**6
    daemon._check_inactivity()
    assert daemon._running


def test_relative_paths_resolve_against_client_directory(tmp_path):
    request = {"cwd": str(tmp_path), "voice": "voices/mine.pt"}
    assert BTSDaemon._path(request, "book.epub") == str(tmp_path / "book.epub")
    assert BTSDaemon._path(request, "/abs/book.epub") == "/abs/book.epub"
    assert BTSDaemon._path({}, "book.epub") == "book.epub"
    assert BTSDaemon()._voice(request) == str(tmp_path / "voices/mine.pt")
    assert BTSDaemon()._voice({"voice": "ef_dora"}) == "ef_dora"


def test_epub_default_output_is_created_in_client_directory(
    tmp_path, monkeypatch
):
    import bts.device
    import bts.epub

    captured = {}
    monkeypatch.setattr(bts.device, "resolve_device", lambda requested: "cpu")
    monkeypatch.setattr(
        bts.epub, "process_epub_book",
        lambda **kwargs: captured.update(kwargs) or 0,
    )
    server, client = socket.socketpair()
    try:
        BTSDaemon()._handle_epub(
            {
                "epub_path": "books/novel.epub",
                "output": "",
                "cwd": str(tmp_path),
                "dictionary_disabled": True,
            },
            server,
        )
        response = json.loads(client.recv(4096))
    finally:
        server.close()
        client.close()
    assert response["exit_code"] == 0
    assert captured["epub_path"] == str(tmp_path / "books/novel.epub")
    assert captured["output_arg"] == str(tmp_path / "novel")


def read_messages(client):
    client.settimeout(1)
    data = b""
    with pytest.raises(socket.timeout):
        while True:
            chunk = client.recv(4096)
            if not chunk:
                break
            data += chunk
    return [json.loads(line) for line in data.decode().splitlines() if line]


def test_capture_redirects_only_the_calling_thread():
    import sys

    daemon = BTSDaemon()
    server, client = socket.socketpair()
    try:
        with daemon._capture_stdout(server):
            print("from worker")
            print("warning", file=sys.stderr)
            other = threading.Thread(target=print, args=("from other",))
            other.start()
            other.join()
        messages = read_messages(client)
    finally:
        server.close()
        client.close()
    assert [m["message"] for m in messages] == ["from worker", "warning"]
    assert "stream" not in messages[0]
    assert messages[1]["stream"] == "stderr"


def test_playback_is_cancelled_when_its_client_disconnects():
    from bts.synthesis import SynthesisCancelled

    daemon = BTSDaemon()
    server, client = socket.socketpair()
    daemon._active_request = {"action": "play", "text": "hola"}
    daemon._active_conn = server
    try:
        daemon._checkpoint()  # The client is still there.
        client.close()
        with pytest.raises(SynthesisCancelled):
            daemon._checkpoint()
        assert daemon._cancel_current.is_set()
    finally:
        server.close()


def test_exports_continue_when_their_client_disconnects():
    daemon = BTSDaemon()
    server, client = socket.socketpair()
    daemon._active_request = {"action": "save", "text": "hola"}
    daemon._active_conn = server
    client.close()
    try:
        daemon._checkpoint()
        assert not daemon._cancel_current.is_set()
    finally:
        server.close()


def test_status_and_list_include_structured_data():
    daemon = BTSDaemon()
    daemon._active_action = "play"
    daemon._active_request = {"action": "play", "text": "speaking"}
    daemon._paused = True
    pairs = enqueue(daemon, {"action": "play", "text": "next"})
    try:
        status = run_command(daemon, {"action": "status"})
        assert status["state"] == "paused"
        assert status["active"] == "play: speaking"
        assert status["queued"] == 1
        tasks = run_command(daemon, {"action": "list"})["tasks"]
        assert tasks == [
            {"position": 1, "state": "running",
             "description": "play: speaking"},
            {"position": 2, "state": "pending", "description": "play: next"},
        ]
    finally:
        for server, client in pairs:
            server.close()
            client.close()


def test_second_daemon_cannot_take_the_lock(tmp_path, monkeypatch):
    from bts import daemon as daemon_module

    monkeypatch.setattr(daemon_module, "LOCK_PATH", tmp_path / "daemon.lock")
    first = BTSDaemon()
    first._acquire_lock()
    try:
        with pytest.raises(daemon_module.DaemonAlreadyRunning):
            BTSDaemon()._acquire_lock()
    finally:
        first._release_lock()
    second = BTSDaemon()
    second._acquire_lock()
    second._release_lock()


def test_non_object_request_gets_an_error():
    daemon = BTSDaemon()
    server, client = socket.socketpair()
    try:
        client.sendall(b"[1, 2]\n")
        daemon._handle_connection(server)
        response = json.loads(client.makefile("r").readline())
    finally:
        client.close()
    assert response["status"] == "error"


def test_shown_tray_icon_suspends_the_inactivity_timeout(
    tmp_path, monkeypatch
):
    import bts.client

    path = tmp_path / "daemon.sock"
    monkeypatch.setattr(bts.client, "SOCKET_PATH", path)
    daemon = BTSDaemon(inactivity_timeout=60)
    daemon._running = True
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen()
    handlers = []

    def accept():
        conn, _ = server.accept()
        daemon._handle_connection(conn)

    acceptor = threading.Thread(target=accept, daemon=True)
    acceptor.start()
    handlers.append(acceptor)
    try:
        keepalive = bts.client.attach_tray()
        assert keepalive is not None
        assert len(daemon._tray_conns) == 1

        daemon._last_activity -= 3600
        daemon._check_inactivity()
        assert daemon._running  # The icon keeps the daemon alive.

        keepalive.close()  # The icon is hidden: the countdown starts.
        acceptor.join(timeout=3)
        assert not daemon._tray_conns
        daemon._check_inactivity()
        assert daemon._running

        daemon._last_activity -= 61
        daemon._check_inactivity()
        assert not daemon._running
    finally:
        server.close()


def test_status_reports_attached_tray_icons():
    daemon = BTSDaemon()
    server, client = socket.socketpair()
    daemon._tray_conns.add(server)
    try:
        assert run_command(daemon, {"action": "status"})["tray_icons"] == 1
    finally:
        server.close()
        client.close()


def test_default_inactivity_timeout_is_five_minutes():
    from bts import daemon as daemon_module

    assert daemon_module.DEFAULT_INACTIVITY_TIMEOUT == 5 * 60
    assert cli.DEFAULT_INACTIVITY_MINUTES == 5


def test_status_queries_do_not_postpone_the_shutdown():
    daemon = BTSDaemon(inactivity_timeout=60)
    daemon._last_activity -= 3600
    for action in ("ping", "status", "list"):
        run_command(daemon, {"action": action})
    assert time.monotonic() - daemon._last_activity > 60
    run_command(daemon, {"action": "pause"})
    assert time.monotonic() - daemon._last_activity < 60

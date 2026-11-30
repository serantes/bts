"""BTS daemon: keeps the Kokoro model loaded for fast repeated invocations.

The daemon listens on a Unix-domain socket and processes synthesis requests
from BTS clients.  The Kokoro pipelines stay in memory between calls,
eliminating the multi-second startup delay on every invocation.

Usage (via CLI)::

    bts daemon start              # start in background
    bts daemon start --fg         # start in foreground (shows logs)
    bts daemon start --timeout 60 # 60-minute inactivity timeout
    bts daemon start --tray       # also show a system tray icon
    bts daemon tray               # show the tray icon of a running daemon
    bts daemon pause               # pause the current conversion
    bts daemon play                # resume a paused conversion
    bts daemon resume              # resume a paused conversion
    bts daemon stop                # stop the current conversion
    bts daemon next                # skip the current task
    bts daemon shutdown            # stop the daemon process
    bts daemon status             # show daemon status

The daemon shuts itself down after a configurable inactivity period
(default: 5 minutes) during which it received no command and had no work
(status queries do not count).
Pass ``--timeout 0`` to disable auto-shutdown. While a tray icon is shown
the daemon never shuts itself down; the countdown starts when the last icon
is hidden.

Relative paths in a request are resolved against the ``"cwd"`` field sent
by the client, not against the working directory of the daemon.

Wire protocol
-------------
One JSON object per line, UTF-8 encoded.

Client → server (one request per connection)::

    {"action": "play"|"save"|"epub"|"ping"|"status"|"list"|"delete"|
    "up"|"down"|"move"|"pause"|"resume"|"stop"|"next"|"shutdown",
    ...params}

Server → client (zero or more progress lines, then exactly one final line)::

    {"status": "progress", "message": "...", "stream": "stdout"|"stderr"}
    {"status": "ok"|"error", "message": "...", "done": true, "exit_code": N}
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from bts.constants import DEFAULT_MAX_PAUSE_SECONDS, DEFAULT_MP3_QUALITY
from bts.numbers import prepare_text
from bts.settings import use_settings
from bts.synthesis import SynthesisCancelled

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_STATE_DIR = Path.home() / ".local" / "share" / "bts"

#: Unix-domain socket used for client–daemon communication.
SOCKET_PATH = _STATE_DIR / "daemon.sock"

#: PID file written while the daemon is alive.
PID_PATH = _STATE_DIR / "daemon.pid"

#: Log file created when the daemon is started in background mode.
LOG_PATH = _STATE_DIR / "daemon.log"

#: Lock held by the running daemon, so that two daemons never share a socket.
LOCK_PATH = _STATE_DIR / "daemon.lock"

#: Default pronunciation dictionary shared by CLI and daemon requests.
DEFAULT_DICTIONARY_PATH = _STATE_DIR / "default.dict"

#: Default inactivity timeout (seconds).  The daemon exits after this many
#: seconds without receiving a request.  Zero means "never".
DEFAULT_INACTIVITY_TIMEOUT = 5 * 60

#: Seconds a client has to send its request line after connecting.
REQUEST_READ_TIMEOUT = 10

#: Read-only queries: they do not count as activity for the inactivity
#: timeout, so polling the status (as the tray icon does) never keeps the
#: daemon alive by itself.
_PASSIVE_ACTIONS = frozenset({"ping", "status", "list", "tray_attach"})

#: Actions that only play audio: they are cancelled if their client leaves.
_PLAYBACK_ACTIONS = frozenset({"play"})


class DaemonAlreadyRunning(RuntimeError):
    """Raised when another daemon already holds the daemon lock."""


# ---------------------------------------------------------------------------
# Wire-protocol helpers
# ---------------------------------------------------------------------------

def _send(sock: socket.socket, obj: dict) -> None:
    """Send one JSON object followed by a newline over *sock*."""
    data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    sock.sendall(data)


# ---------------------------------------------------------------------------
# Stdout capture
# ---------------------------------------------------------------------------

class _SocketWriter:
    """Forward written text to the client as JSON progress messages.

    In-place progress lines (those using ``\\r``) are translated to newlines
    so the client receives clean, separate lines. Once the client has gone
    away, further output is discarded instead of failing again and again.
    """

    def __init__(self, sock: socket.socket, stream: str = "stdout") -> None:
        self._sock = sock
        self._stream = stream
        self._buf = ""
        self._broken = False

    def _emit(self, line: str) -> None:
        stripped = line.strip()
        if not stripped or self._broken:
            return
        message = {"status": "progress", "message": stripped}
        if self._stream != "stdout":
            message["stream"] = self._stream
        try:
            _send(self._sock, message)
        except OSError:
            self._broken = True

    def write(self, text: str) -> int:
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        self._buf += cleaned
        if "\n" in self._buf:
            *lines, self._buf = self._buf.split("\n")
            for line in lines:
                self._emit(line)
        return len(text)

    def flush(self) -> None:
        self._emit(self._buf)
        self._buf = ""

    def isatty(self) -> bool:
        return False


class _StreamRouter:
    """Send ``sys.stdout``/``sys.stderr`` output to a per-thread target.

    The worker thread redirects its own output to the client it serves,
    while every other thread (signal handlers, the accept loop, libraries'
    helper threads) keeps writing to the daemon log.
    """

    def __init__(self, fallback) -> None:
        self._fallback = fallback
        self._local = threading.local()

    def set_target(self, target):
        """Redirect the current thread and return its previous target."""
        previous = getattr(self._local, "target", None)
        self._local.target = target
        return previous

    def _target(self):
        return getattr(self._local, "target", None) or self._fallback

    def write(self, text: str) -> int:
        return self._target().write(text)

    def flush(self) -> None:
        self._target().flush()

    def isatty(self) -> bool:
        return self._target().isatty()

    def __getattr__(self, name: str):
        return getattr(self._fallback, name)


_ROUTER_LOCK = threading.Lock()


def _router(name: str) -> _StreamRouter:
    """Return the router installed as ``sys.<name>``, installing it."""
    with _ROUTER_LOCK:
        stream = getattr(sys, name)
        if not isinstance(stream, _StreamRouter):
            stream = _StreamRouter(stream)
            setattr(sys, name, stream)
        return stream


def _client_disconnected(conn: socket.socket) -> bool:
    """Return True if the peer of *conn* has closed the connection."""
    try:
        data = conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True
    return data == b""


def tray_available() -> tuple[bool, str]:
    """Return whether the tray icon can be shown, and why not otherwise."""
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return False, "no graphical session (DISPLAY/WAYLAND_DISPLAY unset)"
    if importlib.util.find_spec("PySide6") is None:
        return False, "PySide6 is not installed (pip install 'bts[tray]')"
    return True, ""


def spawn_tray(**popen_kwargs) -> subprocess.Popen:
    """Start the tray icon process for the running daemon."""
    return subprocess.Popen(
        [sys.executable, "-m", "bts.tray"], **popen_kwargs
    )


# ---------------------------------------------------------------------------
# Daemon
# ---------------------------------------------------------------------------

class BTSDaemon:
    """BTS daemon with a responsive control socket and serial work queue.

    A single worker owns the Kokoro model. Connection handlers only enqueue
    work or answer control requests, so status and control stay responsive.
    """

    def __init__(
        self,
        inactivity_timeout: int = DEFAULT_INACTIVITY_TIMEOUT,
        tray: bool = False,
    ) -> None:
        self._timeout = inactivity_timeout
        self._last_activity = time.monotonic()
        self._tray = tray
        self._tray_proc: subprocess.Popen | None = None
        self._lock_file = None
        self._tray_conns: set[socket.socket] = set()
        self._running = False
        self._server_sock: socket.socket | None = None
        self._work_queue: deque[tuple[dict, socket.socket]] = deque()
        self._queue_condition = threading.Condition()
        self._active_action: str | None = None
        self._active_request: dict | None = None
        self._active_conn: socket.socket | None = None
        self._paused = False
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._cancel_current = threading.Event()
        self._worker: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the event loop (blocks until stopped).

        Raises:
            DaemonAlreadyRunning: If another daemon is already running.
        """
        _STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._acquire_lock()
        try:
            self._bind()
        except BaseException:
            self._release_lock()
            raise

        PID_PATH.write_text(str(os.getpid()))
        _router("stdout")
        _router("stderr")

        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)

        self._running = True
        self._worker = threading.Thread(
            target=self._work_loop, name="bts-work-queue", daemon=True
        )
        self._worker.start()
        self._touch()

        print(
            f"[BTS daemon] PID {os.getpid()} "
            f"listening on {SOCKET_PATH}",
            flush=True,
        )
        if self._timeout > 0:
            print(
                f"[BTS daemon] Inactivity timeout: "
                f"{self._timeout // 60} min (suspended while the tray icon "
                "is shown)",
                flush=True,
            )
        if self._tray:
            self._start_tray()

        try:
            self._server_sock.settimeout(1.0)
            while self._running:
                try:
                    conn, _ = self._server_sock.accept()
                except socket.timeout:
                    self._check_inactivity()
                    continue
                except OSError:
                    if not self._running:
                        break
                    raise
                threading.Thread(
                    target=self._handle_connection,
                    args=(conn,),
                    name="bts-client",
                    daemon=True,
                ).start()
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def _acquire_lock(self) -> None:
        """Take the daemon lock, or raise if another daemon holds it."""
        lock_file = LOCK_PATH.open("a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            raise DaemonAlreadyRunning(
                "Another BTS daemon is already running."
            ) from None
        self._lock_file = lock_file

    def _release_lock(self) -> None:
        if self._lock_file is not None:
            with contextlib.suppress(OSError):
                self._lock_file.close()
            self._lock_file = None

    def _bind(self) -> None:
        """Create the listening socket, readable only by this user."""
        # Holding the lock means any existing socket is a stale leftover.
        with contextlib.suppress(FileNotFoundError):
            SOCKET_PATH.unlink()
        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            self._server_sock.bind(str(SOCKET_PATH))
        finally:
            os.umask(old_umask)
        self._server_sock.listen()

    def _start_tray(self) -> None:
        available, reason = tray_available()
        if not available:
            print(f"[BTS daemon] Tray icon disabled: {reason}.", flush=True)
            return
        try:
            self._tray_proc = spawn_tray()
        except OSError as exc:
            print(f"[BTS daemon] Cannot start tray icon: {exc}", flush=True)
            return
        print(
            f"[BTS daemon] Tray icon started (PID {self._tray_proc.pid}).",
            flush=True,
        )

    def _stop_tray(self) -> None:
        proc, self._tray_proc = self._tray_proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _on_signal(self, signum: int, frame: object) -> None:  # noqa: ARG002
        print(
            f"\n[BTS daemon] Signal {signum} — shutting down.", flush=True
        )
        with self._queue_condition:
            self._running = False
            self._queue_condition.notify_all()

    def _touch(self) -> None:
        """Record activity, postponing the inactivity shutdown."""
        self._last_activity = time.monotonic()

    def _check_inactivity(self) -> None:
        """Shut down after the inactivity timeout, but only when idle.

        A request that runs longer than the timeout (a whole book, for
        instance) never triggers the shutdown, and the countdown starts
        again when the queue becomes empty. A shown tray icon also keeps
        the daemon alive; the countdown starts when it is hidden.
        """
        if self._timeout <= 0:
            return
        with self._queue_condition:
            busy = (
                self._active_request is not None
                or bool(self._work_queue)
                or bool(self._tray_conns)
            )
            if busy:
                self._last_activity = time.monotonic()
                return
            if time.monotonic() - self._last_activity < self._timeout:
                return
            self._running = False
            self._queue_condition.notify_all()
        print("[BTS daemon] Inactivity timeout — shutting down.", flush=True)

    def _cleanup(self) -> None:
        self._stop_tray()
        with self._queue_condition:
            tray_conns = list(self._tray_conns)
        for tray_conn in tray_conns:
            with contextlib.suppress(OSError):
                tray_conn.shutdown(socket.SHUT_RDWR)
        self._resume_event.set()
        self._cancel_current.set()
        with self._queue_condition:
            self._running = False
            pending = list(self._work_queue)
            self._work_queue.clear()
            self._queue_condition.notify_all()
        if self._server_sock is not None:
            with contextlib.suppress(OSError):
                self._server_sock.close()
        if self._worker is not None:
            self._worker.join(timeout=5)
        for _, conn in pending:
            self._send_exc(conn, RuntimeError("Daemon is shutting down."))
            with contextlib.suppress(OSError):
                conn.close()
        for path in (SOCKET_PATH, PID_PATH):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        self._release_lock()
        print("[BTS daemon] Stopped.", flush=True)

    # ------------------------------------------------------------------
    # Connection handling
    # ------------------------------------------------------------------

    def _handle_connection(self, conn: socket.socket) -> None:
        owns_connection = False
        try:
            # A client that connects but never writes must not keep this
            # thread alive forever.
            conn.settimeout(REQUEST_READ_TIMEOUT)
            reader = conn.makefile("r", encoding="utf-8")
            try:
                line = reader.readline()
                if not line:
                    return
                request = json.loads(line.strip())
            except (json.JSONDecodeError, OSError, ValueError):
                return
            finally:
                # Closing the read wrapper does NOT close conn because conn
                # is still referenced by the caller or work queue.
                with contextlib.suppress(OSError):
                    reader.close()
            conn.settimeout(None)
            if not isinstance(request, dict):
                raise ValueError("A request must be a JSON object.")
            owns_connection = self._dispatch(request, conn)
        except Exception as exc:  # noqa: BLE001
            with contextlib.suppress(OSError):
                _send(
                    conn,
                    {
                        "status": "error",
                        "message": str(exc),
                        "done": True,
                        "exit_code": 1,
                    },
                )
        finally:
            if not owns_connection:
                with contextlib.suppress(OSError):
                    conn.close()

    def _dispatch(self, request: dict, conn: socket.socket) -> bool:
        """Dispatch a request; return True when queued work owns *conn*."""
        action = request.get("action", "")
        if action not in _PASSIVE_ACTIONS:
            self._touch()

        if action == "ping":
            _send(
                conn,
                {
                    "status": "ok",
                    "message": "pong",
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "shutdown":
            _send(
                conn,
                {
                    "status": "ok",
                    "message": "Daemon stopping.",
                    "done": True,
                    "exit_code": 0,
                },
            )
            with self._queue_condition:
                self._running = False
                self._queue_condition.notify_all()

        elif action == "status":
            with self._queue_condition:
                active = self._active_action
                active_request = self._active_request
                paused = self._paused
                queued = len(self._work_queue)
            state = "paused" if paused else "processing" if active else "idle"
            details = f"BTS daemon {state} (PID {os.getpid()})"
            if active:
                details += f"; current request: {active}"
            if queued:
                details += f"; queued requests: {queued}"
            _send(
                conn,
                {
                    "status": "ok",
                    "message": details,
                    "state": state,
                    "pid": os.getpid(),
                    "active": (
                        self._task_description(active_request)
                        if active_request is not None else None
                    ),
                    "queued": queued,
                    "tray_icons": len(self._tray_conns),
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "list":
            _send(
                conn,
                {
                    "status": "ok",
                    "message": self._format_queue(),
                    "tasks": self._queue_snapshot(),
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action in {"delete", "up", "down", "move"}:
            self._reorder_queue(action, request, conn)

        elif action == "pause":
            with self._queue_condition:
                self._paused = True
                self._resume_event.clear()
            _send(
                conn,
                {
                    "status": "ok",
                    "message": "Processing paused.",
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "resume" or (
            action == "play" and "text" not in request
        ):
            with self._queue_condition:
                was_paused = self._paused
                if was_paused:
                    self._paused = False
                    self._resume_event.set()
                    self._queue_condition.notify_all()
            message = (
                "Processing resumed."
                if was_paused else "No paused processing to resume."
            )
            _send(
                conn,
                {
                    "status": "ok",
                    "message": message,
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "tray_attach":
            self._serve_tray(conn)

        elif action == "start":
            _send(
                    conn,
                    {
                        "status": "ok",
                        "message": "Daemon is already running.",
                        "done": True,
                        "exit_code": 0,
                    },
            )

        elif action == "stop":
            with self._queue_condition:
                active = self._active_action is not None
                if active:
                    self._cancel_current.set()
            message = (
                "Stopping current request."
                if active else "No request is currently processing."
            )
            _send(
                conn,
                {
                    "status": "ok",
                    "message": message,
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "next":
            with self._queue_condition:
                active = self._active_action is not None
                queued = bool(self._work_queue)
                if active:
                    self._cancel_current.set()
                if self._paused:
                    self._paused = False
                    self._resume_event.set()
                    self._queue_condition.notify_all()

            if active and queued:
                message = "Current task skipped; moving to the next task."
            elif active:
                message = "Current task skipped; no next task is queued."
            elif queued:
                message = "Continuing with the next queued task."
            else:
                message = "No task is currently processing."
            _send(
                conn,
                {
                    "status": "ok",
                    "message": message,
                    "done": True,
                    "exit_code": 0,
                },
            )

        elif action == "save":
            return self._enqueue(request, conn)
        elif action == "epub":
            return self._enqueue(request, conn)
        elif action == "play":
            return self._enqueue(request, conn)
        else:
            _send(
                conn,
                {
                    "status": "error",
                    "message": f"Unknown action: '{action}'",
                    "done": True,
                    "exit_code": 1,
                },
            )
        return False

    def _serve_tray(self, conn: socket.socket) -> None:
        """Keep the daemon alive while a tray icon holds this connection.

        The tray icon keeps the connection open for as long as it is shown.
        When it closes (icon hidden, closed or killed), the inactivity
        countdown starts from that moment.
        """
        with self._queue_condition:
            self._tray_conns.add(conn)
        try:
            _send(
                conn,
                {
                    "status": "ok",
                    "message": "Tray icon attached.",
                    "done": True,
                    "exit_code": 0,
                },
            )
            while self._running:
                try:
                    if not conn.recv(4096):
                        break
                except OSError:
                    break
        finally:
            with self._queue_condition:
                self._tray_conns.discard(conn)
                self._last_activity = time.monotonic()

    def _enqueue(self, request: dict, conn: socket.socket) -> bool:
        with self._queue_condition:
            self._work_queue.append((request, conn))
            position = len(self._work_queue)
            self._queue_condition.notify()
        _send(
            conn,
            {
                "status": "progress",
                "message": f"Request queued (position {position}).",
            },
        )
        return True

    @staticmethod
    def _task_description(request: dict) -> str:
        action = request.get("action", "request")
        if action == "epub":
            detail = Path(str(request.get("epub_path", ""))).name
        elif action == "save":
            detail = Path(str(request.get("output", ""))).name
        else:
            detail = " ".join(str(request.get("text", "")).split())[:60]
        return f"{action}: {detail}" if detail else action

    def _queue_snapshot(self) -> list[dict]:
        """Return the active and pending tasks, numbered as in ``list``."""
        with self._queue_condition:
            active = self._active_request
            pending = [request for request, _ in self._work_queue]
        tasks = []
        if active is not None:
            tasks.append({"state": "running", "request": active})
        tasks.extend({"state": "pending", "request": r} for r in pending)
        return [
            {
                "position": position,
                "state": task["state"],
                "description": self._task_description(task["request"]),
            }
            for position, task in enumerate(tasks, 1)
        ]

    def _format_queue(self) -> str:
        tasks = self._queue_snapshot()
        if not tasks:
            return "The queue is empty."
        lines = ["Task queue:"]
        lines.extend(
            f"  {task['position']}. [{task['state']}] {task['description']}"
            for task in tasks
        )
        return "\n".join(lines)

    def _reorder_queue(
        self, action: str, request: dict, conn: socket.socket
    ) -> None:
        fields = ("number",) if action in {"delete", "up", "down"} else (
            "from", "to"
        )
        values: list[int] = []
        for field in fields:
            value = request.get(field)
            if isinstance(value, bool) or not isinstance(value, int):
                self._send_exc(
                    conn, ValueError(f"'{field}' must be a positive integer.")
                )
                return
            if value < 1:
                self._send_exc(
                    conn, ValueError(f"'{field}' must be a positive integer.")
                )
                return
            values.append(value)

        removed: tuple[dict, socket.socket] | None = None
        with self._queue_condition:
            active_offset = 1 if self._active_request is not None else 0
            pending = list(self._work_queue)
            total = active_offset + len(pending)

            if action == "delete":
                number = values[0]
                if number <= active_offset:
                    error = "The running task cannot be deleted."
                elif number > total:
                    error = f"No task exists at position {number}."
                else:
                    removed = pending.pop(number - active_offset - 1)
                    self._work_queue = deque(pending)
                    error = ""
                message = f"Task {number} deleted."

            elif action in {"up", "down"}:
                number = values[0]
                if number <= active_offset:
                    error = "The running task cannot be moved."
                elif number > total:
                    error = f"No task exists at position {number}."
                else:
                    index = number - active_offset - 1
                    neighbor = index - 1 if action == "up" else index + 1
                    if neighbor < 0 or neighbor >= len(pending):
                        message = (
                            f"Task {number} is already at the "
                            f"{'front' if action == 'up' else 'end'} "
                            "of the queue."
                        )
                    else:
                        pending[index], pending[neighbor] = (
                            pending[neighbor], pending[index]
                        )
                        self._work_queue = deque(pending)
                        message = f"Task moved {action}."
                    error = ""

            else:
                source, destination = values
                if source <= active_offset:
                    error = "The running task cannot be moved."
                elif source > total:
                    error = f"No task exists at position {source}."
                elif not pending:
                    error = "There are no pending tasks to move."
                else:
                    first_pending = active_offset + 1
                    target = min(max(destination, first_pending), total)
                    item = pending.pop(source - active_offset - 1)
                    pending.insert(target - active_offset - 1, item)
                    self._work_queue = deque(pending)
                    error = ""
                    message = (
                        f"Task {source} moved to position {target}."
                    )

        if removed is not None:
            _, task_conn = removed
            with contextlib.suppress(OSError):
                _send(
                    task_conn,
                    {
                        "status": "error",
                        "message": "Request removed from the queue.",
                        "done": True,
                        "exit_code": 1,
                    },
                )
            with contextlib.suppress(OSError):
                task_conn.close()

        if error:
            self._send_exc(conn, ValueError(error))
        else:
            _send(
                conn,
                {
                    "status": "ok",
                    "message": message,
                    "done": True,
                    "exit_code": 0,
                },
            )

    def _checkpoint(self) -> None:
        """Wait through a pause or raise when the active request is stopped.

        Playback requests are also stopped when their client goes away
        (for instance, after Ctrl+C in the terminal that started them):
        nobody is waiting for that audio any more.
        """
        while True:
            self._cancel_if_abandoned()
            if self._cancel_current.is_set():
                raise SynthesisCancelled("Request stopped.")
            if self._resume_event.wait(timeout=0.1):
                break
        if self._cancel_current.is_set():
            raise SynthesisCancelled("Request stopped.")

    def _cancel_if_abandoned(self) -> None:
        conn = self._active_conn
        request = self._active_request or {}
        playback = request.get("action") in _PLAYBACK_ACTIONS or (
            request.get("action") == "epub" and request.get("output") is None
        )
        if conn is not None and playback and _client_disconnected(conn):
            print(
                "[BTS daemon] Client disconnected; stopping playback.",
                file=sys.__stderr__,
                flush=True,
            )
            self._cancel_current.set()

    def _work_loop(self) -> None:
        while True:
            with self._queue_condition:
                while (
                    self._running
                    and (self._paused or not self._work_queue)
                ):
                    self._queue_condition.wait()
                if not self._running:
                    return
                request, conn = self._work_queue.popleft()
                action = request.get("action", "")
                self._active_action = action
                self._active_request = request
                self._active_conn = conn
                self._cancel_current.clear()
            try:
                self._checkpoint()
                with use_settings(request.get("settings", {})), \
                        self._capture_stdout(conn):
                    if action == "play":
                        self._handle_play(request, conn)
                    elif action == "save":
                        self._handle_save(request, conn)
                    else:
                        self._handle_epub(request, conn)
            except SynthesisCancelled:
                with contextlib.suppress(OSError):
                    _send(
                        conn,
                        {
                            "status": "ok",
                            "message": "Request stopped.",
                            "done": True,
                            "exit_code": 0,
                        },
                    )
            except Exception as exc:  # noqa: BLE001
                self._send_exc(conn, exc)
            finally:
                with self._queue_condition:
                    self._active_action = None
                    self._active_request = None
                    self._active_conn = None
                    self._last_activity = time.monotonic()
                    self._queue_condition.notify_all()
                with contextlib.suppress(OSError):
                    conn.close()

    # ------------------------------------------------------------------
    # Stdout capture context manager
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _capture_stdout(self, conn: socket.socket):
        """Send this thread's stdout and stderr to the client.

        Only the calling thread is redirected; output from other threads
        still goes to the daemon log.
        """
        out_writer = _SocketWriter(conn)
        err_writer = _SocketWriter(conn, stream="stderr")
        out_router, err_router = _router("stdout"), _router("stderr")
        previous_out = out_router.set_target(out_writer)
        previous_err = err_router.set_target(err_writer)
        try:
            yield out_writer
        finally:
            out_writer.flush()
            err_writer.flush()
            out_router.set_target(previous_out)
            err_router.set_target(previous_err)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _path(request: dict, value: str | None) -> str | None:
        """Resolve a client path against the client's working directory."""
        if not value:
            return value
        value = os.path.expanduser(str(value))
        cwd = request.get("cwd")
        if os.path.isabs(value) or not cwd:
            return value
        return os.path.join(str(cwd), value)

    def _voice(self, request: dict) -> str | None:
        """Return the voice, resolving a custom ``.pt`` file path."""
        voice = request.get("voice")
        if voice and (os.sep in voice or voice.endswith(".pt")):
            return self._path(request, voice)
        return voice

    def _common_options(self, request: dict) -> dict:
        """Validate and return the options shared by every synthesis."""
        from bts.device import resolve_device
        from bts.languages import validate_voice

        lang = request.get("lang", "es")
        voice = self._voice(request)
        validate_voice(lang, voice)
        return {
            "lang_code": lang,
            "voice": voice,
            "speed": float(request.get("speed", 1.0)),
            "max_pause_seconds": float(
                request.get("max_pause", DEFAULT_MAX_PAUSE_SECONDS)
            ),
            "device": resolve_device(request.get("device", "auto")),
        }

    def _build_lexicon(self, request: dict):
        """Return a :class:`PronunciationDictionary` from the request."""
        from bts.dictionary import PronunciationDictionary, load_dictionary

        if request.get("dictionary_disabled", False):
            return PronunciationDictionary({})
        dict_path = self._path(request, request.get("dictionary"))
        if not dict_path and DEFAULT_DICTIONARY_PATH.is_file():
            dict_path = str(DEFAULT_DICTIONARY_PATH)
        if not dict_path:
            return PronunciationDictionary({})
        ignore_case = request.get("dictionary_ignore_case", False)
        return load_dictionary(dict_path, ignore_case)

    def _send_exc(
        self, conn: socket.socket, exc: Exception, exit_code: int = 1
    ) -> None:
        """Send an error response for *exc*."""
        with contextlib.suppress(OSError):
            _send(
                conn,
                {
                    "status": "error",
                    "message": str(exc),
                    "done": True,
                    "exit_code": exit_code,
                },
            )

    # ------------------------------------------------------------------
    # Synthesis handlers
    # ------------------------------------------------------------------

    def _run_handler(self, conn: socket.socket, work) -> None:
        """Run *work* and send its final response to the client.

        Args:
            conn: Client connection.
            work: Callable returning the exit code of the request.
        """
        from bts.constants import EXIT_GPU_BUSY
        from bts.errors import GpuMemoryError

        try:
            exit_code = work()
        except GpuMemoryError as exc:
            self._send_exc(conn, exc, EXIT_GPU_BUSY)
        except SynthesisCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            self._send_exc(conn, exc)
        else:
            with contextlib.suppress(OSError):
                _send(
                    conn,
                    {"status": "ok", "done": True, "exit_code": exit_code},
                )

    def _handle_play(self, request: dict, conn: socket.socket) -> None:
        from bts.synthesis import synthesize_and_play

        def work() -> int:
            options = self._common_options(request)
            lexicon = self._build_lexicon(request)
            synthesize_and_play(
                prepare_text(request["text"], options["lang_code"], lexicon),
                display=False,  # Karaoke requires a foreground process
                checkpoint=self._checkpoint,
                cancel_event=self._cancel_current,
                **options,
            )
            return 0

        self._run_handler(conn, work)

    def _handle_save(self, request: dict, conn: socket.socket) -> None:
        from bts.synthesis import synthesize_text_to_file

        def work() -> int:
            options = self._common_options(request)
            lexicon = self._build_lexicon(request)
            synthesize_text_to_file(
                prepare_text(request["text"], options["lang_code"], lexicon),
                self._path(request, request["output"]),
                audio_format=request.get("format", "flac"),
                mp3_quality=int(
                    request.get("mp3_quality", DEFAULT_MP3_QUALITY)
                ),
                checkpoint=self._checkpoint,
                **options,
            )
            return 0

        self._run_handler(conn, work)

    def _handle_epub(self, request: dict, conn: socket.socket) -> None:
        from bts.epub import process_epub_book

        def work() -> int:
            options = self._common_options(request)
            epub_path = self._path(request, request["epub_path"])
            output = request.get("output")
            if output == "" and request.get("cwd"):
                # Same default as standalone mode: a directory named after
                # the book, in the directory where the command was run.
                output = os.path.splitext(os.path.basename(epub_path))[0]
            failed = process_epub_book(
                epub_path=epub_path,
                output_arg=self._path(request, output),
                sections_list=False,
                section_start=request.get("section_start"),
                display=False,  # Karaoke requires a foreground process
                audio_format=request.get("format", "flac"),
                mp3_quality=int(
                    request.get("mp3_quality", DEFAULT_MP3_QUALITY)
                ),
                lexicon=self._build_lexicon(request),
                checkpoint=self._checkpoint,
                cancel_event=self._cancel_current,
                **options,
            )
            return 1 if failed else 0

        self._run_handler(conn, work)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_daemon(
    inactivity_timeout: int = DEFAULT_INACTIVITY_TIMEOUT, tray: bool = False
) -> None:
    """Create and start the BTS daemon (blocks until stopped)."""
    BTSDaemon(inactivity_timeout=inactivity_timeout, tray=tray).start()


if __name__ == "__main__":
    import argparse

    _p = argparse.ArgumentParser(
        prog="bts-daemon",
        description="BTS daemon — keeps the Kokoro model loaded in memory.",
    )
    _p.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_INACTIVITY_TIMEOUT // 60,
        metavar="MINUTES",
        help=(
            "Inactivity timeout in minutes (0 = never), ignored while the "
            f"tray icon is shown. Default: {DEFAULT_INACTIVITY_TIMEOUT // 60}."
        ),
    )
    _p.add_argument(
        "--tray",
        action="store_true",
        help="Show a system tray icon to control the daemon.",
    )
    _opts = _p.parse_args()
    try:
        run_daemon(inactivity_timeout=_opts.timeout * 60, tray=_opts.tray)
    except DaemonAlreadyRunning as _exc:
        print(f"[BTS daemon] {_exc}", file=sys.stderr)
        sys.exit(1)

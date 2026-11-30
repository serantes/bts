"""Lightweight BTS daemon client.

Connects to the BTS daemon over a Unix-domain socket and forwards synthesis
requests.  If the daemon is not running, every public function returns
``None`` or ``False`` so the caller can fall back to standalone mode
without any visible delay.

The connection timeout is kept intentionally short (0.5 s) so a missing or
unresponsive daemon never adds noticeable latency to standalone invocations.
"""

from __future__ import annotations

import json
import socket
import sys

# SOCKET_PATH is defined in daemon.py so both sides always agree on the path.
from bts.daemon import SOCKET_PATH

#: Maximum time to wait when connecting to the daemon (seconds).
#: Kept short so a missing daemon never delays the CLI noticeably.
CONNECT_TIMEOUT = 0.5


# ---------------------------------------------------------------------------
# Wire-protocol helpers
# ---------------------------------------------------------------------------

def _send(sock: socket.socket, obj: dict) -> None:
    data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    sock.sendall(data)


def _iter_responses(sock: socket.socket):
    """Yield JSON response objects until the final ``"done": true`` message."""
    reader = sock.makefile("r", encoding="utf-8")
    try:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield obj
            if obj.get("done"):
                break
    finally:
        try:
            reader.close()
        except OSError:
            pass


def _connect(timeout: float | None = None) -> socket.socket | None:
    """Return a connected socket to the daemon, or ``None`` if unavailable.

    Args:
        timeout: Time limit for every later read, or None to wait forever
            (synthesis can take many minutes).
    """
    if not SOCKET_PATH.exists():
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(CONNECT_TIMEOUT)
        sock.connect(str(SOCKET_PATH))
        sock.settimeout(timeout)
        return sock
    except OSError:
        sock.close()
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def try_daemon_request(request: dict) -> int | None:
    """Send *request* to the daemon and return the exit code.

    Returns ``None`` if the daemon is not running, so the caller can fall
    back to standalone mode transparently.

    Progress lines printed by the daemon are forwarded to the client's
    ``stdout`` in real time, giving the user the same output they would see
    in standalone mode.

    Args:
        request: JSON-serialisable dict with at least an ``"action"`` key.

    Returns:
        Exit code (int) when the daemon handled the request, or ``None`` if
        the daemon was unavailable.
    """
    sock = _connect()
    if sock is None:
        return None

    answered = False
    try:
        _send(sock, request)
        exit_code = 1
        for msg in _iter_responses(sock):
            answered = True
            status = msg.get("status", "")
            message = msg.get("message", "")
            if status == "progress" and message:
                stream = (
                    sys.stderr if msg.get("stream") == "stderr" else sys.stdout
                )
                print(message, file=stream, flush=True)
            elif status == "error" and message:
                print(f"Error: {message}", file=sys.stderr, flush=True)
            if "exit_code" in msg:
                exit_code = int(msg["exit_code"])
        return exit_code
    except OSError:
        # Once the daemon has accepted the request, falling back to
        # standalone mode would run it a second time.
        if answered:
            print(
                "Error: lost the connection to the BTS daemon.",
                file=sys.stderr,
            )
            return 1
        return None
    finally:
        try:
            sock.close()
        except OSError:
            pass


def ping_daemon() -> bool:
    """Return ``True`` if the daemon is running and responsive."""
    return try_daemon_request({"action": "ping"}) == 0


def stop_daemon() -> bool:
    """Ask the daemon process to shut down.

    Returns:
        ``True`` if the daemon was running and acknowledged the request.
    """
    return try_daemon_request({"action": "shutdown"}) is not None


def daemon_query(
    action: str, timeout: float | None = None, **parameters
) -> dict | None:
    """Send a control action and return the daemon's final response.

    Args:
        action: Daemon action, such as ``"status"`` or ``"pause"``.
        timeout: Maximum time to wait for the answer, or None for no limit.
        **parameters: Extra request fields (``number``, ``from``, ...).

    Returns:
        The final JSON response, or ``None`` if the daemon is unavailable.
    """
    sock = _connect(timeout)
    if sock is None:
        return None
    try:
        _send(sock, {"action": action, **parameters})
        for msg in _iter_responses(sock):
            if msg.get("done"):
                return msg
    except OSError:
        return None
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return None


def control_daemon(
    action: str, **parameters: int
) -> tuple[str, bool] | None:
    """Send a control action and return its message and success state."""
    msg = daemon_query(action, **parameters)
    if msg is None:
        return None
    return str(msg.get("message", "")), msg.get("status") != "error"


def get_daemon_status() -> str | None:
    """Return the daemon's status string, or ``None`` if not running."""
    msg = daemon_query("status")
    if msg is None:
        return None
    return msg.get("message") or None


def attach_tray(timeout: float = 3.0) -> socket.socket | None:
    """Register a shown tray icon with the daemon.

    While the returned connection stays open, the daemon does not shut
    itself down for inactivity. Close it when the icon is hidden; the
    inactivity countdown starts then.

    Returns:
        The open connection, or ``None`` if the daemon is unavailable.
    """
    sock = _connect(timeout)
    if sock is None:
        return None
    try:
        _send(sock, {"action": "tray_attach"})
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(4096)
            if not chunk:
                raise OSError("connection closed")
            data += chunk
        response = json.loads(data.decode("utf-8"))
        if response.get("status") != "ok":
            raise OSError(response.get("message", "tray_attach failed"))
    except (OSError, ValueError):
        sock.close()
        return None
    sock.settimeout(None)
    return sock

"""Zero-extra-dependency MJPEG + telemetry HTTP server for live viewing."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np

_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live Visualizer // Zero-Training Looped Transformer</title>
  <style>
    :root {
      --bg: #0d1117;
      --surface: #161b22;
      --surface-elevated: #1c2128;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #38bdf8;
      --ok: #34d399;
      --warn: #f59e0b;
      --err: #f87171;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    html, body {
      height: 100%;
      width: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      overflow: hidden;
    }

    .app {
      display: flex;
      flex-direction: column;
      height: 100vh;
      width: 100vw;
    }

    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 16px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
      flex-wrap: wrap;
    }

    .title-group {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }

    .title {
      font-size: 14px;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      color: var(--muted);
    }

    .badge .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
    }

    .badge.live {
      color: var(--ok);
      border-color: rgba(52, 211, 153, 0.4);
      background: rgba(52, 211, 153, 0.12);
    }

    .badge.live .dot {
      background: var(--ok);
      box-shadow: 0 0 8px var(--ok);
    }

    .badge.waiting {
      color: var(--warn);
      border-color: rgba(245, 158, 11, 0.4);
      background: rgba(245, 158, 11, 0.12);
    }

    .badge.waiting .dot {
      background: var(--warn);
    }

    .badge.offline {
      color: var(--err);
      border-color: rgba(248, 113, 113, 0.4);
      background: rgba(248, 113, 113, 0.12);
    }

    .badge.offline .dot {
      background: var(--err);
    }

    .actions {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-elevated);
      color: var(--text);
      font: inherit;
      font-size: 12px;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }

    .btn:hover {
      border-color: var(--accent);
      background: #222933;
    }

    .btn:disabled {
      opacity: 0.6;
      cursor: wait;
    }

    .btn-primary {
      border-color: rgba(56, 189, 248, 0.45);
      background: rgba(56, 189, 248, 0.12);
      color: var(--accent);
    }

    .btn-primary:hover {
      border-color: var(--accent);
      background: rgba(56, 189, 248, 0.22);
    }

    .toast {
      position: fixed;
      right: 18px;
      bottom: 58px;
      z-index: 50;
      padding: 10px 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: rgba(22, 27, 34, 0.95);
      color: var(--text);
      font-size: 12px;
      font-weight: 600;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
      opacity: 0;
      transform: translateY(8px);
      pointer-events: none;
      transition: opacity 0.18s ease, transform 0.18s ease;
      max-width: min(460px, calc(100vw - 36px));
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .toast.show {
      opacity: 1;
      transform: translateY(0);
    }

    .toast.ok {
      border-color: rgba(52, 211, 153, 0.55);
      color: var(--ok);
    }

    .toast.err {
      border-color: rgba(248, 113, 113, 0.55);
      color: var(--err);
    }

    .stage {
      flex: 1 1 auto;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 12px;
      position: relative;
      background: radial-gradient(circle at center, #111827 0%, var(--bg) 75%);
    }

    .stage img {
      max-width: 100%;
      max-height: 100%;
      width: auto;
      height: auto;
      object-fit: contain;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #000;
      box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55);
      display: block;
    }

    .placeholder {
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      pointer-events: none;
      color: var(--muted);
      font-size: 13px;
      letter-spacing: 0.04em;
    }

    .placeholder.hidden {
      display: none;
    }

    footer.telemetry-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 8px 16px;
      background: var(--surface);
      border-top: 1px solid var(--border);
      flex-shrink: 0;
      overflow-x: auto;
      white-space: nowrap;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 6px;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      font-size: 12px;
    }

    .pill .k {
      color: var(--muted);
      text-transform: uppercase;
      font-size: 10px;
      letter-spacing: 0.06em;
    }

    .pill .v {
      color: var(--accent);
      font-weight: 700;
    }

    #custom-telemetry {
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="title-group">
        <div class="title">ZERO-TRAINING LOOPED TRANSFORMER // LIVE STREAM</div>
        <div id="status-badge" class="badge waiting">
          <span class="dot"></span>
          <span id="status-text">Connecting</span>
        </div>
      </div>
      <div class="actions">
        <button id="reconnect-btn" class="btn" type="button">Reconnect</button>
        <button id="checkpoint-btn" class="btn btn-primary" type="button" title="Save emulator .state checkpoint (Shortcut: S)">Save .state (S)</button>
        <a id="snapshot-btn" class="btn" href="/frame.jpg" download="snapshot.jpg" target="_blank" rel="noopener">Snapshot</a>
      </div>
    </header>

    <main class="stage">
      <img id="stream-img" src="/stream.mjpg" alt="Live MJPEG Stream">
      <div id="placeholder" class="placeholder">Waiting for first frame...</div>
    </main>

    <footer class="telemetry-bar">
      <div class="pill"><span class="k">FPS</span><span id="stat-fps" class="v">0.0</span></div>
      <div class="pill"><span class="k">Frame</span><span id="stat-seq" class="v">0</span></div>
      <div class="pill"><span class="k">Clients</span><span id="stat-clients" class="v">0</span></div>
      <div id="custom-telemetry"></div>
    </footer>
  </div>

  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script>
    const img = document.getElementById("stream-img");
    const placeholder = document.getElementById("placeholder");
    const badge = document.getElementById("status-badge");
    const statusText = document.getElementById("status-text");
    const statFps = document.getElementById("stat-fps");
    const statSeq = document.getElementById("stat-seq");
    const statClients = document.getElementById("stat-clients");
    const customTelemetry = document.getElementById("custom-telemetry");
    const reconnectBtn = document.getElementById("reconnect-btn");
    const checkpointBtn = document.getElementById("checkpoint-btn");
    const toast = document.getElementById("toast");

    let reconnectTimer = null;
    let toastTimer = null;
    let checkpointInFlight = false;

    function showToast(message, kind = "ok") {
      if (toastTimer) {
        clearTimeout(toastTimer);
        toastTimer = null;
      }
      toast.textContent = message;
      toast.className = "toast show " + kind;
      toastTimer = setTimeout(() => {
        toast.classList.remove("show");
      }, 3000);
    }

    async function triggerCheckpoint() {
      if (checkpointInFlight) return;
      checkpointInFlight = true;
      checkpointBtn.disabled = true;
      try {
        const res = await fetch("/checkpoint", { method: "POST" });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.ok) {
          const savedPath = String(data.path || "checkpoint.state");
          const filename = savedPath.split(/[\\/]/).pop() || savedPath;
          showToast("Saved checkpoint: " + filename, "ok");
        } else {
          const msg = data.error || ("Checkpoint failed (HTTP " + res.status + ")");
          showToast(msg, "err");
        }
      } catch (err) {
        showToast("Checkpoint request failed", "err");
      } finally {
        checkpointInFlight = false;
        checkpointBtn.disabled = false;
      }
    }

    function setBadge(state, label) {
      badge.className = "badge " + state;
      statusText.textContent = label;
    }

    function reconnectStream() {
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      setBadge("waiting", "Reconnecting");
      img.src = "/stream.mjpg?t=" + Date.now();
    }

    img.addEventListener("load", () => {
      placeholder.classList.add("hidden");
      setBadge("live", "Live");
    });

    img.addEventListener("error", () => {
      setBadge("offline", "Disconnected");
      if (!reconnectTimer) {
        reconnectTimer = setTimeout(reconnectStream, 1500);
      }
    });

    reconnectBtn.addEventListener("click", reconnectStream);
    checkpointBtn.addEventListener("click", triggerCheckpoint);

    window.addEventListener("keydown", (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const target = event.target;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (event.key === "s" || event.key === "S") {
        event.preventDefault();
        triggerCheckpoint();
      }
    });

    function formatValue(val) {
      if (val === null || val === undefined) return "-";
      if (typeof val === "object") return JSON.stringify(val);
      return String(val);
    }

    async function pollStatus() {
      try {
        const res = await fetch("/status.json", { cache: "no-store" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const data = await res.json();

        statFps.textContent = Number(data.fps || 0).toFixed(1);
        statSeq.textContent = String(data.frame_seq ?? 0);
        statClients.textContent = String(data.connected_clients ?? 0);

        if ((data.frame_seq || 0) > 0) {
          placeholder.classList.add("hidden");
          setBadge("live", "Live");
        } else {
          setBadge("waiting", "Waiting");
        }

        const telemetry = data.telemetry || {};
        const entries = Object.entries(telemetry);
        customTelemetry.innerHTML = "";
        for (const [key, val] of entries) {
          const pill = document.createElement("div");
          pill.className = "pill";
          const kSpan = document.createElement("span");
          kSpan.className = "k";
          kSpan.textContent = key;
          const vSpan = document.createElement("span");
          vSpan.className = "v";
          vSpan.textContent = formatValue(val);
          pill.appendChild(kSpan);
          pill.appendChild(vSpan);
          customTelemetry.appendChild(pill);
        }
      } catch (err) {
        setBadge("offline", "Offline");
      }
    }

    pollStatus();
    setInterval(pollStatus, 500);
  </script>
</body>
</html>
"""

_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    TimeoutError,
    OSError,
)


def _json_default(obj: Any) -> Any:
    """Serialize numpy scalars/arrays and fallback objects safely for JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


class _LiveThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer configured for clean daemon threads and address reuse."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        stream_server: LiveStreamServer,
    ) -> None:
        self.stream_server = stream_server
        super().__init__(server_address, request_handler_class)

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        _, exc, _ = sys.exc_info()
        if isinstance(exc, _DISCONNECT_ERRORS):
            return
        super().handle_error(request, client_address)


class _LiveStreamRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the HTML viewer, MJPEG stream, snapshot, and status."""

    protocol_version = "HTTP/1.1"
    server: _LiveThreadingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Silence default per-request stderr logging during live simulation.
        return

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._handle_index()
        elif path == "/stream.mjpg":
            self._handle_mjpeg_stream()
        elif path == "/frame.jpg":
            self._handle_snapshot()
        elif path == "/status.json":
            self._handle_status()
        else:
            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "text/plain; charset=utf-8",
                b"404 Not Found\n",
            )

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        # Drain any small request body cleanly so HTTP/1.1 clients don't hit reset.
        content_length_hdr = self.headers.get("Content-Length")
        if content_length_hdr:
            try:
                content_length = max(0, int(content_length_hdr))
                if content_length > 0:
                    self.rfile.read(min(content_length, 65536))
            except (ValueError, *_DISCONNECT_ERRORS):
                pass

        if path == "/checkpoint":
            self._handle_checkpoint()
        else:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"ok": False, "error": "404 Not Found"},
            )

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _handle_checkpoint(self) -> None:
        stream = self.server.stream_server
        callback = stream.on_checkpoint
        if callback is None:
            self._send_json(
                HTTPStatus.NOT_IMPLEMENTED,
                {"ok": False, "error": "Checkpoint callback not configured"},
            )
            return

        try:
            with stream._checkpoint_lock:
                saved = callback()
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": str(exc)},
            )
            return

        saved_path = str(saved) if saved is not None else ""
        self._send_json(
            HTTPStatus.OK,
            {"ok": True, "path": saved_path},
        )

    def _send_bytes(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except _DISCONNECT_ERRORS:
            pass
        finally:
            self.close_connection = True

    def _handle_index(self) -> None:
        self._send_bytes(
            HTTPStatus.OK,
            "text/html; charset=utf-8",
            _VIEWER_HTML.encode("utf-8"),
        )

    def _handle_snapshot(self) -> None:
        jpeg = self.server.stream_server._get_latest_jpeg()
        if jpeg is None:
            self._send_bytes(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "text/plain; charset=utf-8",
                b"No frame available yet\n",
            )
            return
        self._send_bytes(HTTPStatus.OK, "image/jpeg", jpeg)

    def _handle_status(self) -> None:
        payload = self.server.stream_server._get_status_payload()
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", body)

    def _handle_mjpeg_stream(self) -> None:
        stream = self.server.stream_server
        self.close_connection = True

        try:
            self.send_response(HTTPStatus.OK)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame",
            )
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except _DISCONNECT_ERRORS:
            return

        stream._client_connected()
        last_sent_seq = 0
        last_sent_time = 0.0
        min_interval = (1.0 / stream.max_fps) if stream.max_fps > 0 else 0.0

        try:
            while True:
                frame = stream._wait_for_frame(
                    last_seq=last_sent_seq,
                    last_sent_time=last_sent_time,
                    min_interval=min_interval,
                )
                if frame is None:
                    break

                seq, jpeg_bytes = frame
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpeg_bytes)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

                last_sent_seq = seq
                last_sent_time = time.monotonic()
        except _DISCONNECT_ERRORS:
            pass
        finally:
            stream._client_disconnected()


class LiveStreamServer:
    """Lightweight MJPEG + telemetry HTTP server for live browser viewing."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        jpeg_quality: int = 85,
        max_fps: float = 30.0,
        on_checkpoint: Callable[[], str | Path | None] | None = None,
    ) -> None:
        if not 1 <= int(jpeg_quality) <= 100:
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")
        if max_fps < 0:
            raise ValueError(f"max_fps must be >= 0, got {max_fps}")

        self.host = host
        self._requested_port = int(port)
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self.max_fps = float(max_fps)
        self.on_checkpoint = on_checkpoint

        self._condition = threading.Condition()
        self._checkpoint_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._telemetry: dict[str, Any] = {}
        self._frame_timestamps: deque[float] = deque(maxlen=60)
        self._connected_clients: int = 0
        self._running: bool = False

        self._httpd: _LiveThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Base HTTP URL for this server."""
        return f"http://{self.host}:{self.port}/"

    @property
    def frame_seq(self) -> int:
        """Monotonically increasing counter of pushed frames."""
        with self._condition:
            return self._frame_seq

    @property
    def telemetry(self) -> dict[str, Any]:
        """Latest telemetry snapshot dictionary."""
        with self._condition:
            return dict(self._telemetry)

    @property
    def connected_clients(self) -> int:
        """Current number of active MJPEG stream clients."""
        with self._condition:
            return self._connected_clients

    def start(self) -> str:
        """Start the HTTP server in a background daemon thread and return its base URL."""
        with self._condition:
            if self._running and self._httpd is not None:
                return self.url

            httpd = _LiveThreadingHTTPServer(
                (self.host, self._requested_port),
                _LiveStreamRequestHandler,
                self,
            )
            self._httpd = httpd
            self.port = int(httpd.server_address[1])
            self._running = True

            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.05},
                name="live-stream-http",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return self.url

    def stop(self) -> None:
        """Cleanly shut down the HTTP server and close its listening socket."""
        with self._condition:
            self._running = False
            self._condition.notify_all()
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None

        if httpd is not None:
            try:
                httpd.shutdown()
            finally:
                httpd.server_close()

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def push_frame(
        self,
        frame_rgb: np.ndarray,
        telemetry: dict[str, Any] | None = None,
    ) -> None:
        """Encode an RGB uint8 frame to JPEG and broadcast it to all connected clients."""
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(
                f"frame_rgb must have shape (H, W, 3) or (H, W, 4), got {arr.shape}"
            )
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        bgr = arr[:, :, ::-1]
        ok, encoded = cv2.imencode(
            ".jpg",
            bgr,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Failed to encode frame_rgb to JPEG")

        jpeg_bytes = encoded.tobytes()
        now = time.monotonic()

        with self._condition:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_timestamps.append(now)
            if telemetry is not None:
                self._telemetry = dict(telemetry)
            self._condition.notify_all()

    def __enter__(self) -> LiveStreamServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def _get_latest_jpeg(self) -> bytes | None:
        with self._condition:
            return self._latest_jpeg

    def _compute_fps_locked(self) -> float:
        if len(self._frame_timestamps) < 2:
            return 0.0
        now = time.monotonic()
        if now - self._frame_timestamps[-1] > 5.0:
            return 0.0
        dt = self._frame_timestamps[-1] - self._frame_timestamps[0]
        if dt <= 0.0:
            return 0.0
        return round((len(self._frame_timestamps) - 1) / dt, 2)

    def _get_status_payload(self) -> dict[str, Any]:
        with self._condition:
            return {
                "frame_seq": self._frame_seq,
                "fps": self._compute_fps_locked(),
                "connected_clients": self._connected_clients,
                "telemetry": dict(self._telemetry),
            }

    def _client_connected(self) -> None:
        with self._condition:
            self._connected_clients += 1

    def _client_disconnected(self) -> None:
        with self._condition:
            self._connected_clients = max(0, self._connected_clients - 1)

    def _wait_for_frame(
        self,
        last_seq: int,
        last_sent_time: float,
        min_interval: float,
    ) -> tuple[int, bytes] | None:
        """Wait until a newer frame is available (respecting max_fps) or server stops."""
        with self._condition:
            while self._running and (
                self._latest_jpeg is None or self._frame_seq <= last_seq
            ):
                self._condition.wait(timeout=0.5)

            if not self._running or self._latest_jpeg is None:
                return None

            if min_interval > 0.0 and last_sent_time > 0.0:
                while self._running:
                    remaining = min_interval - (time.monotonic() - last_sent_time)
                    if remaining <= 0.0:
                        break
                    self._condition.wait(timeout=remaining)

            if not self._running or self._latest_jpeg is None:
                return None

            return self._frame_seq, self._latest_jpeg

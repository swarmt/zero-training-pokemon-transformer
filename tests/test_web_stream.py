"""Tests for the MJPEG + telemetry LiveStreamServer."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

from viz.web_stream import LiveStreamServer

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(url: str, timeout: float = 3.0) -> http.client.HTTPResponse:
    """Open a localhost URL bypassing any HTTP_PROXY environment variables."""
    return _NO_PROXY_OPENER.open(url, timeout=timeout)


def _make_rgb_frame(r: int, g: int, b: int, height: int = 120, width: int = 160) -> np.ndarray:
    """Create a solid-color RGB uint8 frame."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = r
    frame[:, :, 1] = g
    frame[:, :, 2] = b
    return frame


def _decode_jpeg_to_rgb(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None, "cv2.imdecode failed to decode JPEG bytes"
    return bgr[:, :, ::-1]


def _iter_mjpeg_chunks(response: http.client.HTTPResponse) -> Iterator[bytes]:
    """Parse multipart/x-mixed-replace JPEG payloads from an HTTPResponse."""
    while True:
        # Read until boundary line (e.g. b"--frame\r\n")
        line = response.readline()
        if not line:
            return
        if not line.startswith(b"--frame"):
            continue

        content_length: int | None = None
        while True:
            header_line = response.readline()
            if not header_line:
                return
            if header_line in (b"\r\n", b"\n"):
                break
            decoded = header_line.decode("ascii", errors="ignore").strip()
            if decoded.lower().startswith("content-length:"):
                content_length = int(decoded.split(":", 1)[1].strip())

        assert content_length is not None and content_length > 0
        payload = response.read(content_length)
        if len(payload) < content_length:
            return
        yield payload


def test_index_html_and_ephemeral_port() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0) as server:
        assert server.port > 0
        assert server.url == f"http://127.0.0.1:{server.port}/"

        with _urlopen(server.url, timeout=3.0) as resp:
            assert resp.status == 200
            content_type = resp.headers.get("Content-Type", "")
            assert "text/html" in content_type
            html = resp.read().decode("utf-8")

        assert "/stream.mjpg" in html
        assert "/status.json" in html
        assert "/frame.jpg" in html
        assert "/checkpoint" in html
        assert "Save .state (S)" in html
        assert "keydown" in html


def test_frame_jpg_before_and_after_push() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0, jpeg_quality=95) as server:
        frame_url = f"{server.url}frame.jpg"

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _urlopen(frame_url, timeout=3.0)
        assert exc_info.value.code == 503

        expected = _make_rgb_frame(20, 180, 240, height=144, width=160)
        server.push_frame(expected)

        with _urlopen(frame_url, timeout=3.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/jpeg"
            jpeg_bytes = resp.read()

        decoded = _decode_jpeg_to_rgb(jpeg_bytes)
        assert decoded.shape == expected.shape
        # Solid RGB color should survive quality-95 JPEG round-trip within small tolerance.
        mean_rgb = decoded.mean(axis=(0, 1))
        assert np.allclose(mean_rgb, [20, 180, 240], atol=10.0)


def test_status_json_reflects_frame_seq_and_telemetry() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0) as server:
        status_url = f"{server.url}status.json"

        with _urlopen(status_url, timeout=3.0) as resp:
            assert resp.status == 200
            assert "application/json" in resp.headers.get("Content-Type", "")
            initial = json.loads(resp.read().decode("utf-8"))

        assert initial["frame_seq"] == 0
        assert initial["connected_clients"] == 0
        assert initial["telemetry"] == {}

        server.push_frame(
            _make_rgb_frame(10, 20, 30),
            telemetry={
                "mode": "OVERWORLD_TRANSFORMER",
                "step": np.int64(42),
                "score": np.float32(1.5),
                "map": "PALLET TOWN",
            },
        )
        time.sleep(0.02)
        server.push_frame(_make_rgb_frame(40, 50, 60))

        with _urlopen(status_url, timeout=3.0) as resp:
            assert resp.status == 200
            updated = json.loads(resp.read().decode("utf-8"))

        assert updated["frame_seq"] == 2
        assert updated["fps"] > 0.0
        assert updated["connected_clients"] == 0
        assert updated["telemetry"]["mode"] == "OVERWORLD_TRANSFORMER"
        assert updated["telemetry"]["step"] == 42
        assert updated["telemetry"]["map"] == "PALLET TOWN"
        assert server.frame_seq == 2
        assert server.telemetry["step"] == 42


def test_mjpeg_stream_multiple_frames_and_client_disconnect() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0, jpeg_quality=95, max_fps=60.0) as server:
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("GET", "/stream.mjpg")
        resp = conn.getresponse()
        assert resp.status == 200
        content_type = resp.getheader("Content-Type", "")
        assert "multipart/x-mixed-replace" in content_type
        assert "boundary=frame" in content_type

        chunks = _iter_mjpeg_chunks(resp)
        colors = [
            (220, 30, 30),
            (30, 220, 30),
            (30, 30, 220),
        ]

        received_rgb: list[np.ndarray] = []
        for r, g, b in colors:
            server.push_frame(_make_rgb_frame(r, g, b, height=96, width=128))
            chunk = next(chunks)
            decoded = _decode_jpeg_to_rgb(chunk)
            assert decoded.shape == (96, 128, 3)
            received_rgb.append(decoded)

        for decoded, expected_color in zip(received_rgb, colors, strict=True):
            mean_rgb = decoded.mean(axis=(0, 1))
            assert np.allclose(mean_rgb, expected_color, atol=15.0)

        assert server.connected_clients == 1

        # Simulate client disconnect (must close both response and connection so socket closes).
        resp.close()
        conn.close()
        server.push_frame(_make_rgb_frame(100, 100, 100))

        deadline = time.monotonic() + 2.0
        while server.connected_clients > 0 and time.monotonic() < deadline:
            time.sleep(0.02)
            server.push_frame(_make_rgb_frame(100, 100, 100))

        assert server.connected_clients == 0

        # Server remains healthy after client disconnect.
        with _urlopen(f"{server.url}status.json", timeout=3.0) as status_resp:
            assert status_resp.status == 200


def test_mjpeg_stream_closes_cleanly_on_server_stop() -> None:
    server = LiveStreamServer(host="127.0.0.1", port=0, max_fps=60.0)
    server.start()
    try:
        server.push_frame(_make_rgb_frame(200, 120, 40))

        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn.request("GET", "/stream.mjpg")
        resp = conn.getresponse()
        assert resp.status == 200

        chunks = _iter_mjpeg_chunks(resp)
        first = next(chunks)
        assert _decode_jpeg_to_rgb(first).shape == (120, 160, 3)

        reader_done = threading.Event()

        def _drain_until_eof() -> None:
            for _ in chunks:
                pass
            reader_done.set()

        reader = threading.Thread(target=_drain_until_eof, daemon=True)
        reader.start()

        t0 = time.monotonic()
        server.stop()
        stop_elapsed = time.monotonic() - t0

        assert reader_done.wait(timeout=2.0), "MJPEG stream did not close on server.stop()"
        assert stop_elapsed < 2.0
        resp.close()
        conn.close()
    finally:
        server.stop()


def test_multiple_concurrent_mjpeg_clients() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0, max_fps=60.0) as server:
        conn1 = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        conn2 = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
        try:
            conn1.request("GET", "/stream.mjpg")
            resp1 = conn1.getresponse()
            conn2.request("GET", "/stream.mjpg")
            resp2 = conn2.getresponse()
            assert resp1.status == 200
            assert resp2.status == 200

            chunks1 = _iter_mjpeg_chunks(resp1)
            chunks2 = _iter_mjpeg_chunks(resp2)

            server.push_frame(_make_rgb_frame(240, 200, 20, height=64, width=64))
            img1 = _decode_jpeg_to_rgb(next(chunks1))
            img2 = _decode_jpeg_to_rgb(next(chunks2))

            assert img1.shape == (64, 64, 3)
            assert img2.shape == (64, 64, 3)
            assert server.connected_clients == 2

            resp1.close()
            resp2.close()
        finally:
            conn1.close()
            conn2.close()


def test_404_and_invalid_frame_validation() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0) as server:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _urlopen(f"{server.url}does-not-exist", timeout=3.0)
        assert exc_info.value.code == 404

        with pytest.raises(ValueError):
            server.push_frame(np.zeros((10, 10), dtype=np.uint8))

        # RGBA input should be accepted gracefully.
        rgba = np.full((32, 32, 4), 255, dtype=np.uint8)
        server.push_frame(rgba)
        assert server.frame_seq == 1


def test_post_checkpoint_without_callback_returns_501() -> None:
    with LiveStreamServer(host="127.0.0.1", port=0) as server:
        req = urllib.request.Request(f"{server.url}checkpoint", method="POST", data=b"")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _NO_PROXY_OPENER.open(req, timeout=3.0)
        assert exc_info.value.code == 501
        payload = json.loads(exc_info.value.read().decode("utf-8"))
        assert payload["ok"] is False
        assert "error" in payload


def test_post_checkpoint_with_callback_and_error_handling(tmp_path: Path) -> None:
    calls: list[int] = []
    saved_file = tmp_path / "manual_20261225_120000_map_00.state"

    def _on_checkpoint() -> Path:
        calls.append(1)
        saved_file.write_bytes(b"state-bytes")
        return saved_file

    with LiveStreamServer(host="127.0.0.1", port=0, on_checkpoint=_on_checkpoint) as server:
        req = urllib.request.Request(f"{server.url}checkpoint", method="POST", data=b"")
        with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
            assert resp.status == 200
            assert "application/json" in resp.headers.get("Content-Type", "")
            payload = json.loads(resp.read().decode("utf-8"))

        assert payload == {"ok": True, "path": str(saved_file)}
        assert len(calls) == 1
        assert saved_file.exists()

    def _failing_checkpoint() -> str:
        raise RuntimeError("emulator busy")

    with LiveStreamServer(host="127.0.0.1", port=0, on_checkpoint=_failing_checkpoint) as server:
        req = urllib.request.Request(f"{server.url}checkpoint", method="POST", data=b"")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _NO_PROXY_OPENER.open(req, timeout=3.0)
        assert exc_info.value.code == 500
        payload = json.loads(exc_info.value.read().decode("utf-8"))
        assert payload["ok"] is False
        assert "emulator busy" in payload["error"]

        # Unknown POST route returns 404 JSON.
        bad_req = urllib.request.Request(f"{server.url}other", method="POST", data=b"")
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            _NO_PROXY_OPENER.open(bad_req, timeout=3.0)
        assert exc_404.value.code == 404

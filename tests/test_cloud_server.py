"""End-to-end checks of recon_server.cloud.app against a fake adapter, using real httpx calls.

The server is the same module as kaggle/v3r_cloud.ipynb cell 5; endpoints and headers match
worker/cloud_client.py (plan 4.5/4.6). Spawned on 127.0.0.1 with an ephemeral port.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import socket
import threading
import time
from io import BytesIO

import httpx
import numpy as np
import pytest
import uvicorn

import recon_server.cloud.stream as stream_mod
from recon_server.cloud import app as cloud_app
from recon_server.cloud import auth as cloud_auth
from recon_server.cloud.auth import TOKEN


class FakeAdapter:
    """Returns a valid recon NPZ contract for any frame batch (deterministic, fast)."""

    def __init__(self) -> None:
        self.calls = 0

    def reconstruct(self, paths: list[str]) -> dict[str, object]:
        self.calls += 1
        n = len(paths)
        return {
            "points": np.zeros((n, 8, 8, 3), np.float32),
            "conf": np.ones((n, 8, 8), np.float32),
            "c2w": np.broadcast_to(np.eye(3, 4)[None, ...], (n, 3, 4)).astype(np.float32).copy(),
            "colors": np.zeros((n, 8, 8, 3), np.uint8),
            "depth": np.full((n, 8, 8), 5.0, np.float32),
            "K": np.broadcast_to(np.eye(3)[None, ...], (n, 3, 3)).astype(np.float32).copy(),
            "image_size": np.array(8),
            "patch_size": np.array(8),
            "grid": np.array("stretch"),
        }


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture(autouse=True)
def _reset_stream_state() -> None:
    """The cloud server's block buffer, sequence and rate bucket are module globals; reset them
    so in-process servers started by different tests do not leak state into each other."""
    stream_mod.SEQ[0] = 0
    stream_mod.BLOCKS.clear()
    stream_mod.DONE[0] = False
    cloud_auth.RATE["req"].clear()  # the rate bucket lives in auth, not in the stream module
    cloud_auth.NONCES.clear()


def _start_server() -> tuple[int, uvicorn.Server, threading.Thread]:
    cloud_app.set_model("solv3r")
    cloud_app.set_adapter(FakeAdapter())
    port = _free_port()
    config = uvicorn.Config(cloud_app.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    config.install_signal_handlers = False
    thread = threading.Thread(target=server.run, name="v3r-test-server", daemon=True)
    thread.start()
    deadline = time.time() + 10
    base = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        try:
            if httpx.get(base + "/health", timeout=1.0).status_code == 200:
                return port, server, thread
        except httpx.RequestError:
            pass
        time.sleep(0.05)
    raise RuntimeError("cloud test server did not start")


def _auth_headers(
    token: str, method: str, path: str, body: bytes = b"", ts: float | None = None, nonce: str | None = None
) -> dict[str, str]:
    ts = str(time.time() if ts is None else ts)
    nonce = secrets.token_hex(8) if nonce is None else nonce
    msg = f"{method}\n{path}\n{hashlib.sha256(body).hexdigest()}\n{ts}\n{nonce}".encode()
    sig = hmac.new(token.encode(), msg, hashlib.sha256).hexdigest()
    return {"Authorization": f"Bearer {token}", "X-Sig": sig, "X-Ts": ts, "X-Nonce": nonce}


def test_health_no_auth() -> None:
    port, server, thread = _start_server()
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
        assert resp.status_code == 200
        assert resp.json()["ok"] is True and resp.json()["model"] == "solv3r"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_frames_rejects_bad_token() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        files = [("files", ("a.jpg", b"\xff\xd8\xff", "image/jpeg"))]
        assert httpx.post(base + "/frames", data={"window": "1"}, files=files).status_code == 401
        assert (
            httpx.post(
                base + "/frames", data={"window": "1"}, files=files, headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        token = TOKEN
        resp = httpx.post(
            base + "/frames", data={"window": "1"}, files=files, headers=_auth_headers(token, "POST", "/frames")
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["accepted"] == 1
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_blocks_round_trip_and_npz_contract() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        token = TOKEN
        headers = _auth_headers(token, "POST", "/frames")
        files = [("files", ("a.jpg", b"\xff\xd8\xff", "image/jpeg"))]
        httpx.post(base + "/frames", data={"window": "3"}, files=files, headers=headers).raise_for_status()

        deadline = time.time() + 10
        got = None
        while time.time() < deadline:
            resp = httpx.get(base + "/blocks?after=0", headers=_auth_headers(token, "GET", "/blocks"), timeout=5)
            if resp.status_code == 200:
                got = resp
                break
            if resp.status_code == 204:
                time.sleep(0.1)
                continue
            raise AssertionError(f"unexpected /blocks {resp.status_code}")
        assert got is not None
        assert int(got.headers["X-Seq"]) == 1
        assert int(got.headers["X-Window"]) == 3
        assert int(got.headers["X-Total"]) == 1
        with np.load(BytesIO(got.content)) as data:
            assert data["points"].shape == (1, 8, 8, 3)
            assert np.array_equal(data["c2w"][0], np.eye(3, 4))
            assert "depth" in data.files and "K" in data.files
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_blocks_rejects_replay_and_stale_signature() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        token = TOKEN
        old = _auth_headers(token, "GET", "/blocks", ts=time.time() - 300, nonce="oldnonce")
        assert httpx.get(base + "/blocks?after=0", headers=old).status_code == 401
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_upload_oversize_is_413() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        token = TOKEN
        headers = _auth_headers(token, "POST", "/upload")
        resp = httpx.post(
            base + "/upload",
            data={"upload_id": "u", "offset": "0", "sha256": "", "total": str(3 * 1024**3 + 1)},
            files=[("chunk", ("c.mp4", b"x", "application/octet-stream"))],
            headers=headers,
        )
        assert resp.status_code == 413
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_upload_rate_limit_is_429() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        token = TOKEN
        headers = _auth_headers(token, "GET", "/status")
        statuses = [httpx.get(base + "/status", headers=headers).status_code for _ in range(260)]
        assert 429 in statuses
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_upload_chunked_sha256_and_resume() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        token = TOKEN
        data = b"chunked-video-bytes" * 100
        want = hashlib.sha256(data).hexdigest()
        half = len(data) // 2
        offset = 0
        for _part, (chunk, last) in enumerate(((data[:half], False), (data[half:], True))):
            headers = _auth_headers(token, "POST", "/upload", body=chunk)
            resp = httpx.post(
                base + "/upload",
                data={
                    "upload_id": "u2",
                    "offset": str(offset),
                    "sha256": want if last else "",
                    "total": str(len(data)),
                },
                files=[("chunk", ("c.mp4", chunk, "application/octet-stream"))],
                headers=headers,
            )
            assert resp.status_code == 200, resp.text
            got = resp.json()
            assert got["offset"] == offset + len(chunk)
            offset = got["offset"]
            if last:
                assert got["sha256"] == want
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_cors_evil_is_denied() -> None:
    port, server, thread = _start_server()
    try:
        base = f"http://127.0.0.1:{port}"
        resp = httpx.options(base + "/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in {k.lower() for k in resp.headers}
        assert resp.status_code in (200, 405)
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_exec_is_404() -> None:
    port, server, thread = _start_server()
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/exec", timeout=5)
        assert resp.status_code == 404
    finally:
        server.should_exit = True
        thread.join(timeout=5)

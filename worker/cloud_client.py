"""Cloud reconstruction client implementing the Recon Protocol over HTTPS.

Endpoints match recon_server/cloud/app.py (the same server as kaggle/v3r_cloud.ipynb cell 5):
POST /frames   -> multipart upload of one window's JPEG frames
GET  /blocks?after=seq  -> long poll; application/octet-stream NPZ with X-Seq/X-Window/X-Total headers
POST /finish   -> end of stream
GET  /status   -> {"queued", "blocks", "done"}

Auth: Bearer token (constant-time compare); optional HMAC-SHA256 with timestamp+nonce.
Errors: 401/403/413/429/5xx -> actionable ReconError; unreachable -> fatal ReconError with the
Settings -> Cloud ASK link (§3 manual input 1).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from typing import IO

import httpx

from worker.recon_client import ReconError

_ASK = "paste the Kaggle tunnel URL + Bearer token into the app (Settings → Cloud, manual input 1)"


class CloudReconClient:
    """Recon Protocol over HTTPS to the cloud node (FastAPI on 127.0.0.1, TLS via Cloudflare)."""

    def __init__(self, url: str, token: str, timeout_s: float, log: IO[str]) -> None:
        self._base = url.rstrip("/")
        self._token = token
        self._timeout = timeout_s
        self._log = log
        self._seq = 0
        self._out_path: str | None = None
        try:
            self._client = httpx.Client(base_url=self._base, timeout=httpx.Timeout(timeout_s))
        except (OSError, httpx.UnsupportedProtocol) as exc:
            raise ReconError(f"cannot reach cloud node {self._base}: {exc} ({_ASK})") from exc

    def _headers(self, method: str, path: str, body: bytes = b"") -> dict[str, str]:
        ts = str(time.time())
        nonce = secrets.token_hex(8)
        msg = f"{method}\n{path}\n{hashlib.sha256(body).hexdigest()}\n{ts}\n{nonce}".encode()
        sig = hmac.new(self._token.encode(), msg, hashlib.sha256).hexdigest()
        return {
            "Authorization": f"Bearer {self._token}",
            "X-Sig": sig,
            "X-Ts": ts,
            "X-Nonce": nonce,
        }

    def _check(self, resp: httpx.Response, path: str) -> None:
        if resp.is_success:
            return
        text = resp.text[:300]
        if resp.status_code in (401, 403):
            raise ReconError(
                f"cloud authentication failed ({resp.status_code}) on {path}: {text}; "
                f"check the tunnel URL + Bearer token in Settings → Cloud ({_ASK})"
            )
        if resp.status_code == 410:
            raise ReconError(f"cloud session expired ({resp.status_code}); re-run the Kaggle notebook (§3)")
        if resp.status_code == 413:
            raise ReconError(f"cloud upload too large ({resp.status_code}); the node caps uploads at 2 GB ({_ASK})")
        if resp.status_code == 429:
            raise ReconError(f"cloud node rate-limited ({resp.status_code}); retry later ({_ASK})")
        if 500 <= resp.status_code < 600:
            raise ReconError(f"cloud node error {resp.status_code} on {path}: {text} ({_ASK})")
        raise ReconError(f"cloud request {path} failed with {resp.status_code}: {text} ({_ASK})")

    def submit(self, window: int, frames: list[str], out_path: str) -> None:
        """Upload one window of frame JPEGs to POST /frames."""
        self._out_path = out_path
        file_objs: list[tuple[str, IO[bytes]]] = []
        try:
            file_objs = [(p, open(p, "rb")) for p in frames]
            files = [("files", (Path(p).name, fh, "image/jpeg")) for p, fh in file_objs]
            try:
                resp = self._client.post(
                    "/frames", data={"window": str(window)}, files=files, headers=self._headers("POST", "/frames")
                )
            except httpx.RequestError as exc:
                raise ReconError(f"cannot reach cloud node {self._base}; is the tunnel up? ({_ASK})") from exc
            self._check(resp, "/frames")
        finally:
            for _, fh in file_objs:
                try:
                    fh.close()
                except OSError:
                    pass
        payload = resp.json()
        if int(payload.get("accepted", -1)) != len(frames):
            raise ReconError(f"cloud accepted {payload.get('accepted')} of {len(frames)} frames for window {window}")

    def upload_video(self, video_path: str, upload_id: str) -> None:
        """Upload a whole video file to POST /upload (single chunk). The cloud node samples
        frames and queues windows for reconstruction; results arrive via GET /blocks."""
        data = Path(video_path).read_bytes()
        total = len(data)
        resp = self._client.post(
            "/upload",
            data={"upload_id": upload_id, "offset": "0", "sha256": "", "total": str(total)},
            files={"chunk": ("video.mp4", data, "video/mp4")},
            headers=self._headers("POST", "/upload"),
        )
        self._check(resp, "/upload")

    def poll(self, timeout_s: float = 0.0, out_path: str | None = None) -> dict[str, object] | None:
        """Long-poll GET /blocks; download the NPZ block to out_path when one is ready."""
        deadline = time.monotonic() + max(timeout_s, 0.1)
        while True:
            try:
                resp = self._client.get("/blocks", params={"after": self._seq}, headers=self._headers("GET", "/blocks"))
            except httpx.RequestError as exc:
                raise ReconError(f"cannot reach cloud node {self._base}; is the tunnel up? ({_ASK})") from exc
            if resp.status_code == 204:
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.2)
                continue
            self._check(resp, "/blocks")
            seq = int(resp.headers["X-Seq"])
            window = int(resp.headers["X-Window"])
            data = resp.content
            target = out_path or self._out_path
            if target is not None:
                out = Path(target)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)
            else:
                out = None
            self._seq = seq
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and "error" in payload:
                return {
                    "event": "result",
                    "window": window,
                    "ok": False,
                    "error": payload["error"],
                    "file": None,
                    "ms": 0.0,
                }
            return {"event": "result", "window": window, "ok": True, "file": str(out) if out else None, "ms": 0.0}

    def status(self) -> dict[str, object]:
        """Return {"queued", "blocks", "done"} from GET /status."""
        try:
            resp = self._client.get("/status", headers=self._headers("GET", "/status"))
        except httpx.RequestError as exc:
            raise ReconError(f"cannot reach cloud node {self._base}; is the tunnel up? ({_ASK})") from exc
        self._check(resp, "/status")
        return resp.json()

    def close(self, timeout_s: float) -> None:
        """Signal the end of the stream (POST /finish) and close the HTTP client."""
        try:
            self._client.post("/finish", headers=self._headers("POST", "/finish"))
        except httpx.RequestError:
            pass
        finally:
            self._client.close()

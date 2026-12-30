"""Secure cloud server (FastAPI on 127.0.0.1): the same endpoints as kaggle/v3r_cloud.ipynb cell 5.

Endpoints: /health /pair /frames /upload /blocks /finish /status /result/{rid}, plus the full-run
/job/... routes of recon_server/cloud/job_routes.py. The server binds
127.0.0.1 only; TLS is provided by Cloudflare. Every data endpoint requires a Bearer token.
No shell/exec endpoints exist; no CORS headers are emitted (cross-origin is denied by absence).
"""

from __future__ import annotations

import hmac
import time

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response

from recon_server.cloud.auth import PAIR_CODE, authenticate
from recon_server.cloud.job_routes import router as job_router
from recon_server.cloud.store import MAX_UPLOAD_GB, UPLOAD_DIR, append_chunk
from recon_server.cloud.stream import (
    DONE,
    SEQ,
    SESSION_TTL_H,
    START,
    block_after,
    enqueue,
    schedule_video,
    start_processor,
)
from recon_server.cloud.stream import finish as stream_finish
from recon_server.cloud.stream import status as stream_status

app = FastAPI()
app.include_router(job_router)  # full runs: upload the video once, run V3R here, download the run folder
MODEL = "solv3r"

start_processor()


def set_model(model: str) -> None:
    """Select the model advertised by /health /pair /result (used by tests)."""
    global MODEL
    MODEL = model


def set_adapter(adapter: object) -> None:
    """Install the model adapter (used by tests)."""
    from recon_server.cloud.stream import set_adapter as _set_adapter

    _set_adapter(adapter)


@app.get("/health")
def health() -> dict[str, object]:
    return {"ok": True, "model": MODEL, "device": "cuda", "ttl_h": SESSION_TTL_H, "full_run": True}


@app.post("/pair")
async def pair(request: Request, authorization: str = Header(None)) -> dict[str, object]:
    authenticate(authorization, None, None, None, "POST", "/pair", b"")
    code = (await request.json()).get("code", "")
    if not hmac.compare_digest(str(code), PAIR_CODE):
        raise HTTPException(403, "bad pairing code")
    return {"ok": True, "model": MODEL}


@app.get("/blocks")
def blocks(
    after: int = 0,
    authorization: str = Header(None),
    x_sig: str = Header(None),
    x_ts: str = Header(None),
    x_nonce: str = Header(None),
) -> Response:
    authenticate(authorization, x_sig, x_ts, x_nonce, "GET", "/blocks", b"")
    result = block_after(after)
    if result is None:
        return Response(b"", status_code=204, headers={"X-Total": str(SEQ[0])})
    seq, wid, data = result
    return Response(
        data,
        media_type="application/octet-stream",
        headers={"X-Seq": str(seq), "X-Window": str(wid), "X-Total": str(SEQ[0])},
    )


@app.post("/frames")
async def frames(
    request: Request,
    window: int = Form(...),
    files: list[UploadFile] = File(...),  # noqa: B008  (FastAPI requires File(...) as the parameter default)
    authorization: str = Header(None),
) -> dict[str, object]:
    # The notebook reads request.body() here, but FastAPI form parsing already consumed the
    # stream; auth for /frames carries no signature so the body is unused.
    authenticate(authorization, None, None, None, "POST", "/frames", b"")
    if time.monotonic() - START > SESSION_TTL_H * 3600:
        raise HTTPException(410, "session expired; re-run the notebook")
    paths = []
    for i, up in enumerate(files):
        p = UPLOAD_DIR / f"w{window:04d}_{i:03d}.jpg"
        p.write_bytes(await up.read())
        paths.append(str(p))
    enqueue(window, paths)
    return {"accepted": len(paths), "window": window}


@app.post("/upload")
async def upload(
    request: Request,
    upload_id: str = Form(...),
    offset: int = Form(...),
    sha256: str = Form(""),
    total: int = Form(0),
    chunk: UploadFile = File(...),  # noqa: B008  (FastAPI requires File(...) as the parameter default)
    authorization: str = Header(None),
) -> dict[str, object]:
    data = await chunk.read()
    authenticate(authorization, None, None, None, "POST", "/upload", data)
    if total > MAX_UPLOAD_GB * 1024**3:
        raise HTTPException(413, "upload too large")
    try:
        offset_out, sha, complete = append_chunk(upload_id, offset, sha256, total, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if complete:
        schedule_video(UPLOAD_DIR / f"{upload_id}.mp4")
    return {"offset": offset_out, "sha256": sha}


@app.post("/finish")
def finish_route(authorization: str = Header(None)) -> dict[str, object]:
    authenticate(authorization, None, None, None, "POST", "/finish", b"")
    blocks = stream_finish()
    return {"ok": True, "blocks": blocks}


@app.get("/status")
def status(authorization: str = Header(None)) -> dict[str, object]:
    authenticate(authorization, None, None, None, "GET", "/status", b"")
    return stream_status()


@app.get("/result/{rid}")
def result(rid: str, authorization: str = Header(None)) -> dict[str, object]:
    authenticate(authorization, None, None, None, "GET", f"/result/{rid}", b"")
    return {"model": MODEL, "blocks": SEQ[0], "done": DONE[0]}

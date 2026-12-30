"""HTTP routes for cloud full runs (recon_server/cloud/jobs.py), mounted on the cloud app.

POST /job/{id}/file      multipart chunk: kind=video|detector|class_map, offset; returns {"size"}
POST /job/{id}/start     JSON {"settings": {...}}: starts the worker on this node's GPU
GET  /job/{id}/status    {"state", "exit_code", "error", "messages", "result_bytes", ...}
GET  /job/{id}/messages  ?after=n -> {"messages": [...], "next": n', "job": status} (one poll for both)
POST /job/{id}/stop      asks the worker to finish early
GET  /job/{id}/result    the zipped run folder (HTTP Range supported, so downloads can resume)

Each request carries the Bearer token. Chunks stay under Cloudflare's 100 MB request cap.
"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from recon_server.cloud import jobs
from recon_server.cloud.auth import authenticate

router = APIRouter()
MAX_INPUT_BYTES = 2 * 1024**3


def _job(job_id: str, authorization: str | None, path: str, create: bool = False) -> jobs.Job:
    authenticate(authorization, None, None, None, "GET", path, b"")
    try:
        return jobs.get_job(job_id, create=create)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/job/{job_id}/file")
async def upload_file(
    job_id: str,
    kind: str = Form(...),
    offset: int = Form(...),
    chunk: UploadFile = File(...),  # noqa: B008  (FastAPI requires File(...) as the parameter default)
    authorization: str = Header(None),
) -> dict[str, object]:
    job = _job(job_id, authorization, f"/job/{job_id}/file", create=True)
    data = await chunk.read()
    if offset + len(data) > MAX_INPUT_BYTES:
        raise HTTPException(413, "input larger than 2 GB")
    try:
        size = jobs.write_chunk(job, kind, offset, data)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"size": size}


@router.post("/job/{job_id}/start")
async def start_job(job_id: str, request: Request, authorization: str = Header(None)) -> dict[str, object]:
    job = _job(job_id, authorization, f"/job/{job_id}/start")
    body = await request.json()
    settings = body.get("settings", {}) if isinstance(body, dict) else {}
    if not isinstance(settings, dict):
        raise HTTPException(400, "settings must be an object")
    try:
        jobs.start(job, settings)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return job.summary()


@router.get("/job/{job_id}/status")
def job_status(job_id: str, authorization: str = Header(None)) -> dict[str, object]:
    return _job(job_id, authorization, f"/job/{job_id}/status").summary()


@router.get("/job/{job_id}/messages")
def job_messages(job_id: str, after: int = 0, authorization: str = Header(None)) -> dict[str, object]:
    job = _job(job_id, authorization, f"/job/{job_id}/messages")
    batch = jobs.messages_after(job, max(after, 0))
    return {"messages": batch, "next": max(after, 0) + len(batch), "job": job.summary()}


@router.post("/job/{job_id}/stop")
def stop_job(job_id: str, authorization: str = Header(None)) -> dict[str, object]:
    job = _job(job_id, authorization, f"/job/{job_id}/stop")
    jobs.stop(job)
    return job.summary()


@router.get("/job/{job_id}/result")
def job_result(job_id: str, authorization: str = Header(None)) -> FileResponse:
    job = _job(job_id, authorization, f"/job/{job_id}/result")
    path = job.root / "result.zip"
    if job.state != "done" or not path.is_file():
        raise HTTPException(409, f"result not ready (job is {job.state})")
    return FileResponse(path, media_type="application/zip", filename=f"{job_id}.zip")

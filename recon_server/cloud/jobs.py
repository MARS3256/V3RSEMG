"""Cloud full runs: the whole V3R pipeline on the cloud GPU for one uploaded video.

The PC uploads the video (plus its detector ONNX and class map) once, the node runs
`python -m worker --config` here with the recon server on CUDA, the mesher and the showcase,
then zips the run folder. The PC polls the worker's own channel messages and downloads the zip,
so the result is the same run folder a local run makes (same frames, same windows, same code).
This module does NOT import torch: the worker and its recon server are subprocesses.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
JOBS_ROOT = Path(os.environ.get("V3R_JOBS_ROOT", "/tmp/v3r_jobs"))
INPUTS = {"video": "video.mp4", "detector": "detector.onnx", "class_map": "class_map.json"}
_JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_MESSAGES = 50_000
RECON_COMMAND: list[str] | None = None  # None: the worker's own recon server on this GPU (tests use a fake)


@dataclass
class Job:
    """One full run: its inputs, worker process, relayed messages and result zip."""

    job_id: str
    root: Path
    state: str = "uploading"  # uploading -> running -> packing -> done | failed
    exit_code: int | None = None
    error: str = ""
    run_root: str = ""
    messages: list[dict[str, object]] = field(default_factory=list)
    process: subprocess.Popen[str] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def summary(self) -> dict[str, object]:
        """Return the job state for GET /job/{id}/status."""
        zip_path = self.root / "result.zip"
        size = zip_path.stat().st_size if self.state == "done" and zip_path.is_file() else 0
        return {
            "job": self.job_id,
            "state": self.state,
            "exit_code": self.exit_code,
            "error": self.error,
            "messages": len(self.messages),
            "run_root": self.run_root,
            "result_bytes": size,
        }


JOBS: dict[str, Job] = {}
_LOCK = threading.Lock()


def get_job(job_id: str, create: bool = False) -> Job:
    """Return the job (creating its folder when asked); KeyError when unknown or invalid."""
    if not _JOB_ID.match(job_id):
        raise KeyError(f"invalid job id {job_id!r}")
    with _LOCK:
        job = JOBS.get(job_id)
        if job is None:
            if not create:
                raise KeyError(f"unknown job {job_id}")
            root = JOBS_ROOT / job_id
            root.mkdir(parents=True, exist_ok=True)
            job = JOBS[job_id] = Job(job_id, root)
        return job


def write_chunk(job: Job, kind: str, offset: int, data: bytes) -> int:
    """Write one upload chunk of an input file at offset; return the file size afterwards."""
    if kind not in INPUTS:
        raise ValueError(f"unknown input kind {kind!r}; expected one of {sorted(INPUTS)}")
    if job.state != "uploading":
        raise ValueError(f"job {job.job_id} is already {job.state}")
    path = job.root / INPUTS[kind]
    with job.lock:
        if offset == 0:
            path.write_bytes(b"")
        size = path.stat().st_size if path.exists() else 0
        if offset != size:
            raise ValueError(f"{kind}: chunk offset {offset} but {size} bytes received so far; resume from {size}")
        with path.open("ab") as fh:
            fh.write(data)
        return path.stat().st_size


def detector_backend(model: Path) -> str:
    """ONNX Runtime backend for detection here: CUDA only if a session on it really loads, else CPU."""
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            session = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider"])
            if session.get_providers()[0] == "CUDAExecutionProvider":  # ORT falls back silently otherwise
                return "cuda"
    except Exception:  # noqa: BLE001  (a broken CUDA install must not stop the run; CPU still works)
        pass
    return "cpu_reference"


def start(job: Job, settings: dict[str, object], gpu: str = "cuda", detect: str = "") -> None:
    """Start the worker on the uploaded inputs; settings are the app's own run settings."""
    video, detector = job.root / INPUTS["video"], job.root / INPUTS["detector"]
    if not video.is_file() or not detector.is_file():
        raise ValueError("upload the video and the detector before starting")
    detect = detect or detector_backend(detector)
    class_map = job.root / INPUTS["class_map"]
    forced = {"recon_device": "local", "dvlt_device": gpu, "compute_backend": detect, "build_mesh": "on"}
    config = {
        "source_kind": "file",
        "source": str(video),
        "runs_root": str(job.root / "runs"),
        "run_id": "run",
        "detector_model": str(detector),
        "class_map": str(class_map) if class_map.is_file() else "",
        "recon_command": RECON_COMMAND,
        "settings": {**settings, **forced},
    }
    config_path = job.root / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    job.run_root = str(job.root / "runs" / "run")
    log = (job.root / "worker.stderr.log").open("w", encoding="utf-8")
    job.process = subprocess.Popen(
        [sys.executable, "-m", "worker", "--config", str(config_path)],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
        bufsize=1,
    )
    job.state = "running"
    threading.Thread(target=_follow, args=(job, log), name=f"v3r-job-{job.job_id}", daemon=True).start()


def stop(job: Job) -> None:
    """Ask the worker to finish early (it keeps everything mapped so far)."""
    process = job.process
    if process is not None and process.poll() is None and process.stdin is not None:
        try:
            process.stdin.write("stop\n")
            process.stdin.flush()
        except OSError:
            pass


def messages_after(job: Job, after: int, limit: int = 500) -> list[dict[str, object]]:
    """Return relayed worker messages with index >= after."""
    with job.lock:
        return job.messages[after : after + limit]


def _follow(job: Job, log: object) -> None:
    """Collect the worker's channel messages, then zip the run folder."""
    process = job.process
    assert process is not None and process.stdout is not None
    for line in process.stdout:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict):
            with job.lock:
                if len(job.messages) < MAX_MESSAGES:
                    job.messages.append(message)
    job.exit_code = process.wait()
    log.close()  # type: ignore[attr-defined]
    job.state = "packing"
    try:
        pack(Path(job.run_root), job.root / "result.zip")
    except OSError as exc:
        job.state, job.error = "failed", f"could not pack the run folder: {exc}"
        return
    job.state = "done"


def pack(run_root: Path, out: Path) -> None:
    """Zip the run folder (without the raw per-window recon replies) to out, atomically."""
    if not run_root.is_dir():
        raise OSError(f"the worker made no run folder at {run_root}; see worker.stderr.log")
    partial = out.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for path in sorted(run_root.rglob("*")):
            rel = path.relative_to(run_root).as_posix()
            if path.is_file() and not rel.endswith("/recon.npz"):  # raw recon replies: large, mapping-only
                zf.write(path, rel)
    partial.replace(out)

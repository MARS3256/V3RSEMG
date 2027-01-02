"""Cloud full run end to end: PC worker (cloud mode) -> real cloud server -> real worker -> run folder back.

The cloud node is recon_server.cloud.app on 127.0.0.1 (as in the notebook, minus the tunnel); its
worker uses the fake recon server instead of a GPU. The PC side is `python -m worker --config`
with recon_device=cloud, exactly as the app starts it. The targets must land where the local run
puts them, and every file path the app receives must exist on this PC.
"""

from __future__ import annotations

import csv
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from core.live_messages import CloudMessage, PipelineStatusMessage, TargetUpsertMessage, parse_message
from recon_server.cloud import app as cloud_app
from recon_server.cloud import auth as cloud_auth
from recon_server.cloud import jobs
from tests.fakes.detector_onnx import colour_blob_detector
from tests.fakes.scene import Scene, write_video

REPO = Path(__file__).resolve().parents[1]
TOKEN = "test-token-123"
SETTINGS = {
    "keyframe_interval_s": 1.0,
    "min_sharpness": 5.0,
    "window_frames": 5,
    "window_overlap": 2,
    "dvlt_image_size": 224,
    "flight_altitude_m": 50.0,
    "detector_conf": 0.3,
    "build_mesh": "off",
}


@pytest.fixture
def node(tmp_path: Path):  # type: ignore[no-untyped-def]
    """A cloud node on 127.0.0.1 whose worker uses the fake recon server for this scene."""
    scene = Scene()
    scene.save(tmp_path / "scene.json")
    jobs.JOBS_ROOT = tmp_path / "cloud_jobs"
    jobs.RECON_COMMAND = [
        sys.executable,
        "-m",
        "tests.fakes.fake_recon_server",
        "--scene",
        str(tmp_path / "scene.json"),
    ]
    old_token, old_root = cloud_auth.TOKEN, jobs.JOBS_ROOT
    cloud_auth.set_token(TOKEN)
    cloud_auth.RATE["req"].clear()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(cloud_app.app, host="127.0.0.1", port=port, log_level="error")
    config.install_signal_handlers = False  # type: ignore[attr-defined]
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/health", timeout=1).status_code == 200:
                break
        except httpx.RequestError:
            time.sleep(0.05)
    yield base, scene
    server.should_exit = True
    thread.join(timeout=5)
    jobs.RECON_COMMAND, jobs.JOBS_ROOT = None, old_root
    cloud_auth.set_token(old_token)  # other test modules hold the original token


def _pc_run(tmp_path: Path, base: str, scene: Scene, token: str = TOKEN) -> tuple[int, list[object]]:
    """Start the PC worker in cloud mode like the app does; return its exit code and messages."""
    config = {
        "source_kind": "file",
        "source": str(write_video(scene, tmp_path / "flight.avi")),
        "runs_root": str(tmp_path / "pc_runs"),
        "run_id": "run_pc",
        "detector_model": str(colour_blob_detector(tmp_path / "blobs.onnx")),
        "settings": {**SETTINGS, "recon_device": "cloud", "cloud_url": base, "cloud_token": token},
    }
    (tmp_path / "pc.json").write_text(json.dumps(config), encoding="utf-8")
    command = [sys.executable, "-m", "worker", "--config", str(tmp_path / "pc.json")]
    process = subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None and process.stdin is not None
    lines = list(process.stdout)  # stdin stays open, as in the app (closing it means "stop")
    process.stdin.close()
    process.wait(timeout=10)
    return process.returncode, [parse_message(line) for line in lines if line.strip()]


@pytest.mark.timeout(60)
def test_video_runs_whole_on_the_cloud_and_comes_back_as_a_local_run(tmp_path: Path, node) -> None:  # type: ignore[no-untyped-def]
    base, scene = node
    code, messages = _pc_run(tmp_path, base, scene)
    assert code == 0, [m for m in messages if not isinstance(m, PipelineStatusMessage)]
    statuses = [m for m in messages if isinstance(m, PipelineStatusMessage)]
    assert any(s.text.startswith("Uploading video") for s in statuses)
    assert any(s.text.startswith("Cloud: ") and s.windows_done > 0 for s in statuses)  # the cloud worker, live
    clouds = [m for m in messages if isinstance(m, CloudMessage)]
    assert clouds and all(Path(m.file).is_file() and "pc_runs" in m.file for m in clouds)  # moved to this PC
    assert len({m.target_id for m in messages if isinstance(m, TargetUpsertMessage)}) == 4
    run = tmp_path / "pc_runs" / "run_pc"
    with (run / "targets" / "targets.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    origin_x, origin_y = scene.camera_xy(0)
    for x, y in scene.people:  # same accuracy as a local run: within 1 m, in metres
        assert any(
            abs(float(r["x"]) - (x - origin_x)) < 1.0 and abs(float(r["y"]) - (y - origin_y)) < 1.0 for r in rows
        )
    assert (run / "report.md").is_file() and list((run / "bundle").glob("*.npz"))
    assert not list(run.rglob("recon.npz")) and not (run / "cloud_result.zip").exists()


@pytest.mark.timeout(60)
def test_wrong_token_fails_fast_with_a_clear_message(tmp_path: Path, node) -> None:  # type: ignore[no-untyped-def]
    base, scene = node
    code, messages = _pc_run(tmp_path, base, scene, token="wrong")
    assert code == 2
    errors = [m for m in messages if type(m).__name__ == "ErrorMessage"]
    assert errors and "token was refused" in errors[0].message  # type: ignore[attr-defined]


def test_upload_resumes_from_the_size_the_node_already_has(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(jobs, "JOBS_ROOT", tmp_path)
    job = jobs.get_job("resume", create=True)
    assert jobs.write_chunk(job, "video", 0, b"abc") == 3
    with pytest.raises(ValueError, match="resume from 3"):
        jobs.write_chunk(job, "video", 0 + 1, b"x")
    assert jobs.write_chunk(job, "video", 3, b"def") == 6
    assert (tmp_path / "resume" / "video.mp4").read_bytes() == b"abcdef"
    with pytest.raises(KeyError):
        jobs.get_job("../escape", create=True)

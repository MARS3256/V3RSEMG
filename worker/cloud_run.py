"""Cloud full run, PC side: upload the video once, follow the cloud worker, download the run folder.

The cloud node (recon_server/cloud/job_routes.py) runs the same `python -m worker` pipeline on its
GPU. Uploads and the results download are chunked/resumable; at the end the run folder is unpacked
here and the worker's messages replayed with local paths, so the app sees an ordinary finished run.
"""

from __future__ import annotations

import json
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import IO, Any, cast

import httpx

from core.dataclasses import ErrorMessage, Message
from core.live_messages import PipelineStatusMessage
from worker.config import REPO_ROOT, WorkerConfig
from worker.live_settings import LiveSettings
from worker.publisher import Channel

CHUNK = 32 * 1024 * 1024
RETRIES = 6
LIVE_TYPES = ("pipeline_status", "error")  # shown at once; the rest point at files that arrive at the end


class CloudRunError(RuntimeError):
    """The cloud full run could not finish; the text says what to check."""


class _Raw:
    """A relayed message dict written as one JSON line by Channel.send."""

    def __init__(self, data: dict[str, object]) -> None:
        self.data = data

    def to_line(self) -> str:
        return json.dumps(self.data, separators=(",", ":"))


class CloudFullRun:
    """Run one video file through the whole V3R pipeline on the cloud node."""

    def __init__(self, config: WorkerConfig, live: LiveSettings, channel: Channel, stop: threading.Event) -> None:
        self.config, self.live, self.channel, self.stop = config, live, channel, stop
        self.run_root = Path(config.runs_root) / config.run_id
        self.job = config.run_id
        self.client = httpx.Client(
            base_url=live.cloud_url.rstrip("/"),
            headers={"Authorization": f"Bearer {live.cloud_token}"},
            timeout=httpx.Timeout(max(live.cloud_timeout_s, 60.0)),
        )

    def run(self) -> int:
        """Return the cloud worker's exit code (2 when the cloud run itself failed)."""
        self.run_root.mkdir(parents=True, exist_ok=True)
        with (self.run_root / "worker.log").open("a", encoding="utf-8") as log:
            try:
                return self._run(log)
            except (CloudRunError, httpx.HTTPError, OSError, zipfile.BadZipFile) as exc:
                log.write(f"cloud run failed: {exc}\n")
                self.channel.send(ErrorMessage("CloudRunError", str(exc), True))
                self._say("failed", f"Cloud run failed: {exc}")
                return 2
            finally:
                self.client.close()

    def _run(self, log: IO[str]) -> int:
        class_map = (
            Path(self.config.class_map) if self.config.class_map else REPO_ROOT / "worker" / "rescue_classes.json"
        )
        inputs = [("detector", Path(self.config.detector_model)), ("video", Path(self.config.source))]
        if class_map.is_file():
            inputs.insert(0, ("class_map", class_map))
        for kind, path in inputs:
            self._upload(kind, path)
        settings = {k: v for k, v in self.config.settings.items() if not k.startswith("cloud_")}  # no token copies
        self._call("POST", f"/job/{self.job}/start", json={"settings": settings})
        log.write(f"cloud job {self.job} started on {self.live.cloud_url}\n")
        held, job = self._follow()
        if job["state"] != "done":
            raise CloudRunError(f"cloud job ended as {job['state']}: {job.get('error') or 'see the notebook output'}")
        self._download(int(job["result_bytes"]))
        for message in held:
            self.channel.send(cast(Message, _Raw(_move_paths(message, str(job["run_root"]), self.run_root))))
        log.write(f"cloud job {self.job} finished with exit code {job['exit_code']}\n")
        return int(job["exit_code"] or 0)

    def _upload(self, kind: str, path: Path) -> None:
        """Send one input in resumable chunks."""
        total, offset = path.stat().st_size, 0
        with path.open("rb") as fh:
            while offset < total or (total == 0 and offset == 0):
                if self.stop.is_set():
                    raise CloudRunError("stopped during upload")
                fh.seek(offset)
                data = fh.read(CHUNK)
                self._say("loading_model", f"Uploading {kind} to the cloud: {_pct(offset, total)}")
                reply = self._call(
                    "POST", f"/job/{self.job}/file", data={"kind": kind, "offset": str(offset)},
                    files={"chunk": (path.name, data, "application/octet-stream")}, resume=True,
                )  # fmt: skip
                offset = int(reply["size"])
                if total == 0:
                    break

    def _follow(self) -> tuple[list[dict[str, object]], dict[str, Any]]:
        """Relay live status until the cloud job is done; return the held messages and the job."""
        after, held, stop_sent = 0, [], False
        while True:
            if self.stop.is_set() and not stop_sent:
                self._call("POST", f"/job/{self.job}/stop")
                stop_sent = True
            reply = self._call("GET", f"/job/{self.job}/messages", params={"after": after})
            for message in cast(list[dict[str, object]], reply["messages"]):
                if message.get("type") in LIVE_TYPES:
                    if message.get("type") == "pipeline_status":
                        message = {**message, "text": f"Cloud: {message.get('text', '')}"}
                    self.channel.send(cast(Message, _Raw(message)))
                else:
                    held.append(message)
            after = int(reply["next"])
            job = cast(dict[str, Any], reply["job"])
            if job["state"] in ("done", "failed") and not reply["messages"]:
                return held, job
            time.sleep(1.5)  # one poll gets messages + job state

    def _download(self, total: int) -> None:
        """Download the zipped run folder (resuming with HTTP Range) and unpack it here."""
        (target := self.run_root / "cloud_result.zip").unlink(missing_ok=True)
        for attempt in range(RETRIES):
            have = target.stat().st_size if target.exists() else 0
            if have >= total:
                break
            try:
                with self.client.stream(
                    "GET", f"/job/{self.job}/result", headers={"Range": f"bytes={have}-"} if have else {}
                ) as resp:
                    if resp.status_code not in (200, 206):
                        raise CloudRunError(f"result download failed: HTTP {resp.status_code} {resp.read()[:200]!r}")
                    mode, said = ("ab" if resp.status_code == 206 else "wb"), 0.0
                    with target.open(mode) as fh:
                        for block in resp.iter_bytes(1 << 20):
                            fh.write(block)
                            if time.monotonic() - said > 1.0:
                                said = time.monotonic()
                                self._say("meshing", f"Downloading results: {_pct(fh.tell(), total)}")
            except httpx.TransportError:
                time.sleep(2 * (attempt + 1))
        if not target.exists() or target.stat().st_size != total:  # the cloud keeps the zip until restart
            raise CloudRunError("the results download did not complete; check the connection and START again")
        with zipfile.ZipFile(target) as zf:
            for name in zf.namelist():
                if name.startswith("/") or ".." in Path(name).parts:
                    raise CloudRunError(f"unsafe path in the results zip: {name}")
            zf.extractall(self.run_root)
        target.unlink()

    def _call(self, method: str, url: str, resume: bool = False, **kwargs: Any) -> dict[str, Any]:
        """One request with retries on network errors; a resumable upload restarts at the server's size."""
        for attempt in range(RETRIES):
            try:
                resp = self.client.request(method, url, **kwargs)
            except httpx.TransportError as exc:
                if attempt == RETRIES - 1:
                    raise CloudRunError(f"cannot reach the cloud node ({exc}); is the notebook still running?") from exc
                time.sleep(2 * (attempt + 1))
                continue
            if resume and resp.status_code == 409 and (m := re.search(r"resume from (\d+)", resp.text)):
                return {"size": int(m.group(1))}
            if resp.status_code in (401, 403):
                raise CloudRunError("the cloud token was refused; paste the URL + token from the notebook again")
            if resp.status_code == 404:
                raise CloudRunError(f"{url}: not found; is the notebook on the latest V3R branch?")
            if not resp.is_success:
                raise CloudRunError(f"{url}: HTTP {resp.status_code} {resp.text[:300]}")
            return cast(dict[str, Any], resp.json())
        raise CloudRunError(f"{url}: no answer")

    def _say(self, state: str, text: str) -> None:
        self.channel.send(PipelineStatusMessage(state, 0, 0, 0, 0, 0, 0, "relative", text))


def _pct(done: int, total: int) -> str:
    return f"{done / 2**20:.0f} / {total / 2**20:.0f} MB ({100 * done / max(total, 1):.0f}%)"


def _move_paths(value: Any, cloud_root: str, local_root: Path) -> Any:
    """Return value with every string under the cloud run folder moved under the local one."""
    if isinstance(value, str) and cloud_root and value.startswith(cloud_root):
        return str(local_root / value[len(cloud_root) :].lstrip("/"))
    if isinstance(value, dict):
        return {k: _move_paths(v, cloud_root, local_root) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_paths(v, cloud_root, local_root) for v in value]
    return value

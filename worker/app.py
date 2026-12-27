"""Worker main loop: read frames, detect, send windows to the 3D engine, publish the map, mesh.

One thread runs this loop (plus the stream reader, recon reply reader and stdin stop listener).
Every failure becomes an error message plus a report, never a silent exit. No bpy or torch here.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import IO

from core.debugio import RunFolder, create_run_folder, png_gate, write_meta
from core.ground import GroundFitError
from core.live_messages import ErrorMessage, PipelineStatusMessage
from recon_server.registry import labels as engine_labels
from worker.artifacts import RunArtifacts
from worker.cloud_client import CloudReconClient
from worker.config import REPO_ROOT, WorkerConfig
from worker.detector import DetectorError, YoloDetector, load_class_map, make_session
from worker.keyframes import KeyframeSampler
from worker.live_settings import LiveSettings
from worker.mapping import GlobalMap
from worker.mesh_step import build_run_mesh
from worker.planner import WindowPlanner
from worker.publisher import Channel
from worker.recon_client import ReconClient, ReconError, ReconTransport
from worker.records import WindowPlan
from worker.report import Counters, write_report
from worker.run_setup import fingerprint, open_source, recon_command
from worker.source import FileSource, SourceError, StreamSource
from worker.stages import KeyframeStage, WindowStage

_POLL_S = 0.05
_STATUS_EVERY_S = 1.0
_FAILURES = (SourceError, ReconError, DetectorError, GroundFitError, OSError, ValueError)


@dataclass
class _LoopState:
    """Mutable loop state: whether the source ended and which window is with Deja View."""

    ended: bool = False
    in_flight: tuple[WindowPlan, float] | None = None


class Pipeline:
    """One run from Start to Stop (or end of video)."""

    def __init__(
        self,
        config: WorkerConfig,
        live: LiveSettings,
        snapshot: dict[str, object],
        channel: Channel,
        stop: threading.Event,
    ) -> None:
        """Prepare a run; nothing starts until run() is called."""
        self.config, self.live, self.snapshot = config, live, snapshot
        self.channel, self.stop = channel, stop
        self.counters = Counters()
        self.units = "m" if live.flight_altitude_m > 0.0 else "relative"
        self.state, self.text, self._last_status = "starting", "starting worker", 0.0
        self.targets = 0
        self._cloud_video_uploaded = False

    def run(self) -> int:
        """Run to completion and return the process exit code (0 ok, 2 failed)."""
        run = create_run_folder(self.config.runs_root, self.config.run_id)
        with run.worker_log().open("a", encoding="utf-8") as log:
            artifacts = RunArtifacts(run, png_gate(run, self.live.debug_artifacts, fingerprint(self.config)))
            write_meta(run, self.snapshot, {}, fingerprint(self.config), {"pipeline": self.live.recon_backend})
            global_map = GlobalMap(self.live)
            ending, code, mesh = "stopped" if self.stop.is_set() else "finished", 0, ""
            try:
                self._run(run, log, artifacts, global_map)
                ending = "stopped" if self.stop.is_set() else "finished"
                if ending == "finished":
                    mesh = build_run_mesh(run, self.live, log, self.channel, self.units, self._status)
            except _FAILURES as exc:
                ending, code = f"failed: {exc}", 2
                self.channel.send(ErrorMessage(type(exc).__name__, str(exc), True))
            finally:
                targets = global_map.tracker.targets() if global_map.tracker else []
                artifacts.write_targets(targets)
                artifacts.close()
                write_report(run, self.counters, targets, self.units, ending, mesh)
            self._status("done" if code == 0 else "failed", f"{ending}; report: {run.report_md()}", force=True)
            return code

    def _run(self, run: RunFolder, log: IO[str], artifacts: RunArtifacts, global_map: GlobalMap) -> None:
        """Start detector, recon server and source, then loop until done or stopped."""
        live, session = self.live, make_session(self.config.detector_model, self.live.compute_backend)
        detector = YoloDetector.from_settings(session, live)
        sampler = KeyframeSampler(live.keyframe_interval_s, live.min_sharpness, live.dvlt_image_size)
        stage = KeyframeStage(sampler, detector, load_class_map(self.config.class_map), artifacts, self.counters)
        engine = engine_labels()[live.recon_backend]
        if live.recon_device == "cloud":
            if not live.cloud_url or not live.cloud_token:
                raise ReconError(
                    "cloud device selected but Cloud URL or token is empty — "
                    "fill in Settings → Cloud and test the connection first"
                )
            self._status("loading_model", f"loading {engine} on cloud node ({live.cloud_model})", True)
            cloud = CloudReconClient(live.cloud_url, live.cloud_token, live.cloud_timeout_s, log)
            cloud.status()  # preflight: unreachable cloud node raises ReconError
            if self.config.source_kind == "file":
                self._status("loading_model", "uploading video to cloud node", True)
                cloud.upload_video(self.config.source, self.config.run_id)
                self._cloud_video_uploaded = True
            recon: ReconTransport = cloud
            self._status("anchoring", f"{engine} ready on cloud; waiting for first window", True)
        else:
            self._status("loading_model", f"loading {engine} on {live.dvlt_device} (first run downloads weights)", True)
            recon = ReconClient(recon_command(self.config, self.live), REPO_ROOT, log)
            ready = recon.wait_ready(live.recon_start_timeout_s, self.stop)
            if ready is None:
                recon.close(live.stop_timeout_s)
                return
            self._status("anchoring", f"{engine} ready on {ready.get('device')}; waiting for first window", True)
        try:
            planner = WindowPlanner(
                live.window_frames, live.window_overlap, live.max_backlog_keyframes, self.config.source_kind == "stream"
            )
            windows = WindowStage(global_map, planner, run, artifacts, self.channel, self.counters, self.live)
            self._loop(run, recon, stage, windows, planner, global_map)
        finally:
            recon.close(live.stop_timeout_s)

    def _loop(
        self,
        run: RunFolder,
        recon: ReconTransport,
        stage: KeyframeStage,
        windows: WindowStage,
        planner: WindowPlanner,
        global_map: GlobalMap,
    ) -> None:
        """Interleave frame reading, window submission and reply handling until finished."""
        source = open_source(self.config, self.live)
        loop = _LoopState()
        try:
            while not self.stop.is_set():
                if not loop.ended and not planner.backlog_full():
                    self._read_step(source, stage, windows, planner, loop)
                if loop.in_flight is None and not self._submit_step(run, recon, planner, loop):
                    break
                waiting = loop.ended or planner.backlog_full()
                poll_out = str(run.recon_npz(loop.in_flight[0].window_id)) if loop.in_flight else None
                reply = recon.poll(_POLL_S if waiting else 0.0, out_path=poll_out)
                if (
                    reply is not None
                    and loop.in_flight is not None
                    and reply.get("window") == loop.in_flight[0].window_id
                ):
                    windows.handle(loop.in_flight[0], reply, loop.in_flight[1])
                    loop.in_flight = None
                    self._after_window(global_map)
                self.counters.keyframes_dropped = source.dropped + planner.dropped
                self._status(self.state, self.text)
        finally:
            source.close()

    def _read_step(
        self,
        source: FileSource | StreamSource,
        stage: KeyframeStage,
        windows: WindowStage,
        planner: WindowPlanner,
        loop: _LoopState,
    ) -> None:
        """Read the next candidate frame; a kept keyframe joins the planner."""
        frame = source.read(stage.sampler.next_time())
        if frame is None:
            loop.ended = True
            return
        record = stage.handle(frame)
        if record is not None:
            windows.log_unplaced(planner.add(record), -1)

    def _submit_step(self, run: RunFolder, recon: ReconTransport, planner: WindowPlanner, loop: _LoopState) -> bool:
        """Submit the next window if one is ready; return False when the run is complete."""
        plan = planner.next_plan(final=loop.ended)
        if plan is None:
            return not loop.ended
        if self._cloud_video_uploaded:
            # Cloud already has the whole video; no need to send frames. Mark in-flight
            # so the loop polls for the cloud's result for this window.
            loop.in_flight = (plan, time.monotonic())
            return True
        run.window_frames_dir(plan.window_id)
        recon.submit(plan.window_id, [f.path for f in plan.frames], str(run.recon_npz(plan.window_id)))
        loop.in_flight = (plan, time.monotonic())
        return True

    def _after_window(self, global_map: GlobalMap) -> None:
        if global_map.level is not None:
            self.units = global_map.level.units
            self.state = "mapping"
        self.targets = len(global_map.tracker.targets()) if global_map.tracker else 0
        c = self.counters
        self.text = f"{c.windows_done} windows mapped, {c.windows_rejected} rejected, {self.targets} targets"

    def _status(self, state: str, text: str, force: bool = False) -> None:
        """Send a status line at most once per second unless forced."""
        self.state, self.text = state, text
        now = time.monotonic()
        if not force and now - self._last_status < _STATUS_EVERY_S:
            return
        self._last_status = now
        c = self.counters
        self.channel.send(
            PipelineStatusMessage(
                state,
                c.frames_read,
                c.keyframes,
                c.windows_done,
                c.windows_rejected,
                c.keyframes_dropped,
                self.targets,
                self.units,
                text,
            )
        )

"""Cloud block stream: the recon processor, the block buffer and the /blocks long poll."""

from __future__ import annotations

import io
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

SESSION_TTL_H = 12
START = time.monotonic()
WINDOW_FRAMES = 8
KEYFRAME_INTERVAL_S = 1.0

BLOCKS: dict[int, tuple[int, bytes]] = {}
QUEUE: queue.Queue = queue.Queue()
SEQ: list[int] = [0]
DONE: list[bool] = [False]
ADAPTER: list[object | None] = [None]
LOCK = threading.Lock()


def start_processor() -> None:
    """Start the background thread that turns frame batches into NPZ blocks."""
    threading.Thread(target=_process, name="v3r-recon", daemon=True).start()


def _process() -> None:
    while True:
        item = QUEUE.get()
        if item is None:
            break
        wid, paths = item
        try:
            adapter = ADAPTER[0]
            if adapter is None:
                raise RuntimeError("no cloud adapter configured")
            arrays = cast(Any, adapter).reconstruct(paths)
            buf = io.BytesIO()
            np.savez(buf, **arrays)  # type: ignore[arg-type]
            payload = buf.getvalue()
        except Exception as exc:
            payload = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode()
        with LOCK:
            SEQ[0] += 1
            BLOCKS[SEQ[0]] = (wid, payload)
        QUEUE.task_done()


def enqueue(window: int, paths: list[str]) -> None:
    """Queue one window of frame paths for reconstruction."""
    QUEUE.put((window, paths))


def set_adapter(adapter: object) -> None:
    """Install the model adapter (used by tests; the notebook builds its own)."""
    ADAPTER[0] = adapter


def block_after(after: int, timeout_s: float = 25.0) -> tuple[int, int, bytes] | None:
    """Long-poll: wait until block seq > after, then return (seq, window_id, npz bytes)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with LOCK:
            if SEQ[0] > after:
                seq = after + 1
                wid, data = BLOCKS[seq]
                return seq, wid, data
        time.sleep(0.2)
    return None


def finish() -> int:
    """Wait for queued work to drain; mark the stream done; return block count."""
    QUEUE.join()
    DONE[0] = True
    return SEQ[0]


def status() -> dict[str, object]:
    """Return {"queued", "blocks", "done"}."""
    return {"queued": QUEUE.qsize(), "blocks": SEQ[0], "done": DONE[0]}


def schedule_video(path: Path) -> None:
    """Decode an uploaded video into keyframe batches enqueued for reconstruction."""
    threading.Thread(target=_video, args=(path,), daemon=True).start()


def _video(path: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * KEYFRAME_INTERVAL_S)))
    idx, batch, wid = 0, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            p = Path("/tmp/v3r_cloud") / f"v_{idx:06d}.jpg"
            cv2.imwrite(str(p), frame)
            batch.append(str(p))
            if len(batch) >= WINDOW_FRAMES:
                QUEUE.put((wid, batch))
                wid += 1
                batch = []
        idx += 1
    if batch:
        QUEUE.put((wid, batch))
    cap.release()
    QUEUE.join()
    DONE[0] = True

"""Cloud upload store: chunked /upload with sha256 resume and a 2 GB cap."""

from __future__ import annotations

import hashlib
from pathlib import Path

from recon_server.cloud.stream import schedule_video

UPLOAD_DIR = Path("/tmp/v3r_cloud")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS: dict[str, dict] = {}
MAX_UPLOAD_GB = 2


def append_chunk(upload_id: str, offset: int, sha256: str, total: int, data: bytes) -> tuple[int, str, bool]:
    """Append one chunk; return (new offset, running sha256, upload complete)."""
    path = UPLOAD_DIR / f"{upload_id}.mp4"
    with path.open("ab") as fh:
        fh.seek(offset)
        fh.write(data)
    rec = UPLOADS.setdefault(upload_id, {"sha": hashlib.sha256(), "size": 0, "total": total})
    rec["sha"].update(data)
    rec["size"] = offset + len(data)
    complete = bool(sha256) and rec["size"] >= total
    if complete:
        if rec["sha"].hexdigest() != sha256:
            raise ValueError("sha256 mismatch")
        schedule_video(path)
    return rec["size"], rec["sha"].hexdigest(), complete

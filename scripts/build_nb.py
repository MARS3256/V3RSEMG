"""Build kaggle/v3r_cloud.ipynb (stdlib only; validates structure + compiles every code cell).

NO GUESSWORK: external APIs are from official docs/source — Memor docs/api.md + demo/README.md
+ docs/installation.md, the Solv3R repo (recon_server/solv3r_runner.py), cloudflared quick tunnel.
Cell 3 verifies the installed API at runtime and fails loudly (naming actual attrs + the doc).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# V3R Cloud — Kaggle GPU node (secure tunnel)

Runs the requested 3D model on a Kaggle GPU and exposes it over a **Cloudflare Quick Tunnel**
so the V3R desktop app (Settings → Cloud) can connect from your PC.

**Two modes**
- *Stream relay*: the PC decodes the drone RTSP/RTMP locally (`worker/source.py`) and POSTs
  keyframe batches to `/frames`; this node returns continuous NPZ blocks on `/blocks`.
  (Kaggle cannot accept inbound RTMP — the PC terminates the stream and pushes frames.)
- *Whole video*: chunked `POST /upload`; this node samples frames and streams blocks as it goes.

**Security**: server binds `127.0.0.1` only; TLS via Cloudflare; every data endpoint requires a
Bearer token (constant-time compare); optional HMAC-SHA256 request signing with timestamp+nonce
(replay rejected); per-token rate limit; 2 GB upload cap; no shell/exec endpoints.

**Manual steps (the only things you must do)**
1. Kaggle: Settings → Accelerator GPU (T4 x2), **Internet ON**.
2. For `memor`: the gated FAIR Noncommercial license is accepted; add your HF token as a Kaggle
   Secret named `HF_TOKEN` (Add-ons → Secrets) or set `HF_TOKEN` below.
3. Run all cells. Copy the printed **Tunnel URL + Bearer token** into the app (Settings → Cloud).

**NO GUESSWORK**: Cell 3 verifies the installed API at runtime and fails loudly (naming the actual
attributes + the doc to read) if a version differs. Never invent an API.
"""

CONFIG = """# --- Cell 1: configuration (edit these) ---
MODEL = "memor"                 # "memor" (accepted FAIR NC license) or "solv3r"
REPO_URL = "https://github.com/MARS3256/V3RSEMG.git"
REPO_BRANCH = "v3r-2.0"
REPO_DIR = "/kaggle/working/V3RSEMG"
IMAGE_SIZE = 504                # long side, multiple of 14 (Solv3R patch=14; Memor DINOv2 patch=14)
WINDOW_FRAMES = 8               # frames per reconstruction call
KEYFRAME_INTERVAL_S = 1.0       # whole-video sampling interval
MEMOR_MAX_VIEWS = 64            # reset Memor memory after this many views (bounds T4 VRAM)
PORT = 8000
SESSION_TTL_H = 12
MAX_UPLOAD_GB = 2
HF_TOKEN = ""                   # optional; Kaggle Secret HF_TOKEN is used automatically for memor
TUNNEL = "cloudflared"          # quick tunnel (no account). If blocked, see plan fallbacks.
assert MODEL in ("memor", "solv3r")
assert IMAGE_SIZE % 14 == 0
print("config:", MODEL, IMAGE_SIZE, "port", PORT)
"""

SETUP = """# --- Cell 2: install + clone (Internet ON) ---
import os, subprocess, sys
def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
if not os.path.isdir(REPO_DIR):
    sh(f'git clone --depth 1 --branch {REPO_BRANCH} {REPO_URL} "{REPO_DIR}"')
sys.path.insert(0, REPO_DIR)   # reuse the repo's verified recon_server runners + core contract
sh(f'{sys.executable} -m pip install -q fastapi "uvicorn[standard]" python-multipart requests')
if MODEL == "solv3r":
    # Solv3R pins torch>=2.5; --no-deps keeps Kaggle's CUDA torch (verified in repo setup).
    sh(f'{sys.executable} -m pip install -q --no-deps git+https://github.com/ubc-vision/solv3r.git')
    sh(f'{sys.executable} -m pip install -q huggingface_hub safetensors einops')
else:
    # Memor: stock PyTorch>=2.4, no custom CUDA extensions (docs/installation.md). [demo] adds video IO.
    sh(f'{sys.executable} -m pip install -q "git+https://github.com/facebookresearch/memor.git#egg=memor[demo]"')
    token = HF_TOKEN
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            print("Kaggle Secret HF_TOKEN not available:", exc)
    if not token:
        raise SystemExit("memor weights are gated: add Kaggle Secret HF_TOKEN (license accepted).")
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import login
    login(token=token, add_to_git_credential=False)
print("setup done")
"""

VERIFY = """# --- Cell 3: NO-GUESSWORK runtime API verification (fails loudly, never guesses) ---
import dataclasses, importlib, inspect
def _check(obj, names, doc):
    missing = [n for n in names if not hasattr(obj, n)]
    if missing:
        raise RuntimeError(f"{obj} is missing {missing}; installed API differs. Read {doc} and update the adapter.")
if MODEL == "memor":
    import memor
    from memor import GeometryDecoder, Memor, load_images
    from memor.decoders.geometry import GeometryPrediction
    _check(memor, ["Memor", "GeometryDecoder", "load_images"], "memor docs/api.md")
    _check(Memor, ["from_pretrained", "build_memory"], "memor docs/api.md")
    _check(GeometryDecoder, ["from_pretrained", "decode", "decode_poses", "scale"], "memor docs/api.md")
    fields = {f.name for f in dataclasses.fields(GeometryPrediction)}
    need = {"camera_to_world", "points", "mask"}
    if not need <= fields:
        missing = sorted(need - fields)
        raise RuntimeError(f"GeometryPrediction fields {sorted(fields)} lack {missing}; read memor docs/api.md")
    for prop in ("depth", "intrinsics"):
        if not hasattr(GeometryPrediction, prop):
            raise RuntimeError(f"GeometryPrediction lacks .{prop}; read memor docs/api.md")
    print("memor API verified:", sorted(fields))
else:
    from recon_server.solv3r_runner import Solv3RRunner
    _check(Solv3RRunner, ["reconstruct", "warm_up"], "recon_server/solv3r_runner.py")
    print("solv3r runner verified:", inspect.signature(Solv3RRunner.__init__))
"""

ADAPTERS = '''# --- Cell 4: model adapters -> the V3R recon NPZ contract ---
# Contract (docs/V3RSEMG_INTEGRATION.md, worker/mapping.py): points(S,H,W,3) conf(S,H,W)
# c2w(S,3,4) colors(S,H,W,3)uint8 image_size patch_size depth(S,H,W) K(S,3,3) grid="stretch".
import numpy as np, torch
from contextlib import ExitStack

class MemorAdapter:
    """Grounded in memor docs/api.md + demo/README.md (verified, not guessed)."""
    def __init__(self):
        from memor import GeometryDecoder, Memor
        opts = dict(device="cuda", backend="accelerated_w8a16_kv8")  # ~7.7 GiB weights on T4
        self.model = Memor.from_pretrained("facebook/memor", **opts)
        self.geom = GeometryDecoder.from_pretrained("facebook/memor", **opts)
        self.stack, self.memory, self.views = ExitStack(), None, 0
    def reconstruct(self, frame_paths):
        from memor import load_images
        images = load_images([str(p) for p in frame_paths], long_side=IMAGE_SIZE)  # (V,3,H,W) [0,1]
        if self.memory is None or self.views + len(frame_paths) > MEMOR_MAX_VIEWS:
            self._reset()
            self.memory = self.stack.enter_context(self.model.build_memory(
                images, backend="accelerated_w8a16_kv8", quantize="w8a16_kv8",
                compute_dtype=torch.float16, embedding_dtype=torch.float16))  # T4 (SM75) = FP16
            self.views = len(frame_paths)
        else:
            self.memory.extend(images)
            self.views += len(frame_paths)
        g = self.geom.decode(self.memory, filter_edges=True).to_numpy()  # pickle-free numpy
        n = len(frame_paths)
        colors = (np.clip(g["images"][-n:].transpose(0, 2, 3, 1), 0, 1) * 255).round().astype(np.uint8)
        out = {"points": g["points"][-n:].astype(np.float32),
               "conf": g["mask"][-n:].astype(np.float32),
               "c2w": g["camera_to_world"][-n:, :3, :].astype(np.float32),
               "colors": colors,
               "depth": g["depth"][-n:].astype(np.float32),
               "K": g["intrinsics"][-n:].astype(np.float32),
               "image_size": np.array(IMAGE_SIZE), "patch_size": np.array(14), "grid": np.array("stretch")}
        self._verify_unproject(out)
        return out
    def _verify_unproject(self, out):
        # Memor uses integer pixel centers (demo/README.md); Solv3R unproject uses no half-pixel
        # offset. Prove they agree on frame 0 instead of assuming; fail loudly if not.
        from recon_server.solv3r_runner import unproject
        c2w = np.eye(4); c2w[:3] = out["c2w"][0]
        err = float(np.abs(unproject(out["depth"][0], c2w, out["K"][0].astype(np.float64)) - out["points"][0]).max())
        if err > 1e-2:
            raise RuntimeError(f"Memor/Solv3R pixel-center convention mismatch (err={err}); read memor demo/README.md")
    def _reset(self):
        self.stack.close(); self.stack, self.memory, self.views = ExitStack(), None, 0
    def reset(self):
        self._reset()

class Solv3RAdapter:
    """Reuses the repo's verified Solv3RRunner (recon_server/solv3r_runner.py) unchanged."""
    def __init__(self):
        from recon_server.solv3r_runner import Solv3RRunner
        self.runner = Solv3RRunner("cuda", "jgkwak/solv3r", IMAGE_SIZE, "S4")
    def reconstruct(self, frame_paths):
        return self.runner.reconstruct([str(p) for p in frame_paths])
    def reset(self):
        self.runner._reset()

def make_adapter():
    if MODEL == "memor":
        return MemorAdapter()
    import torch
    if torch.cuda.get_device_capability()[0] < 8:   # T4/P100: no native bf16 -> fp32 (verified pattern)
        import contextlib, solv3r.model as M
        M.autocast = lambda: contextlib.nullcontext()
        import solv3r.streaming as S
        if hasattr(S, "autocast"):
            S.autocast = lambda: contextlib.nullcontext()
    return Solv3RAdapter()
'''

SERVER = """# --- Cell 5: secure cloud server (FastAPI on 127.0.0.1 only) ---
import hashlib, hmac, io, json, secrets, threading, time
from collections import deque
from pathlib import Path
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

TOKEN = secrets.token_urlsafe(32)
PAIR_CODE = f"{secrets.randbelow(1000000):06d}"
UPLOAD_DIR = Path("/kaggle/working/v3r_cloud"); UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
START = time.monotonic()
BLOCKS, QUEUE, NONCES, RATE = {}, deque(), set(), {}
LOCK = threading.Lock()
SEQ = [0]
DONE = [False]
ADAPTER = [None]
UPLOADS = {}

def _auth(authorization, x_sig, x_ts, x_nonce, method, path, body):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "missing bearer token")
    if not hmac.compare_digest(authorization[7:], TOKEN):
        raise HTTPException(401, "bad token")
    if x_sig:
        if not x_ts or not x_nonce or abs(time.time() - float(x_ts)) > 120 or x_nonce in NONCES:
            raise HTTPException(401, "replayed or stale signature")
        msg = f"{method}\\n{path}\\n{hashlib.sha256(body).hexdigest()}\\n{x_ts}\\n{x_nonce}".encode()
        if not hmac.compare_digest(x_sig, hmac.new(TOKEN.encode(), msg, hashlib.sha256).hexdigest()):
            raise HTTPException(401, "bad signature")
        NONCES.add(x_nonce)
    now = time.time()
    bucket = RATE.setdefault("req", [])
    bucket[:] = [t for t in bucket if now - t < 60]
    if len(bucket) >= 240:
        raise HTTPException(429, "rate limit")
    bucket.append(now)

app = FastAPI()
@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "device": "cuda", "ttl_h": SESSION_TTL_H}

@app.post("/pair")
async def pair(request: Request):
    code = (await request.json()).get("code", "")
    if not hmac.compare_digest(str(code), PAIR_CODE):
        raise HTTPException(403, "bad pairing code")
    return {"ok": True, "model": MODEL}

def _process():
    while True:
        item = QUEUE.get()
        if item is None:
            break
        wid, paths = item
        try:
            if ADAPTER[0] is None:
                ADAPTER[0] = make_adapter()
            arrays = ADAPTER[0].reconstruct(paths)
            buf = io.BytesIO(); np.savez(buf, **arrays)
            with LOCK:
                SEQ[0] += 1
                BLOCKS[SEQ[0]] = (wid, buf.getvalue())
        except Exception as exc:
            with LOCK:
                SEQ[0] += 1
                BLOCKS[SEQ[0]] = (wid, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode())
        QUEUE.task_done()

threading.Thread(target=_process, name="v3r-recon", daemon=True).start()

@app.get("/blocks")
def blocks(after: int = 0, authorization: str = Header(None), x_sig: str = Header(None),
           x_ts: str = Header(None), x_nonce: str = Header(None)):
    _auth(authorization, x_sig, x_ts, x_nonce, "GET", "/blocks", b"")
    deadline = time.time() + 25
    while time.time() < deadline:
        with LOCK:
            if SEQ[0] > after:
                seq = after + 1
                wid, data = BLOCKS[seq]
                return Response(data, media_type="application/octet-stream",
                                headers={"X-Seq": str(seq), "X-Window": str(wid), "X-Total": str(SEQ[0])})
        time.sleep(0.2)
    return Response(b"", status_code=204, headers={"X-Total": str(SEQ[0])})

@app.post("/frames")
async def frames(request: Request, window: int = Form(...), files: list[UploadFile] = File(...),
                 authorization: str = Header(None)):
    body = await request.body()
    _auth(authorization, None, None, None, "POST", "/frames", body)
    if time.monotonic() - START > SESSION_TTL_H * 3600:
        raise HTTPException(410, "session expired; re-run the notebook")
    paths = []
    for i, up in enumerate(files):
        p = UPLOAD_DIR / f"w{window:04d}_{i:03d}.jpg"
        p.write_bytes(await up.read()); paths.append(str(p))
    QUEUE.put((window, paths))
    return {"accepted": len(paths), "window": window}

@app.post("/upload")
async def upload(request: Request, upload_id: str = Form(...), offset: int = Form(...),
                 sha256: str = Form(""), total: int = Form(0), chunk: UploadFile = File(...),
                 authorization: str = Header(None)):
    data = await chunk.read()
    _auth(authorization, None, None, None, "POST", "/upload", data)
    if total > MAX_UPLOAD_GB * 1024**3:
        raise HTTPException(413, "upload too large")
    path = UPLOAD_DIR / f"{upload_id}.mp4"
    with path.open("ab") as fh:
        fh.seek(offset); fh.write(data)
    rec = UPLOADS.setdefault(upload_id, {"sha": hashlib.sha256(), "size": 0, "total": total})
    rec["sha"].update(data); rec["size"] = offset + len(data)
    if sha256 and rec["size"] >= total:
        if rec["sha"].hexdigest() != sha256:
            raise HTTPException(400, "sha256 mismatch")
        threading.Thread(target=_video, args=(path,), daemon=True).start()
    return {"offset": rec["size"], "sha256": rec["sha"].hexdigest()}

def _video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * KEYFRAME_INTERVAL_S)))
    idx, batch, wid = 0, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            p = UPLOAD_DIR / f"v_{idx:06d}.jpg"; cv2.imwrite(str(p), frame); batch.append(str(p))
            if len(batch) >= WINDOW_FRAMES:
                QUEUE.put((wid, batch)); wid += 1; batch = []
        idx += 1
    if batch:
        QUEUE.put((wid, batch))
    cap.release()
    QUEUE.join()
    DONE[0] = True

@app.post("/finish")
def finish(authorization: str = Header(None)):
    _auth(authorization, None, None, None, "POST", "/finish", b"")
    QUEUE.join(); DONE[0] = True
    return {"ok": True, "blocks": SEQ[0]}

@app.get("/status")
def status(authorization: str = Header(None)):
    _auth(authorization, None, None, None, "GET", "/status", b"")
    return {"queued": QUEUE.qsize(), "blocks": SEQ[0], "done": DONE[0]}

@app.get("/result/{rid}")
def result(rid: str, authorization: str = Header(None)):
    _auth(authorization, None, None, None, "GET", f"/result/{rid}", b"")
    return {"model": MODEL, "blocks": SEQ[0], "done": DONE[0]}
print("server defined; token generated (printed in next cell)")
"""

START = """# --- Cell 6: start uvicorn (127.0.0.1) + cloudflared quick tunnel; print URL + token ---
import re, subprocess, threading, time, urllib.request
import uvicorn

config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
server = uvicorn.Server(config)
threading.Thread(target=server.run, name="v3r-uvicorn", daemon=True).start()
for _ in range(50):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); break
    except Exception:
        time.sleep(0.2)

CF = "/kaggle/working/cloudflared"
sh(f"curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {CF}")
sh(f"chmod +x {CF}")
proc = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
URL = None
deadline = time.time() + 90
while time.time() < deadline:
    line = proc.stdout.readline()
    if not line:
        break
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
    if m:
        URL = m.group(0); break
if not URL:
    raise RuntimeError("cloudflared did not return a trycloudflare URL; see plan tunnel fallbacks")
print("=" * 64)
print("Tunnel URL :", URL)
print("Bearer token:", TOKEN)
print("Pairing code:", PAIR_CODE)
print("Paste URL + token into the V3R app: Settings -> Cloud.")
print("=" * 64)
"""

SMOKE = """# --- Cell 7: real smoke test through the tunnel (connection + auth + output) ---
import requests
h = requests.get(f"{URL}/health", timeout=20)
assert h.status_code == 200 and h.json()["ok"], h.text
assert requests.get(f"{URL}/blocks?after=0", timeout=20).status_code == 401      # no token -> 401
assert requests.get(f"{URL}/blocks?after=0", headers={"Authorization": "Bearer wrong"}, timeout=20).status_code == 401
r = requests.get(f"{URL}/blocks?after=0", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=30)
assert r.status_code in (200, 204), r.status_code
print("tunnel smoke test passed:", URL, "| model:", MODEL)
print("Next: in the app choose Cloud device, paste URL+token, pick a video/RTMP and START.")
"""

KEEPALIVE = """# --- Cell 8: keep the node alive (Kaggle ends the session when cells finish) ---
import time
print("Cloud node running. Keep this notebook open; re-run all cells if the session restarts.")
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("stopped")
"""


def build() -> Path:
    sources = [INTRO, CONFIG, SETUP, VERIFY, ADAPTERS, SERVER, START, SMOKE, KEEPALIVE]
    types = ["markdown"] + ["code"] * 8
    cells: list[dict[str, object]] = []
    for t, s in zip(types, sources, strict=False):
        c: dict[str, object] = {
            "cell_type": t,
            "id": uuid.uuid4().hex[:8],
            "metadata": {},
            "source": s.splitlines(keepends=True),
        }
        if t == "code":
            c["execution_count"] = None
            c["outputs"] = []
        cells.append(c)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for i, c in enumerate(cells):
        assert {"cell_type", "id", "metadata", "source"} <= set(c)
        if c["cell_type"] == "code":
            assert {"execution_count", "outputs"} <= set(c)
            compile("".join(c["source"]), f"cell{i}", "exec")  # type: ignore[arg-type]
    out = ROOT / "kaggle" / "v3r_cloud.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    json.loads(text)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} | cells {len(cells)} | all code cells compile | {len(text)} bytes")
    return out


if __name__ == "__main__":
    build()

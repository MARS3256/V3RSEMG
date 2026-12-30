"""Build kaggle/v3r-cloud.ipynb (stdlib only; validates the structure and compiles every code cell).

    python scripts/build_nb.py

The notebook clones this repository and serves recon_server/cloud/app.py (the same code the tests
run), so the server never drifts from the repo. Two modes:
  * Full run (video files): the app uploads the video once, the node runs the whole V3R pipeline
    (`python -m worker`) on its GPU and the app downloads the finished run folder.
  * Stream relay (live RTMP/RTSP): the PC decodes the stream and posts frame windows to /frames.
"""

# ruff: noqa: E501  (notebook cell text keeps its own line lengths)
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# V3R Cloud — GPU node for the V3R app (Kaggle or Google Colab)

Runs the **whole V3R pipeline** (Solv3R 3D, YOLO detection, textured mesh, dense 3D scene) on a
free cloud GPU and connects it to the V3R desktop app through a **Cloudflare quick tunnel**.

**How a video run works**
1. In the app, choose **Device → Cloud tunnel**, paste the URL + token from Cell 6, pick a video, START.
2. The app uploads the video **once**. This notebook runs exactly the same V3R code as your PC,
   on the GPU (same frames, same windows, same results).
3. The app downloads one results zip and opens it like a normal run (map, targets, 3D view, Blender).

Live streams use the relay mode: the PC decodes the stream and sends frame windows here.

**Before you run**
- **Kaggle:** Settings → Accelerator **GPU T4** (or P100), **Internet ON**.
- **Colab:** Runtime → Change runtime type → **T4 GPU**.
- Then **Run all**. Keep this tab open while you use the app (closing it stops the node).

**Security:** the server listens on 127.0.0.1 only; Cloudflare gives HTTPS; every data request
needs the Bearer token printed in Cell 6. There are no shell/exec endpoints.
"""

PYTHON = """# --- Cell 0: check the runtime (tested on Python 3.11 to 3.13; needs a CUDA GPU) ---
import os, shutil, subprocess, sys
if sys.version_info < (3, 11):
    raise SystemExit(f"Python {sys.version.split()[0]} is too old: pick a runtime with Python 3.11 or newer")
if sys.version_info >= (3, 14):
    print("note: V3R was tested on Python 3.11 to 3.13; on this newer version a package may be missing")
gpu = shutil.which("nvidia-smi")
if gpu is None:
    raise SystemExit("No GPU: Kaggle -> Settings -> Accelerator GPU T4;  Colab -> Runtime -> Change runtime type -> T4 GPU")
print(subprocess.run([gpu, "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout)
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
print("Python", sys.version.split()[0], "| work folder", WORK)
"""

CONFIG = """# --- Cell 1: configuration (edit these) ---
MODEL = "solv3r"                 # stream relay model: "solv3r" or "memor" (full runs use the app's choice)
REPO_URL = "https://github.com/MARS3256/V3RSEMG.git"
REPO_BRANCH = "v3r-4"
REPO_DIR = f"{WORK}/V3RSEMG"
IMAGE_SIZE = 504                # stream relay: long side, multiple of 14
MEMOR_MAX_VIEWS = 64            # stream relay with memor: reset memory after this many views
PORT = 8000
HF_TOKEN = ""                   # only for memor (gated); a Kaggle Secret HF_TOKEN is used automatically
assert MODEL in ("memor", "solv3r") and IMAGE_SIZE % 14 == 0
print("config:", MODEL, "| branch", REPO_BRANCH)
"""

SETUP = """# --- Cell 2: clone the repo + install (Internet ON). Safe to re-run. ---
import os, subprocess, sys
def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
if os.path.isdir(REPO_DIR):
    sh(f'git -C "{REPO_DIR}" fetch --depth 1 origin {REPO_BRANCH} && git -C "{REPO_DIR}" reset --hard FETCH_HEAD')
else:
    sh(f'git clone --depth 1 --branch {REPO_BRANCH} {REPO_URL} "{REPO_DIR}"')
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)
pip = f"{sys.executable} -m pip install -q"
# The worker, mesher and showcase (same packages as 1_SETUP.bat, with CUDA instead of DirectML).
sh(f'{pip} fastapi "uvicorn[standard]" python-multipart httpx requests "opencv-python-headless<5" scipy pillow '
   'open3d huggingface_hub safetensors einops')
sh(f"{pip} onnxruntime-gpu || {pip} onnxruntime")      # detection: CUDA when it loads, CPU otherwise
# --no-deps keeps the notebook's CUDA torch. Solv3R's package file says Python <3.13, but its code and
# our runner tests pass on 3.13 (Colab's version), so that label is ignored.
sh(f"{pip} --no-deps --ignore-requires-python git+https://github.com/ubc-vision/solv3r.git")
if MODEL == "memor":
    sh(f'{pip} "git+https://github.com/facebookresearch/memor.git#egg=memor[demo]"')
    token = HF_TOKEN
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            print("Kaggle Secret HF_TOKEN not available:", exc)
    if not token:
        raise SystemExit("memor weights are gated: add the HF_TOKEN secret (license accepted).")
    os.environ["HF_TOKEN"] = token
print("setup done")
"""

VERIFY = """# --- Cell 3: verify the GPU stack and download the Solv3R weights now (not during your first run) ---
import subprocess, sys
check = ("import torch, solv3r, open3d, cv2, onnxruntime as ort; "
         "assert torch.cuda.is_available(), 'torch has no CUDA'; "
         "print('torch', torch.__version__, '|', torch.cuda.get_device_name(0)); "
         "print('open3d', open3d.__version__, '| ORT', ort.get_available_providers())")
subprocess.run([sys.executable, "-c", check], check=True, cwd=REPO_DIR)
subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; print('weights in', s('jgkwak/solv3r'))"],
               check=True, cwd=REPO_DIR)
from recon_server.solv3r_runner import Solv3RRunner
assert hasattr(Solv3RRunner, "reconstruct"), "recon_server/solv3r_runner.py changed; update the stream adapter"
print("GPU stack OK")
"""

ADAPTERS = r'''# --- Cell 4: model adapters -> the V3R recon NPZ contract ---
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

SERVER = """# --- Cell 5: the V3R cloud server from the repo (recon_server/cloud), on 127.0.0.1 only ---
import os
os.environ.setdefault("V3R_JOBS_ROOT", f"{WORK}/v3r_jobs")     # full runs: inputs, run folders, result zips
from recon_server.cloud import app as cloud_app, auth as cloud_auth

class LazyAdapter:
    \"\"\"Stream relay only: load the model on the first window, so full runs keep the GPU to themselves.\"\"\"
    def __init__(self):
        self.model = None
    def reconstruct(self, paths):
        if self.model is None:
            self.model = make_adapter()
        return self.model.reconstruct(paths)

cloud_app.set_model(MODEL)
cloud_app.set_adapter(LazyAdapter())
app = cloud_app.app
TOKEN = cloud_auth.TOKEN
print("server ready: full runs (/job/...) + stream relay (/frames)")
"""

TUNNEL = """# --- Cell 6: start the server + Cloudflare tunnel. COPY the URL + token into the app. Safe to re-run. ---
import gc, re, socket, subprocess, threading, time, urllib.request
import uvicorn

for o in gc.get_objects():                       # stop an older server from a previous run of this cell
    if isinstance(o, uvicorn.Server):
        o.should_exit = True
time.sleep(1.5)
subprocess.run("pkill -f 'cloudflared tunnel' || true", shell=True)
time.sleep(0.5)

def _free(p):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) != 0
while not _free(PORT):
    PORT += 1

server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
threading.Thread(target=server.run, name="v3r-uvicorn", daemon=True).start()
for _ in range(50):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); break
    except Exception:
        time.sleep(0.2)
else:
    raise RuntimeError("the server did not start")

CF = f"{WORK}/cloudflared"
subprocess.run(f"rm -f {CF}", shell=True, check=True)
sh(f"curl -fsSL --retry 3 https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {CF}")
sh(f"chmod +x {CF}")
proc = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
URL, deadline = None, time.time() + 90
while time.time() < deadline:
    line = proc.stdout.readline()
    if not line:
        break
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
    if m:
        URL = m.group(0); break
if not URL:
    raise RuntimeError("cloudflared gave no URL; re-run this cell")
TUNNEL_LOG = []
threading.Thread(target=lambda: [TUNNEL_LOG.append(x.rstrip()) for x in proc.stdout], daemon=True).start()
for _ in range(60):                              # the URL is printed before the tunnel is really connected
    if any("Registered tunnel connection" in x for x in TUNNEL_LOG):
        print("tunnel connected"); break
    time.sleep(1)
else:
    print("tunnel not connected yet; last log lines:", *TUNNEL_LOG[-8:], sep="\\n")
print("=" * 70)
print("Cloud URL   :", URL)
print("Bearer token:", TOKEN)
print("App: Device -> Cloud tunnel, paste both, Test connection, choose a video, START.")
print("=" * 70)
"""

SMOKE = """# --- Cell 7: smoke test through the tunnel (reachable, token required, full-run routes present) ---
# Asks Cloudflare DNS first: looking the new name up too early makes this machine remember "not found".
import requests, time
host, h, last = URL.split("//")[1], None, "the new address is not in DNS yet"
deadline = time.time() + 180
while h is None and time.time() < deadline:
    try:
        dns = requests.get("https://cloudflare-dns.com/dns-query", params={"name": host, "type": "A"},
                           headers={"accept": "application/dns-json"}, timeout=10).json()
        if dns.get("Answer"):
            reply = requests.get(f"{URL}/health", timeout=20)
            if reply.status_code == 200:
                h = reply; break
            last = f"HTTP {reply.status_code}"
    except (requests.RequestException, ValueError) as exc:
        last = type(exc).__name__
    time.sleep(5)
if h is None:                                     # do not stop Run all: the PC may reach the tunnel anyway
    print("Not reachable from this notebook yet:", last)
    print(f"Open {URL}/health in your PC browser. If it shows ok:true, the app will work.")
    print("If not, re-run Cell 6 (you get a new URL), then this cell.")
else:
    assert h.json().get("full_run"), h.text
    assert requests.get(f"{URL}/job/x/status", timeout=20).status_code == 401
    r = requests.get(f"{URL}/job/x/status", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=20)
    assert r.status_code == 404, r.text           # unknown job, but the route and the token work
    print("tunnel OK:", URL)
"""

KEEPALIVE = """# --- Cell 8: keep the node alive (Kaggle/Colab end the session when cells finish) ---
import time
print("Cloud node running. Keep this tab open; re-run all cells if the session restarts (new URL + token).")
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("stopped")
"""


DIRECT_INTRO = """# V3R direct run: one video on a free cloud GPU, no tunnel

**Google Colab**
1. Upload `yolo_rescue.onnx` (from your `V3R-4/models` folder) and your video to **Google Drive** (My Drive, not in a folder).
2. Runtime -> Change runtime type -> **T4 GPU**, then **Run all**. Allow Google Drive when asked: the notebook reads
   those two files and saves `V3R_result_....zip` next to them. It touches nothing else.

**Kaggle:** add the two files with **Add Input -> Upload**, choose GPU T4 and Internet ON, then Run all. The result is under Output.
"""

DIRECT_FILES = """# --- Step 1: find the two files (nothing is installed until they are found) ---
VIDEO = "disaster.mp4"          # the video's file name
ANIMALS = True                  # False = people, boats, vehicles only (rocky places: rocks look like animals)
import glob, os, shutil, sys, time
if shutil.which("nvidia-smi") is None:
    raise SystemExit("No GPU: Colab -> Runtime -> Change runtime type -> T4 GPU;  Kaggle -> Settings -> Accelerator GPU T4")
KAGGLE = os.path.isdir("/kaggle/working")
if KAGGLE:
    WORK, INPUT, SAVE = "/kaggle/working", "/kaggle/input", "/kaggle/working"
else:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK, INPUT = "/content", "/content/drive/MyDrive"
    SAVE = INPUT

def find(pattern):
    hits = glob.glob(f"{INPUT}/{pattern}") or glob.glob(f"{INPUT}/{'**' if KAGGLE else '*'}/{pattern}", recursive=KAGGLE)
    if not hits:
        raise SystemExit(f"{pattern} not found in {INPUT}. Upload it, wait until it has finished, then run this cell again.")
    local = f"{WORK}/v3r_in_{os.path.basename(hits[0])}"
    shutil.copy(hits[0], local)
    print(f"found {hits[0]}  ({os.path.getsize(local) / 2**20:.1f} MB)")
    return local

detector, video = find("yolo_rescue*.onnx"), find(VIDEO)
REPO_URL, REPO_BRANCH, REPO_DIR = "https://github.com/MARS3256/V3RSEMG.git", "v3r-4", f"{WORK}/V3RSEMG"
MODEL = "solv3r"
"""

DIRECT_RUN = """# --- Step 3: run V3R on this GPU and save the result ---
import os
os.environ.setdefault("V3R_JOBS_ROOT", f"{WORK}/v3r_jobs")
from recon_server.cloud import jobs
start, name = time.time(), time.strftime("run_%Y%m%d_%H%M%S")
job = jobs.get_job(name, create=True)
shutil.copy(detector, job.root / jobs.INPUTS["detector"])
shutil.copy(video, job.root / jobs.INPUTS["video"])
if not ANIMALS:
    import json
    classes = json.load(open(f"{REPO_DIR}/worker/rescue_classes.json", encoding="utf-8"))
    classes["labels"] = {word: kind for word, kind in classes["labels"].items() if kind != "animal"}
    json.dump(classes, open(job.root / jobs.INPUTS["class_map"], "w", encoding="utf-8"))
jobs.start(job, {"recon_backend": "solv3r", "solv3r_preset": "L4", "dvlt_image_size": 504, "window_frames": 8,
                 "keyframe_interval_s": 1.0, "debug_artifacts": "on", "splat_mode": "points"})
seen, last = 0, ""
while job.state not in ("done", "failed"):
    time.sleep(2)
    for m in jobs.messages_after(job, seen):
        seen += 1
        text = m.get("text") or m.get("message") or ""
        if text and text != last:
            last = text; print(f"[{time.time() - start:5.0f}s] {text}", flush=True)
print(f"finished: {job.state}, exit code {job.exit_code}, {time.time() - start:.0f} seconds {job.error}")
if job.exit_code != 0:
    print((job.root / "worker.stderr.log").read_text()[-3000:])
if job.state == "done":
    out = shutil.copy(job.root / "result.zip", f"{SAVE}/V3R_result_{name}.zip")
    print("RESULT SAVED:", out, f"({os.path.getsize(out) / 2**20:.0f} MB)")
"""


def _cell(kind: str, source: str) -> dict[str, object]:
    cell: dict[str, object] = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def build(intro: str, codes: list[str]) -> dict[str, object]:
    """Return a notebook; every code cell must compile."""
    for index, source in enumerate(codes):
        compile(source, f"<cell {index}>", "exec")
    return {
        "cells": [_cell("markdown", intro), *(_cell("code", s) for s in codes)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebooks = {
        "v3r-cloud.ipynb": (INTRO, [PYTHON, CONFIG, SETUP, VERIFY, ADAPTERS, SERVER, TUNNEL, SMOKE, KEEPALIVE]),
        "v3r-direct.ipynb": (DIRECT_INTRO, [DIRECT_FILES, SETUP.replace("Cell 2", "Step 2"), DIRECT_RUN]),
    }
    for name, (intro, codes) in notebooks.items():
        out = ROOT / "kaggle" / name
        out.write_text(json.dumps(build(intro, codes), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main()

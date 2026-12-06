"""Kaggle script-kernel entrypoint (2x T4, headless).

Push with:  kaggle kernels push -p kaggle -t 3600 --accelerator NvidiaTeslaT4
Results are written to /kaggle/working/out (the only folder that survives the session).

Set FRAMES to a Kaggle dataset path (e.g. /kaggle/input/<slug>/...) or leave empty to
use the bundled sample. Installs missing deps once (needs enable_internet=true).
"""
from __future__ import annotations

import glob
import os
import sys
import zipfile


def _find_pkg_dir(root: str) -> str | None:
    """Return the dir that CONTAINS a v3rsemg/ package (bounded-depth walk)."""
    root = root.rstrip("/")
    for dirpath, dirs, files in os.walk(root):
        if dirpath[len(root):].count(os.sep) > 5:
            dirs[:] = []
            continue
        if "v3rsemg" in dirs and os.path.isfile(os.path.join(dirpath, "v3rsemg", "__init__.py")):
            return dirpath
        if os.path.basename(dirpath) == "v3rsemg" and "__init__.py" in files:
            return os.path.dirname(dirpath)
    return None


def _resolve_pkg() -> str | None:
    # 1) an already-extracted v3rsemg/ dir anywhere under the input mounts
    #    (classic /kaggle/input/<slug>/ AND newer /kaggle/input/datasets/<owner>/<slug>/)
    for base in ("/kaggle/input",):
        if os.path.isdir(base):
            hit = _find_pkg_dir(base)
            if hit:
                sys.path.insert(0, hit)
                return hit
    # 2) a v3rsemg.zip -> extract to /kaggle/working and search
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        if os.path.basename(z) != "v3rsemg.zip":
            continue
        dst = "/kaggle/working/_pkg"
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(dst)
        hit = _find_pkg_dir(dst)
        if hit:
            sys.path.insert(0, hit)
            return hit
    return None


def _diag() -> None:
    print("[diag] cwd", os.getcwd(), flush=True)
    base = "/kaggle/input"
    if not os.path.isdir(base):
        print("[diag] MISSING", base, flush=True)
        return
    for dirpath, dirs, files in os.walk(base):
        if dirpath[len(base):].count(os.sep) > 3:
            dirs[:] = []
            continue
        print("[diag]", dirpath, "dirs=", dirs[:8], "files=", files[:8], flush=True)


_diag()
_PKG_DIR = _resolve_pkg()
print("[diag] pkg =", _PKG_DIR, flush=True)


def _bootstrap() -> None:
    import importlib
    import subprocess

    def pip(*args: str) -> None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=False)

    for mod, spec in {"open3d": "open3d", "skimage": "scikit-image", "lpips": "lpips",
                      "trimesh": "trimesh", "point_cloud_utils": "point_cloud_utils"}.items():
        try:
            importlib.import_module(mod)
        except Exception:
            print(f"[bootstrap] pip install {spec}", flush=True)
            pip(spec)
    try:
        importlib.import_module("solv3r")
    except Exception:
        print("[bootstrap] pip install solv3r (ignore py-version pin)", flush=True)
        pip("--ignore-requires-python", "git+https://github.com/ubc-vision/solv3r.git")
    try:
        importlib.import_module("vksr")
    except Exception:
        dst = "/tmp/vksr"
        if not os.path.isdir(dst):
            print("[bootstrap] git clone vksr (best-effort)", flush=True)
            subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/mweiherer/vksr.git", dst], check=False)
        if os.path.isdir(dst):
            sys.path.insert(0, dst)
        pip("faiss-cpu")


def _synthetic_clip(out_dir: str, n: int = 12, H: int = 280, W: int = 504) -> str:
    """Write a tiny synthetic clip (a moving textured plane) so the smoke run needs no dataset."""
    import numpy as np
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    tex = rng.integers(0, 255, (H, W, 3), np.uint8)
    for t in range(n):
        img = np.full((H, W, 3), 30, np.uint8)
        off = int(round(20 * np.sin(t / n * 2 * np.pi)))
        img[:, max(0, off):W + min(0, off)] = tex[:, max(0, -off):W - max(0, off)]
        Image.fromarray(img).save(os.path.join(out_dir, f"{t:05d}.png"))
    return out_dir


def main() -> None:
    _bootstrap()
    from v3rsemg.config import Config
    from v3rsemg.pipeline import run_all

    cfg = Config(preset="t4")
    cfg.out_dir = "/kaggle/working/out"
    cfg.cache_dir = "/kaggle/working/cache/frames"
    frames = os.environ.get("FRAMES", "").strip()
    if not frames:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(os.path.dirname(here))
        sample = os.path.join(_PKG_DIR or here, "sample.mp4")
        if not os.path.isfile(sample):
            sample = os.path.join(here, "sample.mp4")
        if not os.path.isfile(sample):
            sample = os.path.join(root, "data", "samples", "sample.mp4")
        frames = sample if os.path.isfile(sample) else _synthetic_clip("/kaggle/working/frames")
    print(f"[kaggle] cfg={cfg.summary()} frames={frames}", flush=True)
    methods = tuple(m for m in os.environ.get("METHODS", "M4,M3,M2").split(",") if m)
    print(f"[kaggle] methods={methods}", flush=True)
    results, df = run_all(cfg, frames, methods=methods, device="cuda", do_cap=False)
    print("\n[kaggle] ledger:\n", df.to_string(), flush=True)
    df.to_csv("/kaggle/working/ledger.csv", index=False)
    print("[kaggle] complete", flush=True)


if __name__ == "__main__":
    main()
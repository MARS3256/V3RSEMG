"""Kaggle script-kernel entrypoint: Solv3R -> TSDF volumetric mesh -> full-res texture.

Push with:  kaggle kernels push -p kaggle_tsdf -t 3600 --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import glob
import os
import sys
import zipfile


def _find_pkg_dir(root: str) -> str | None:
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
    for base in ("/kaggle/input",):
        if os.path.isdir(base):
            hit = _find_pkg_dir(base)
            if hit:
                sys.path.insert(0, hit)
                return hit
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

    for mod, spec in {"open3d": "open3d", "skimage": "scikit-image", "lpips": "lpips"}.items():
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


def _even_video_frames(path: str, n: int, out_dir: str) -> list[str]:
    import glob as _g
    import subprocess

    os.makedirs(out_dir, exist_ok=True)
    for f in _g.glob(os.path.join(out_dir, "*.png")):
        os.remove(f)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    try:
        dur = float(probe.stdout.strip())
    except ValueError:
        dur = n / 30.0
    fps = max(n / max(dur, 1e-3), 1e-3)
    subprocess.run(["ffmpeg", "-y", "-i", path, "-vf", f"fps={fps:.6f}",
                    os.path.join(out_dir, "%05d.png")], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(_g.glob(os.path.join(out_dir, "*.png")))[:n]


def main() -> None:
    _bootstrap()
    from v3rsemg.config import Config
    from v3rsemg.bundle import run_frontend
    from v3rsemg.tsdf_fusion import run_tsdf

    cfg = Config(preset="t4")
    cfg.out_dir = "/kaggle/working/out"
    cfg.cache_dir = "/kaggle/working/cache/frames"
    cfg.voxel_size = float(os.environ.get("VOXEL", 0.1))
    cfg.depth_trunc = float(os.environ.get("DEPTH_TRUNC", 200.0))
    print(f"[tsdf] voxel={cfg.voxel_size} depth_trunc={cfg.depth_trunc}", flush=True)
    frames_src = os.environ.get("FRAMES", "").strip()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    sample = os.path.join(_PKG_DIR or here, "sample.mp4")
    if not os.path.isfile(sample):
        sample = os.path.join(here, "sample.mp4")
    if not os.path.isfile(sample):
        sample = os.path.join(root, "data", "samples", "sample.mp4")
    frames_src = frames_src or sample
    print(f"[tsdf] frames={frames_src}", flush=True)

    # Evenly-sample 48 frames across the whole clip (not first-N).
    import tempfile, glob as _g
    tmp = tempfile.mkdtemp()
    paths = _even_video_frames(frames_src, cfg.max_frames, tmp)
    print(f"[tsdf] even-sampled {len(paths)} frames", flush=True)

    _, res, imgs = run_frontend(paths, cfg, device="cuda")
    from PIL import Image
    colors = (imgs.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).contiguous().numpy()
    bundle = [dict(fid=i, color=colors[i], depth=res.depth[i], c2w=res.c2w[i],
                   K=res.intrinsics[i], conf=res.depth_conf[i]) for i in range(res.c2w.shape[0])]

    # Full-res frames for texture projection.
    full_dir = os.path.join(cfg.out_dir, "frames_full")
    full_paths = _even_video_frames(frames_src, cfg.max_frames, full_dir)
    print(f"[tsdf] full-res frames={len(full_paths)}", flush=True)

    mesh, info = run_tsdf(bundle, full_paths, cfg, os.path.join(cfg.out_dir, "tsdf"))
    print(f"[tsdf] done faces={info['n_faces']} watertight={info['watertight']} "
          f"unassigned={info['unassigned']} mean_inc={info['mean_incidence']:.3f}", flush=True)
    print(f"[tsdf] -> {cfg.out_dir}/tsdf/mesh.glb", flush=True)


if __name__ == "__main__":
    main()
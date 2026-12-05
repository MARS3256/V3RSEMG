"""Run the Solv3R frontend once over a clip and cache a per-frame BUNDLE npz.

Per-frame bundle (the shared input for every method, guaranteeing apples-to-apples):
  color (H,W,3) uint8, depth (h,w) float32 metres, extrinsic (4,4) cam->world,
  K (3,3) pixels, conf (h,w) in [0,1].
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch


def _to_uint8_hwc(imgs01: torch.Tensor) -> np.ndarray:
    return (imgs01.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).contiguous().numpy()


def _even_video_frames(path: str, n: int, out_dir: str) -> list[str]:
    """Extract n EVENLY-SPACED frames (by timestamp) from a video via ffmpeg.

    The naive ``list_images(max_images=n)`` takes the FIRST n frames (~1 s of a
    drone clip) -> degenerate baseline. Even spacing covers the whole capture.
    """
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


def run_frontend(frames, cfg, model=None, device: str = "cuda"):
    """frames: a folder/video path or a (S,3,h,w) tensor in [0,1]. -> (model, res, imgs01)."""
    from solv3r.images import list_images, load_images
    from solv3r.model import Solv3R
    from solv3r.streaming import StreamingSolver

    if model is None:
        model = Solv3R.from_pretrained(device=device)
    if torch.is_tensor(frames):
        imgs = frames
    elif isinstance(frames, (list, tuple)):
        imgs = load_images(list(frames))
    elif os.path.isfile(frames) and frames.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        import tempfile

        d = tempfile.mkdtemp()
        paths = _even_video_frames(frames, cfg.max_frames, d)
        print(f"[bundle] even-sampled {len(paths)} frames across the whole clip", flush=True)
        imgs = load_images(paths)
    else:
        imgs = load_images(list_images(frames, max_images=cfg.max_frames))
    solver = StreamingSolver(model, cfg.stream_preset, depth=cfg.depth)
    for t in range(imgs.shape[0]):
        solver.push(imgs[t])
    return model, solver.result(), imgs


def save_bundle(res, imgs01: torch.Tensor, cfg, out_dir: str | None = None) -> dict:
    out_dir = out_dir or cfg.cache_dir
    os.makedirs(out_dir, exist_ok=True)
    colors = _to_uint8_hwc(imgs01)
    T = int(res.c2w.shape[0])
    H, W = colors.shape[1:3]
    depth = res.depth if res.depth is not None else np.zeros((T, H, W), np.float32)
    conf = res.depth_conf if res.depth_conf is not None else np.ones((T, H, W), np.float32)
    for f in range(T):
        np.savez_compressed(
            os.path.join(out_dir, f"{f:05d}.npz"),
            color=colors[f],
            depth=depth[f].astype(np.float32),
            extrinsic=res.c2w[f].astype(np.float32),
            K=res.intrinsics[f].astype(np.float32),
            conf=conf[f].astype(np.float32),
        )
    meta = dict(T=T, H=int(H), W=int(W), ms_per_frame=float(res.ms_per_frame),
                stream_preset=cfg.stream_preset, depth=bool(cfg.depth),
                refreshed=[bool(x) for x in res.refreshed])
    with open(os.path.join(out_dir, "bundle_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def load_bundle(cache_dir: str) -> list[dict]:
    frames = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        d = np.load(p)
        frames.append(dict(fid=int(os.path.basename(p)[:5]), color=d["color"], depth=d["depth"],
                           extrinsic=d["extrinsic"], K=d["K"], conf=d["conf"]))
    if not frames:
        raise FileNotFoundError(f"no bundle npz in {cache_dir}")
    return frames
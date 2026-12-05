"""Frontend adapters (VGGT, pi3, DA3) -> shared schema {points,colors,c2w,K,depth}.

APIs verified from each repo README (Dec 2026):
  VGGT: load_and_preprocess_images(paths) -> model(images) -> {world_points,extrinsic,intrinsic,depth}
  pi3 : Pi3X.from_pretrained("yyfz233/Pi3X")(imgs[None]) -> {points,camera_poses}
  DA3 : DepthAnything3.from_pretrained("depth-anything/DA3-LARGE-1.1").inference(paths)
        -> {depth,extrinsics(w2c 3x4),intrinsics}
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

REGISTRY = ["vggt", "pi3", "da3"]


def _save_frames(frames, d):
    from PIL import Image

    os.makedirs(d, exist_ok=True)
    paths = []
    for f in frames:
        p = os.path.join(d, f"{f['fid']:05d}.png")
        Image.fromarray(f["color"]).save(p)
        paths.append(p)
    return paths


def _dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _K_from_hw(H, W):
    return np.array([[W / 2.0, 0, W / 2.0], [0, H / 2.0, H / 2.0], [0, 0, 1.0]])


def run_vggt(frames, device="cuda"):
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images

    paths = _save_frames(frames, tempfile.mkdtemp())
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    imgs = load_and_preprocess_images(paths).to(device)
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=_dtype()):
            preds = model(imgs)
    S = len(frames)
    pts = np.asarray(preds["world_points"].float().cpu()).reshape(S, -1, 3)
    ext = np.asarray(preds["extrinsic"].float().cpu()).reshape(S, 4, 4)  # OpenCV w2c
    c2w = np.linalg.inv(ext)
    K = np.asarray(preds["intrinsic"].float().cpu()).reshape(S, 3, 3)
    depth = np.asarray(preds["depth"].float().cpu()) if "depth" in preds else None
    cols = np.zeros((S, pts.shape[1], 3), np.uint8)
    return dict(points=pts, colors=cols, c2w=c2w, K=K, depth=depth)


def run_pi3(frames, device="cuda"):
    from pi3.models.pi3x import Pi3X

    model = Pi3X.from_pretrained("yyfz233/Pi3X").to(device).eval()
    a = np.stack([f["color"] for f in frames]).astype(np.float32) / 255.0
    imgs = torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=_dtype()):
            res = model(imgs[None])
    N, H, W = len(frames), imgs.shape[2], imgs.shape[3]
    pts = np.asarray(res["points"][0].float().cpu()).reshape(N, -1, 3)
    c2w = np.asarray(res["camera_poses"][0].float().cpu()).reshape(N, 4, 4)
    K = np.tile(_K_from_hw(H, W)[None], (N, 1, 1))
    cols = np.zeros((N, pts.shape[1], 3), np.uint8)
    return dict(points=pts, colors=cols, c2w=c2w, K=K, depth=None)


def run_da3(frames, device="cuda"):
    from depth_anything_3.api import DepthAnything3

    paths = _save_frames(frames, tempfile.mkdtemp())
    model = DepthAnything3.from_pretrained("depth-anything/DA3-LARGE-1.1").to(device)
    pred = model.inference(paths)
    depth = np.asarray(pred.depth, np.float32)            # (N,H,W)
    ext = np.asarray(pred.extrinsics, np.float32)         # (N,3,4) w2c
    K = np.asarray(pred.intrinsics, np.float32)           # (N,3,3)
    N, H, W = depth.shape
    w2c = np.tile(np.eye(4), (N, 1, 1))
    w2c[:, :3, :] = ext
    c2w = np.linalg.inv(w2c)
    ys, xs = np.mgrid[0:H, 0:W]
    x = (xs[None] + 0.5 - K[:, 0, 2][:, None, None]) / K[:, 0, 0][:, None, None] * depth
    y = (ys[None] + 0.5 - K[:, 1, 2][:, None, None]) / K[:, 1, 1][:, None, None] * depth
    pc = np.stack([x, y, depth], -1).reshape(N, -1, 3)
    pts = np.einsum("nji,nkj->nki", c2w[:, :3, :3], pc) + c2w[:, None, :3, 3]
    cols = np.zeros((N, pts.shape[1], 3), np.uint8)
    return dict(points=pts, colors=cols, c2w=c2w, K=K, depth=depth)


RUNNERS = {"vggt": run_vggt, "pi3": run_pi3, "da3": run_da3}


def run(name: str, frames, device="cuda"):
    return RUNNERS[name](frames, device)
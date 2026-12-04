"""Frontend adapters (VGGT, pi3, DA3) -> shared schema {points,colors,c2w,K,depth}.

Each adapter runs the model on the frames and returns point clouds + cameras so the
comparison is apples-to-apples with our point-cloud output. API signatures follow each
repo README; if a key is missing the adapter raises a clear error (cell fails -> try
another model/dataset).
"""
from __future__ import annotations

import numpy as np
import torch

REGISTRY = ["vggt", "pi3", "da3"]


def _stack_images(frames):
    a = np.stack([f["color"] for f in frames]).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()


def _extract(preds, hw):
    """Pull points/colors/cameras from a model's preds dict (common key variants)."""
    S, H, W = hw
    pts = preds.get("world_points", preds.get("points"))
    if pts is None:
        raise KeyError(f"no world_points/points in preds keys={list(preds)}")
    pts = np.asarray(pts).reshape(S, -1, 3)
    cols = np.asarray(preds.get("world_points_colors",
              preds.get("colors", np.zeros((S, H, W, 3))))).reshape(S, -1, 3)
    c2w = preds.get("extrinsic", preds.get("c2w", preds.get("pose")))
    if c2w is None:
        raise KeyError(f"no extrinsic/c2w/pose in preds keys={list(preds)}")
    c2w = np.asarray(c2w).reshape(S, 4, 4)
    K = np.asarray(preds.get("intrinsic", preds.get("K",
          np.tile(np.array([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1]])[None], (S, 1, 1)))))
    depth = preds.get("depth")
    return dict(points=pts, colors=cols, c2w=c2w, K=K, depth=depth)


def run_vggt(frames, device="cuda"):
    from vggt.models.vggt import VGGT

    m = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    imgs = _stack_images(frames).to(device)
    with torch.no_grad():
        preds = m(imgs)
    return _extract(preds, (len(frames), imgs.shape[2], imgs.shape[3]))


def run_pi3(frames, device="cuda"):
    from pi3.models.pi3 import Pi3

    m = Pi3.from_pretrained("yyfz/Pi3").to(device).eval()
    imgs = _stack_images(frames).to(device)
    with torch.no_grad():
        preds = m.infer(imgs)
    return _extract(preds, (len(frames), imgs.shape[2], imgs.shape[3]))


def run_da3(frames, device="cuda"):
    from depth_anything_3.api import DepthAnything3

    m = DepthAnything3.from_pretrained("depth-anything/DA3-L").to(device).eval()
    imgs = _stack_images(frames).to(device)
    with torch.no_grad():
        preds = m.infer(imgs)
    return _extract(preds, (len(frames), imgs.shape[2], imgs.shape[3]))


RUNNERS = {"vggt": run_vggt, "pi3": run_pi3, "da3": run_da3}


def run(name: str, frames, device="cuda"):
    return RUNNERS[name](frames, device)
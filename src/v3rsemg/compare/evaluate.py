"""Evaluate a result by output type -> flat metric dict (official metrics).

Point cloud / mesh -> geom (Chamfer, acc, comp, F1, NC, Hausdorff) via metrics_official.
Pose -> pose_metrics (ATE, RPE trans/rot).  Depth -> depth_metrics (AbsRel, delta1).
"""
from __future__ import annotations

import numpy as np

from ..metrics_official import depth_metrics, geom, pose_metrics


def eval_pointcloud(result, gt, tau=0.05):
    P = np.asarray(result["points"]).reshape(-1, 3)
    G = gt["points_gt"]
    if G is None:
        raise ValueError("no points_gt for point-cloud eval")
    return {"output": "pointcloud", **geom(P, G, tau=tau)}


def eval_mesh(result, gt, tau=0.05):
    G = gt.get("mesh_gt")
    if G is None:
        raise ValueError("no mesh_gt for mesh eval")
    return {"output": "mesh", **geom(result["mesh"], G, tau=tau)}


def eval_pose(result, gt):
    G = gt["c2w_gt"]
    if G is None:
        raise ValueError("no c2w_gt for pose eval")
    return {"output": "pose", **pose_metrics(np.asarray(result["c2w"]), G)}


def eval_depth(result, gt):
    G = gt["depth_gt"]
    if G is None or result.get("depth") is None:
        raise ValueError("no depth for depth eval")
    pred = np.asarray(result["depth"], np.float64)
    G = np.asarray(G, np.float64)
    if G.shape != pred.shape:
        from PIL import Image

        G = np.stack([np.asarray(Image.fromarray(g.astype(np.float32)).resize(
            (pred.shape[2], pred.shape[1]), Image.NEAREST)) for g in G]).astype(np.float64)
    return {"output": "depth", **depth_metrics(pred, G)}


def evaluate(result, gt, tau=0.05):
    """Run every applicable metric for this result/gt pair; skip N/A with a note.

    If the frontend fell back to GT depth/poses (Solv3R OOM/failed), pose & depth
    metrics are meaningless (they would be ~0) -> skipped and flagged, never reported.
    """
    out = {}
    if result.get("fallback"):
        out["solv3r_fallback"] = True
    for fn, key in ((eval_pointcloud, "points_gt"), (eval_pose, "c2w_gt"), (eval_depth, "depth_gt")):
        if result.get("fallback") and fn in (eval_pose, eval_depth):
            out[f"{fn.__name__}_skipped"] = "solv3r fallback (GT used)"
            continue
        try:
            out.update(fn(result, gt, tau=tau) if fn is eval_pointcloud else fn(result, gt))
        except Exception as e:
            out[f"{fn.__name__}_err"] = str(e)
    if result.get("mesh") is not None and gt.get("mesh_gt") is not None:
        try:
            out.update(eval_mesh(result, gt, tau=tau))
        except Exception as e:
            out["eval_mesh_err"] = str(e)
    return out
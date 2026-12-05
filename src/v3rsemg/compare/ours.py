"""Our method (M4 + Δ2) as a comparison adapter -> shared schema + mesh.

Split into build_bundle (Solv3R once, cacheable) + run_ours_bundle (Δ1/Δ2 + M4),
so the runner can run Solv3R ONCE and reuse the bundle across every ours cell.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np


def build_bundle(frames, cfg, device="cuda"):
    """Run Solv3R on the frames -> (bundle, solv3r_ok). GT-depth fallback on failure."""
    try:
        from PIL import Image

        from v3rsemg.bundle import run_frontend

        d = tempfile.mkdtemp()
        paths = []
        for f in frames:
            p = os.path.join(d, f"{f['fid']:05d}.png")
            im = Image.fromarray(f["color"])
            w, h = im.size
            sc = cfg.long_side / max(w, h)
            if sc < 1.0:
                im = im.resize((max(14, int(w * sc)), max(14, int(h * sc))))
            im.save(p)
            paths.append(p)
        _, res, imgs = run_frontend(paths, cfg, device=device)
        colors = (imgs.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).contiguous().numpy()
        bundle = [dict(fid=i, color=colors[i], depth=res.depth[i], extrinsic=res.c2w[i],
                       K=res.intrinsics[i], conf=res.depth_conf[i]) for i in range(res.c2w.shape[0])]
        print("[ours] Solv3R predicted depth", flush=True)
        return bundle, True
    except Exception as e:
        print(f"[ours] Solv3R failed ({e}); GT-depth fallback", flush=True)
        bundle = [dict(fid=f["fid"], color=f["color"], depth=f["depth"], extrinsic=f["c2w"],
                       K=f["K"], conf=np.ones_like(f["depth"], np.float32)) for f in frames]
        return bundle, False


def run_ours_bundle(bundle, cfg, out_dir="/kaggle/working/out/ours"):
    """Δ1 (confidence) + Δ2 (learned prior) + sweep + M4 mesher on a precomputed bundle."""
    from v3rsemg.methods import m4_voxel

    r = m4_voxel.run(bundle, cfg, out_dir)
    mesh = r["mesh"]
    pts = np.asarray(mesh.sample_points_uniformly(cfg.sample_points).points)
    c2w = np.stack([b["extrinsic"] for b in bundle])
    K = np.stack([b["K"] for b in bundle])
    depth = np.stack([b["depth"] for b in bundle])
    return dict(points=pts[None], colors=np.zeros((1, len(pts), 3), np.uint8),
                c2w=c2w, K=K, depth=depth, mesh=mesh)


def run_ours(frames, cfg, device="cuda", out_dir="/kaggle/working/out/ours"):
    bundle, ok = build_bundle(frames, cfg, device=device)
    res = run_ours_bundle(bundle, cfg, out_dir)
    res["solv3r_ok"] = ok
    res["fallback"] = not ok
    return res
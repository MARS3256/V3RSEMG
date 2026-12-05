"""M4 - Coarse voxel occupancy + marching cubes + best-view colour (the fast floor).

The literal "voxelize the points" plan, made honest as the lower bound: conf-weighted
points -> coarse occupancy grid -> skimage marching cubes -> per-face best-view colour.
Always 4 GB / >=1 fps; lowest texture quality. Safety net if VKSR wiring slips.
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..ledger import ledger
from ..texture import StreamTex, save_preview
from ..v3r_writer import write_v3r


def _unproject(fr, stride: int, conf_tau: float):
    d, c, K, E = fr["depth"], fr["conf"], fr["K"], fr["extrinsic"]
    H, W = d.shape
    ys, xs = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
    z = d[ys, xs]
    ok = np.isfinite(z) & (z > 0) & (c[ys, xs] >= conf_tau)
    if not ok.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    z = z[ok]
    X = np.stack([(xs[ok] + 0.5 - K[0, 2]) / K[0, 0] * z,
                  (ys[ok] + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    P = X @ E[:3, :3].T + E[:3, 3]
    col = fr["color"][ys[ok], xs[ok]]
    return P, col


def run(frames, cfg, out_dir: str) -> dict:
    import open3d as o3d
    import skimage.measure as skm

    pts, cols = [], []
    conf_tau = cfg.conf_tau if getattr(cfg, "use_d1", True) else 0.0
    for fr in frames:
        P, C = _unproject(fr, stride=2, conf_tau=conf_tau)
        pts.append(P)
        cols.append(C)
        ledger("M4", fr["fid"], stage="P1_frontend", n_pts=len(P))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    C = np.concatenate(cols) if cols else np.zeros((0, 3), np.uint8)

    # Δ2 learned prior-mean denoise (offset accumulated points before voxelize)
    if getattr(cfg, "use_d2", True) and len(P) >= 8:
        try:
            from . import delta2_mlp

            model = delta2_mlp.train([P], epochs=10, device="cuda")
            P, _ = delta2_mlp.apply(model, P, device="cuda")
            ledger("M4", -1, stage="P1_frontend", delta2_used=True)
        except Exception as e:
            print(f"[M4] Δ2 skipped: {e}", flush=True)

    # robustness sweep: relative noise + subsample keep
    sig = float(getattr(cfg, "sweep_sigma", 0.0))
    keep = float(getattr(cfg, "sweep_keep", 1.0))
    if len(P) and (sig > 0 or keep < 1.0):
        if keep < 1.0:
            m = np.random.default_rng(0).random(len(P)) < keep
            P, C = P[m], C[m]
        if sig > 0:
            scale = float(np.median(np.abs(P - np.median(P, 0)))) + 1e-9
            P = P + np.random.default_rng(1).normal(0, sig * scale, P.shape)

    t0 = time.perf_counter()
    vox = cfg.voxel_size
    keys = np.round(P / vox).astype(np.int64)
    occ = np.unique(keys, axis=0)
    lo, hi = occ.min(0), occ.max(0)
    grid = np.zeros(tuple(hi - lo + 1), np.uint8)
    grid[tuple((occ - lo).T)] = 1
    verts, faces, normals, _ = skm.marching_cubes(grid.astype(np.float32), level=0.5)
    verts = (verts + lo) * vox
    solve_ms = (time.perf_counter() - t0) * 1e3

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts.astype(np.float64)),
        o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh.compute_vertex_normals()
    ledger("M4", -1, stage="P2_mesh", n_verts=len(verts), n_faces=len(faces),
           solve_ms=solve_ms, occupancy_fill=float(grid.mean()))

    tex = StreamTex(cfg.atlas_hw)
    for fr in frames:
        tex.update(mesh, fr["color"], fr["K"], fr["extrinsic"], fr["conf"])
    mesh = tex.apply_to_mesh(mesh)

    held = _heldout(frames, mesh, cfg)
    ledger("M4", -1, stage="P3_texture", texels=len(tex.best_score), **held)
    _emit("M4", frames, mesh, tex, cfg, out_dir, held)
    return dict(method="M4", mesh=mesh, held=held)


def _heldout(frames, mesh, cfg):
    if len(frames) <= cfg.holdout_every:
        return dict(psnr=float("nan"), ssim=float("nan"), lpips=float("nan"))
    import numpy as np

    tex = StreamTex(cfg.atlas_hw)
    # colour already baked; render held-out frames
    out = []
    for i in range(0, len(frames), cfg.holdout_every):
        fr = frames[i]
        out.append(tex.heldout(mesh, fr["extrinsic"], fr["K"], fr["color"], fr["color"].shape[:2]))
    k = lambda key: float(np.nanmean([o[key] for o in out]))
    return dict(psnr=k("psnr"), ssim=k("ssim"), lpips=k("lpips"))


def _emit(method, frames, mesh, tex, cfg, out_dir, held):
    import numpy as np

    cameras = [dict(fid=fr["fid"], extrinsic=np.asarray(fr["extrinsic"]).tolist(),
                    K=np.asarray(fr["K"]).tolist(), width=int(fr["color"].shape[1]),
                    height=int(fr["color"].shape[0])) for fr in frames]
    confidence = [dict(fid=fr["fid"], mean_conf=float(np.mean(fr["conf"]))) for fr in frames]
    write_v3r(out_dir, method=method, cfg=cfg, mesh=mesh, cameras=cameras,
              confidence=confidence, ledger_rows=None,
              manifest_extra=dict(heldout=held))
    save_preview(mesh, frames, os.path.join(out_dir, "preview.png"))
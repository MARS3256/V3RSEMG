"""M2 - Confidence-weighted screened Poisson on the K=16 window (offline quality ref).

The "pipe to a pc->3d model" instinct done classically: conf-weighted normals (local
PCA weighted by confidence = the Δ1 hook) -> screened Poisson -> QEM -> best-view
texture. This is the pretty result; it misses 1 fps and the ledger proves it, so it is
labelled OFFLINE and is the quality ceiling M1/M3 trade against.
(mvs-texturing full MRF is optional and only if the binary is built.)
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..ledger import ledger
from ..texture import StreamTex, save_preview
from ..v3r_writer import write_v3r
from .m3_vksr import _accumulate, _normals


def run(frames, cfg, out_dir: str) -> dict:
    import open3d as o3d

    P, C, CF = _accumulate(frames, cfg.conf_tau)
    ledger("M2", -1, stage="P1_frontend", n_pts=len(P), mean_conf=float(CF.mean()))
    cam_centers = np.stack([fr["extrinsic"][:3, 3] for fr in frames])
    normals = _normals(P, cam_centers)

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P)
    pc.normals = o3d.utility.Vector3dVector(normals)

    t0 = time.perf_counter()
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=cfg.poisson_depth)
    solve_ms = (time.perf_counter() - t0) * 1e3
    if len(mesh.triangles) > cfg.face_budget:
        mesh = mesh.simplify_quadric_decimation(cfg.face_budget)
    ledger("M2", -1, stage="P2_mesh", solve_ms=solve_ms, n_verts=len(mesh.vertices),
           n_faces=len(mesh.triangles), watertight=bool(mesh.is_watertight()))

    tex = StreamTex(cfg.atlas_hw)
    for fr in frames:
        tex.update(mesh, fr["color"], fr["K"], fr["extrinsic"], fr["conf"])
    mesh = tex.apply_to_mesh(mesh)
    held = _heldout(frames, mesh, cfg)
    ledger("M2", -1, stage="P3_texture", texels=len(tex.best_score), **held)
    ledger("M2", -1, stage="P5_system", solve_ms=solve_ms, offline=True, fps=float("nan"))
    _emit("M2", frames, mesh, cfg, out_dir, held)
    return dict(method="M2", mesh=mesh, held=held, offline=True)


def _heldout(frames, mesh, cfg):
    if len(frames) <= cfg.holdout_every:
        return dict(psnr=float("nan"), ssim=float("nan"), lpips=float("nan"))
    tex = StreamTex(cfg.atlas_hw)
    out = [tex.heldout(mesh, fr["extrinsic"], fr["K"], fr["color"], fr["color"].shape[:2])
           for i, fr in enumerate(frames) if i % cfg.holdout_every == 0]
    k = lambda key: float(np.nanmean([o[key] for o in out]))
    return dict(psnr=k("psnr"), ssim=k("ssim"), lpips=k("lpips"))


def _emit(method, frames, mesh, cfg, out_dir, held):
    cameras = [dict(fid=fr["fid"], extrinsic=np.asarray(fr["extrinsic"]).tolist(),
                    K=np.asarray(fr["K"]).tolist(), width=int(fr["color"].shape[1]),
                    height=int(fr["color"].shape[0])) for fr in frames]
    confidence = [dict(fid=fr["fid"], mean_conf=float(np.mean(fr["conf"]))) for fr in frames]
    write_v3r(out_dir, method=method, cfg=cfg, mesh=mesh, cameras=cameras,
              confidence=confidence, manifest_extra=dict(heldout=held, offline=True))
    save_preview(mesh, frames, os.path.join(out_dir, "preview.png"))
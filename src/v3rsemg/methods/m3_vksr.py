"""M3 - Neural-kernel mesher (VKSR, fixed-memory query chunking) + streaming texture.

The "we trained a model" route: backbone = VKSR (~0.95 GB peak) in chunked mode so it
fits 4 GB *with* Solv3R loaded. Optional Δ2 prior-mean MLP denoises/offsets points
before the solve. Texture = the same streaming best-view buffer as M1.
Falls back to M1's mesh if VKSR is unavailable (install failure is logged as a result).
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..cap4gb import cap_4gb, peak_torch_bytes
from ..ledger import ledger
from ..texture import StreamTex, save_preview
from ..v3r_writer import write_v3r
from . import delta2_mlp


def _accumulate(frames, conf_tau, stride=4):
    pts, cols, confs = [], [], []
    for fr in frames:
        d, c, K, E = fr["depth"], fr["conf"], fr["K"], fr["extrinsic"]
        H, W = d.shape
        ys, xs = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
        z = d[ys, xs]
        ok = np.isfinite(z) & (z > 0) & (c[ys, xs] >= conf_tau)
        if not ok.any():
            continue
        z = z[ok]
        X = np.stack([(xs[ok] + 0.5 - K[0, 2]) / K[0, 0] * z,
                      (ys[ok] + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        pts.append(X @ E[:3, :3].T + E[:3, 3])
        cols.append(fr["color"][ys[ok], xs[ok]])
        confs.append(c[ys, xs][ok])
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    C = np.concatenate(cols) if cols else np.zeros((0, 3), np.uint8)
    CF = np.concatenate(confs) if confs else np.zeros(len(P), np.float32)
    return P, C, CF


def _normals(P, cam_centers):
    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=32))
    n = np.asarray(pc.normals)
    # orient toward the nearest camera centre
    if len(cam_centers):
        from scipy.spatial import cKDTree

        _, i = cKDTree(cam_centers).query(P)
        v = cam_centers[i] - P
        flip = np.einsum("ij,ij->i", n, v) < 0
        n[flip] *= -1
    return n


def run(frames, cfg, out_dir: str, cap: bool = False, use_delta2: bool = True) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("M3 (VKSR) needs a CUDA GPU. Use M4 locally.")
    if cap:
        cap_4gb()

    P, C, CF = _accumulate(frames, cfg.conf_tau)
    ledger("M3", -1, stage="P1_frontend", n_pts=len(P), mean_conf=float(CF.mean()))
    print(f"[M3] accumulated {len(P)} pts, training Δ2 prior...", flush=True)
    if use_delta2 and len(P) >= 8:
        model = delta2_mlp.train([P], epochs=20, device="cuda")
        P0 = P.copy()
        P, CF = delta2_mlp.apply(model, P, CF, device="cuda")
        ledger("M3", -1, stage="P1_frontend", delta2_used=True,
               offset_rms=float(np.sqrt(np.mean((P - P0) ** 2))))
    cam_centers = np.stack([fr["extrinsic"][:3, 3] for fr in frames])
    normals = _normals(P, cam_centers)

    print(f"[M3] running VKSR reconstruct (chunk={cfg.chunk_size})...", flush=True)
    t0 = time.perf_counter()
    try:
        mesh = _vksr_mesh(P, normals, cfg)
        backend = "vksr"
    except Exception as e:
        print(f"[M3] VKSR unavailable ({e}); Poisson fallback on Δ2 points", flush=True)
        mesh = _poisson_mesh(P, normals, cfg)
        backend = "poisson-fallback"
    solve_ms = (time.perf_counter() - t0) * 1e3
    ledger("M3", -1, stage="P2_mesh", solve_ms=solve_ms, n_verts=len(mesh.vertices),
           n_faces=len(mesh.triangles), chunk_size=cfg.chunk_size, backend=backend)

    tex = StreamTex(cfg.atlas_hw)
    for fr in frames:
        tex.update(mesh, fr["color"], fr["K"], fr["extrinsic"], fr["conf"])
    mesh = tex.apply_to_mesh(mesh)
    held = _heldout(frames, mesh, cfg)
    peak = peak_torch_bytes()
    ledger("M3", -1, stage="P5_system", peak_gb=peak / 2 ** 30, solve_ms=solve_ms)
    _emit("M3", frames, mesh, cfg, out_dir, held, cap, use_delta2)
    return dict(method="M3", mesh=mesh, held=held, peak_gb=peak / 2 ** 30)


def _poisson_mesh(P, normals, cfg):
    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P)
    pc.normals = o3d.utility.Vector3dVector(normals)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=cfg.poisson_depth)
    if len(mesh.triangles) > cfg.face_budget:
        mesh = mesh.simplify_quadric_decimation(cfg.face_budget)
    mesh.compute_vertex_normals()
    return mesh


def _vksr_mesh(P, normals, cfg):
    import open3d as o3d
    import torch
    from vksr import Reconstructor

    try:
        rec = Reconstructor(device="cuda", chunk_size=cfg.chunk_size)
    except TypeError:
        rec = Reconstructor(device="cuda")
    m = rec.reconstruct(torch.from_numpy(P).float().cuda(),
                        torch.from_numpy(normals).float().cuda(),
                        k=getattr(cfg, "knn_k", 32), reg_weight=1e-5)
    V = np.asarray(m.vertices if hasattr(m, "vertices") else m.v)
    F = np.asarray(m.triangles if hasattr(m, "triangles") else m.f)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.astype(np.float64)),
                                     o3d.utility.Vector3iVector(F.astype(np.int32)))
    mesh.compute_vertex_normals()
    return mesh


def _heldout(frames, mesh, cfg):
    if len(frames) <= cfg.holdout_every:
        return dict(psnr=float("nan"), ssim=float("nan"), lpips=float("nan"))
    tex = StreamTex(cfg.atlas_hw)
    out = [tex.heldout(mesh, fr["extrinsic"], fr["K"], fr["color"], fr["color"].shape[:2])
           for i, fr in enumerate(frames) if i % cfg.holdout_every == 0]
    k = lambda key: float(np.nanmean([o[key] for o in out]))
    return dict(psnr=k("psnr"), ssim=k("ssim"), lpips=k("lpips"))


def _emit(method, frames, mesh, cfg, out_dir, held, cap, use_delta2):
    cameras = [dict(fid=fr["fid"], extrinsic=np.asarray(fr["extrinsic"]).tolist(),
                    K=np.asarray(fr["K"]).tolist(), width=int(fr["color"].shape[1]),
                    height=int(fr["color"].shape[0])) for fr in frames]
    confidence = [dict(fid=fr["fid"], mean_conf=float(np.mean(fr["conf"]))) for fr in frames]
    write_v3r(out_dir, method=method, cfg=cfg, mesh=mesh, cameras=cameras,
              confidence=confidence, manifest_extra=dict(heldout=held, cap_4gb=cap, delta2=use_delta2))
    save_preview(mesh, frames, os.path.join(out_dir, "preview.png"))
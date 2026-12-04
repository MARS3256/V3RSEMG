"""M1 - Streaming TSDF + incremental best-view texture (the 1-fps hero).

Primary path: Open3D CUDA VoxelBlockGrid (never re-mesh the whole scene; marching cubes
on dirty blocks). Fallback: CPU ScalableTSDFVolume (slower, but always runs) so a build
without the tensor integration module still yields a mesh. Run twice: uncapped (T4 pretty
numbers) and via cap_4gb() (the shippable 4 GB number).
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..cap4gb import budget_ok, cap_4gb, o3d_block_budget, peak_torch_bytes
from ..ledger import ledger
from ..texture import StreamTex, save_preview
from ..v3r_writer import write_v3r


def _to_legacy(mesh):
    return mesh.to_legacy() if hasattr(mesh, "to_legacy") else mesh


def _voxel_block_grid():
    """Return the CUDA VoxelBlockGrid class, or None if this Open3D build lacks it."""
    import open3d as o3d

    try:
        return o3d.t.pipelines.integration.VoxelBlockGrid
    except Exception:
        pass
    try:
        from open3d.t.pipelines.integration import VoxelBlockGrid

        return VoxelBlockGrid
    except Exception:
        return None


def run(frames, cfg, out_dir: str, cap: bool = False) -> dict:
    import torch

    if cap:
        cap_4gb()
    VBG = _voxel_block_grid()
    if VBG is None or not torch.cuda.is_available():
        return _run_cpu(frames, cfg, out_dir, cap, backend="cpu-tsdf")
    return _run_cuda(frames, cfg, out_dir, cap, VBG, backend="cuda-vbg")


# --------------------------------------------------------------------- CUDA
def _run_cuda(frames, cfg, out_dir, cap, VBG, backend):
    import open3d as o3d

    H, W = frames[0]["color"].shape[:2]
    vol = VBG(img_size=(W, H), voxel_size=cfg.voxel_size, trunc_voxel_multiplier=4.0,
              block_count=o3d_block_budget(cfg.max_blocks, cfg.voxel_size), block_resolution=8,
              default_weight=0.0, max_weight=5.0, depth_cutoff=4.0)
    tex = StreamTex(cfg.atlas_hw)
    mesh, per = None, []
    for fr in frames:
        t0 = time.perf_counter()
        vol.update(o3d.t.geometry.Image(np.ascontiguousarray(fr["color"])),
                   o3d.t.geometry.Image(np.ascontiguousarray(fr["depth"].astype(np.float32))),
                   np.linalg.inv(np.asarray(fr["extrinsic"], np.float64)).astype(np.float32))
        mesh = _to_legacy(vol.extract_triangle_mesh())
        mesh.compute_triangle_normals()
        t_mesh = time.perf_counter()
        r = tex.update(mesh, fr["color"], fr["K"], fr["extrinsic"], fr["conf"])
        t1 = time.perf_counter()
        per.append(dict(mesh_ms=(t_mesh - t0) * 1e3, tex_ms=(t1 - t_mesh) * 1e3, fps=1.0 / max(t1 - t0, 1e-6)))
        ledger("M1", fr["fid"], stage="P2_mesh", solve_ms=(t_mesh - t0) * 1e3,
               n_verts=len(mesh.vertices), n_faces=len(mesh.triangles), **r)
    return _finish("M1", frames, mesh, tex, cfg, out_dir, cap, backend, per)


# --------------------------------------------------------------------- CPU fallback
def _run_cpu(frames, cfg, out_dir, cap, backend):
    import open3d as o3d

    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cfg.voxel_size, sdf_trunc=4.0 * cfg.voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    tex = StreamTex(cfg.atlas_hw)
    mesh, per = None, []
    for fr in frames:
        t0 = time.perf_counter()
        color = o3d.geometry.Image(np.ascontiguousarray(fr["color"]))
        depth = o3d.geometry.Image(np.ascontiguousarray(fr["depth"].astype(np.float32)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, depth, depth_scale=1.0, depth_trunc=4.0, convert_rgb_to_intensity=False)
        H, W = fr["color"].shape[:2]
        K = np.asarray(fr["K"], np.float64)
        intr = o3d.camera.PinholeCameraIntrinsic(W, H, float(K[0, 0]), float(K[1, 1]),
                                                 float(K[0, 2]), float(K[1, 2]))
        vol.integrate(rgbd, intr, np.linalg.inv(np.asarray(fr["extrinsic"], np.float64)))
        mesh = vol.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        t_mesh = time.perf_counter()
        r = tex.update(mesh, fr["color"], fr["K"], fr["extrinsic"], fr["conf"])
        t1 = time.perf_counter()
        per.append(dict(mesh_ms=(t_mesh - t0) * 1e3, tex_ms=(t1 - t_mesh) * 1e3, fps=1.0 / max(t1 - t0, 1e-6)))
        ledger("M1", fr["fid"], stage="P2_mesh", solve_ms=(t_mesh - t0) * 1e3,
               n_verts=len(mesh.vertices), n_faces=len(mesh.triangles), **r)
    return _finish("M1", frames, mesh, tex, cfg, out_dir, cap, backend, per)


# --------------------------------------------------------------------- shared
def _finish(method, frames, mesh, tex, cfg, out_dir, cap, backend, per):
    mesh = tex.apply_to_mesh(mesh)
    held = _heldout(frames, mesh, cfg)
    peak = peak_torch_bytes()
    ok = budget_ok(peak, cfg.max_blocks, cfg.atlas_hw * cfg.atlas_hw * 3)
    fps_mean = float(np.mean([s["fps"] for s in per])) if per else float("nan")
    ledger(method, -1, stage="P5_system", backend=backend, peak_gb=peak / 2 ** 30, fps=fps_mean,
           fps_4gb=fps_mean if cap else float("nan"), budget_ok=ok, n_faces=len(mesh.triangles),
           mesh_ms=float(np.mean([s["mesh_ms"] for s in per])),
           tex_ms=float(np.mean([s["tex_ms"] for s in per])), **held)
    _emit(method, frames, mesh, cfg, out_dir, held, cap, backend)
    save_preview(mesh, frames, os.path.join(out_dir, "preview.png"))
    return dict(method=method, mesh=mesh, held=held, fps=fps_mean, peak_gb=peak / 2 ** 30,
                budget_ok=ok, backend=backend)


def _heldout(frames, mesh, cfg):
    if len(frames) <= cfg.holdout_every:
        return dict(psnr=float("nan"), ssim=float("nan"), lpips=float("nan"))
    tex = StreamTex(cfg.atlas_hw)
    out = [tex.heldout(mesh, fr["extrinsic"], fr["K"], fr["color"], fr["color"].shape[:2])
           for i, fr in enumerate(frames) if i % cfg.holdout_every == 0]
    k = lambda key: float(np.nanmean([o[key] for o in out]))
    return dict(psnr=k("psnr"), ssim=k("ssim"), lpips=k("lpips"))


def _emit(method, frames, mesh, cfg, out_dir, held, cap, backend):
    cameras = [dict(fid=fr["fid"], extrinsic=np.asarray(fr["extrinsic"]).tolist(),
                    K=np.asarray(fr["K"]).tolist(), width=int(fr["color"].shape[1]),
                    height=int(fr["color"].shape[0])) for fr in frames]
    confidence = [dict(fid=fr["fid"], mean_conf=float(np.mean(fr["conf"]))) for fr in frames]
    write_v3r(out_dir, method=method, cfg=cfg, mesh=mesh, cameras=cameras,
              confidence=confidence, manifest_extra=dict(heldout=held, cap_4gb=cap, backend=backend))
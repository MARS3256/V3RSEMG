"""TSDF volumetric fusion + marching cubes mesh, then full-res texture projection.

Replaces the coarse M4 voxel floor with a sharp volumetric mesh: per-frame Solv3R
depth is integrated into a ScalableTSDFVolume (noise averages out, building edges
stay crisp), extracted via marching cubes, retopologized with QEM, then textured
from the ORIGINAL full-resolution frames using Solv3R camera poses.

Runs streaming (per-frame integrate ~ms) -> ~1 fps feasible on a T4/CPU.
"""
from __future__ import annotations

import os

import numpy as np

from .texture import save_preview
from .texture_project import project_texture
from .v3r_writer import write_v3r


def _integrate(frames, cfg, use_c2w: bool):
    """Integrate per-frame RGB-D into a TSDF volume -> marching-cubes mesh."""
    import open3d as o3d

    voxel_length = float(getattr(cfg, "voxel_size", 0.05))
    sdf_trunc = 3.0 * voxel_length
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_length,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    W = H = None
    for f in frames:
        color = np.ascontiguousarray(np.asarray(f["color"], np.uint8))
        depth = np.asarray(f["depth"], np.float32)  # meters
        if depth.ndim == 3:  # (H,W,1) -> (H,W); o3d Image needs 2-D
            depth = depth[..., 0]
        depth = np.ascontiguousarray(depth)
        if H is None:
            H, W = color.shape[:2]
        fx, fy, cx, cy = f["K"][0, 0], f["K"][1, 1], f["K"][0, 2], f["K"][1, 2]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=float(getattr(cfg, "depth_trunc", 60.0)),
            convert_rgb_to_intensity=False,
        )
        c2w = np.asarray(f["c2w"], np.float64)
        extrinsic = c2w if use_c2w else np.linalg.inv(c2w)
        vol.integrate(rgbd, intrinsic, extrinsic)
    mesh = vol.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


def fuse_tsdf(frames, cfg):
    """Integrate with both extrinsic conventions; keep the denser (correct) mesh.

    Open3D's integrate convention differs across versions; a wrong convention yields a
    near-empty mesh. We try camera-to-world first, fall back to world-to-camera.
    """
    best = None
    for use_c2w in (True, False):
        try:
            m = _integrate(frames, cfg, use_c2w)
            nf = len(m.triangles)
            print(f"[tsdf] integrate use_c2w={use_c2w} -> {nf} faces", flush=True)
            if best is None or nf > len(best.triangles):
                best = m
            if nf > 1000:  # good enough, stop
                break
        except Exception as e:
            print(f"[tsdf] integrate use_c2w={use_c2w} failed: {e}", flush=True)
    return best if best is not None else _integrate(frames, cfg, True)


def run_tsdf(frames, full_res_paths, cfg, out_dir="/kaggle/working/out/tsdf"):
    """TSDF -> QEM retopo -> full-res texture -> textured GLB (+ preview)."""
    import open3d as o3d

    os.makedirs(out_dir, exist_ok=True)
    mesh = fuse_tsdf(frames, cfg)

    # QEM retopo to face budget
    try:
        mesh = mesh.simplify_quadric_decimation(int(getattr(cfg, "face_budget", 200000)))
    except Exception as e:
        print(f"[tsdf] QEM decimation skipped: {e}", flush=True)
    mesh.compute_vertex_normals()

    # Build bundle (cameras from frames; full-res K by scaling reduced K)
    import json

    bundle = []
    c2w_list, Kfull_list = [], []
    for f in frames:
        bundle.append(dict(fid=f["fid"], color=f["color"], depth=f["depth"],
                           extrinsic=np.asarray(f["c2w"], np.float64),
                           K=np.asarray(f["K"], np.float64),
                           conf=np.ones_like(f["depth"], np.float32)))
        c2w_list.append(np.asarray(f["c2w"], np.float64))
        Kfull_list.append(np.asarray(f["K"], np.float64))

    imgs = [np.asarray(__import__("PIL").Image.open(p).convert("RGB")) for p in full_res_paths]
    Hf, Wf = imgs[0].shape[:2]
    Kfull = np.stack([
        _scale_K(Kfull_list[i], Wf / (2 * Kfull_list[i][0, 2]), Hf / (2 * Kfull_list[i][1, 2]))
        for i in range(len(Kfull_list))
    ])

    depths = None
    confs = None
    depths_list = [np.asarray(b["depth"], np.float64) for b in bundle]
    if all(d is not None for d in depths_list):
        depths = np.stack(depths_list)
    confs = np.stack([b["conf"] for b in bundle])

    mesh, info = project_texture(mesh, np.stack(imgs), np.stack(c2w_list), Kfull,
                                 depths=depths, confs=confs,
                                 max_angle_deg=80.0, depth_tol=0.10, supersample=2)

    cams_out = [dict(fid=b["fid"], extrinsic=b["extrinsic"].tolist(), K=Kfull[i].tolist(),
                     width=Wf, height=Hf) for i, b in enumerate(bundle)]
    write_v3r(out_dir, method="TSDF", cfg=_MiniCfg(), mesh=mesh,
              texture=info.pop("atlas"),
              cameras=cams_out,
              manifest_extra=dict(texture_projection="fullres_tsdf", **info))
    prev = os.path.join(out_dir, "preview.png")
    save_preview(mesh, [dict(extrinsic=np.stack(c2w_list)[i], K=Kfull[i], color=imgs[i])
                        for i in range(len(imgs))], prev)
    info["preview"] = prev
    info["mesh"] = mesh
    info["n_faces"] = int(len(mesh.triangles))
    info["watertight"] = bool(mesh.is_watertight())
    return mesh, info


def _scale_K(K, sx, sy):
    K = np.asarray(K, np.float64).copy()
    K[0, :] *= sx
    K[1, :] *= sy
    return K


class _MiniCfg:
    face_budget = 200_000
    voxel_size = 0.05
    preset = "t4"
    cap_4gb = False
    depth_trunc = 60.0
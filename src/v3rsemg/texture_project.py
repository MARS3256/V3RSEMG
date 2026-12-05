"""Full-resolution multi-view image projection onto the mesh (the final pipeline step).

Projects the ORIGINAL full-resolution video frames onto the low-poly mesh using the
Solv3R camera poses + intrinsics (scaled to full-res). Per-face best-view selection
follows the mvs-texturing / Blender "UV Project" / GPU-native recipe:

  * back-face + frustum cull,
  * reject a camera if the face's camera-space depth differs from the observed depth
    by more than ``depth_tol`` (default 10 cm) -- removes occluded/silhouette faces,
  * pick the view that minimises the angle between the face normal and the viewing
    direction, rejecting angles above ``max_angle_deg`` (default 80 deg) to avoid
    projective stretching,
  * optional gradient data term (Let There Be Color!, ECCV'14) to prefer sharp,
    well-resolved views,
  * confidence-weighted colour, sampled from the full-res image (specular-free).

Numpy only (no GL context) -> runs headless on T4 and on a CPU. Output: a textured
mesh (per-vertex colours + a packed atlas PNG) and a re-rendered preview.

References (see report/texture-projection-research.md):
  Waechter et al., Let There Be Color!, ECCV 2014.
  nmoehrle/mvs-texturing (texrecon).
  Blender UV Project Modifier / Project from View.
  GPU-Native Real-Time Textured Mesh Reconstruction, arXiv 2611.03033 (2026).
"""
from __future__ import annotations

import os

import numpy as np

_EPS = 1e-6


def scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Scale a pinhole intrinsic matrix from reduced to full resolution."""
    K = np.asarray(K, np.float64).copy()
    K[0, :] *= sx
    K[1, :] *= sy
    return K


def _grad_mag(img: np.ndarray) -> np.ndarray:
    g = np.asarray(img, np.float64).mean(2)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) * 0.5
    gy[1:-1, :] = (g[2:, :] - g[:-2, :]) * 0.5
    return np.sqrt(gx * gx + gy * gy)


def project_texture(mesh, images, c2w, K, depths=None, confs=None,
                    max_angle_deg: float = 80.0, depth_tol: float = 0.10,
                    data_term: str = "angle", supersample: int = 1):
    """Project full-res images onto ``mesh`` -> (mesh_with_vertex_colours, info).

    images : (N,H,W,3) uint8  (full resolution)
    c2w    : (N,4,4) camera-to-world (Solv3R)
    K      : (N,3,3) intrinsics at the SAME resolution as ``images``
    depths : optional (N,H,W) observed depth (metres) for the consistency check
    confs  : optional (N,H,W) per-pixel confidence in [0,1]
    """
    import open3d as o3d

    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.triangles, np.int64)
    nf = len(F)
    images = np.asarray(images)
    N, H, W = images.shape[:3]
    c2w = np.asarray(c2w, np.float64)
    K = np.asarray(K, np.float64)

    centroids = V[F].mean(1)                                     # (nf,3)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nn = np.linalg.norm(n, axis=1, keepdims=True) + _EPS
    normals = n / nn

    grads = [_grad_mag(images[i]) for i in range(N)] if data_term == "gradient" else None
    cos_max = np.cos(np.deg2rad(max_angle_deg))

    best_score = np.full(nf, -1.0)
    best_view = np.full(nf, -1, np.int64)
    best_uv = np.zeros((nf, 2))
    best_inc = np.zeros(nf)

    for i in range(N):
        w2c = np.linalg.inv(c2w[i])
        R, t = w2c[:3, :3], w2c[:3, 3]
        P = centroids @ R.T + t
        z = P[:, 2]
        u = K[i, 0, 0] * P[:, 0] / np.maximum(z, _EPS) + K[i, 0, 2]
        v = K[i, 1, 1] * P[:, 1] / np.maximum(z, _EPS) + K[i, 1, 2]
        front = z > _EPS
        inb = front & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)

        cam_c = c2w[i, :3, 3]
        view = cam_c[None] - centroids
        view /= np.linalg.norm(view, axis=1, keepdims=True) + _EPS
        inc = np.abs(np.einsum("ij,ij->i", normals, view))
        valid = inb & (inc >= cos_max)

        if depths is not None:
            dh, dw = depths[i].shape[:2]
            ui_r = np.clip(np.round(u * dw / W).astype(int), 0, dw - 1)
            vi_r = np.clip(np.round(v * dh / H).astype(int), 0, dh - 1)
            dobs = depths[i][vi_r, ui_r]
            valid &= np.isfinite(dobs) & (np.abs(z - dobs) <= depth_tol)

        if confs is not None:
            dh, dw = confs[i].shape[:2]
            ui_r = np.clip(np.round(u * dw / W).astype(int), 0, dw - 1)
            vi_r = np.clip(np.round(v * dh / H).astype(int), 0, dh - 1)
            cval = confs[i][vi_r, ui_r]
        else:
            cval = np.ones(nf)

        if grads is not None:
            ui = np.clip(np.round(u).astype(int), 0, W - 1)
            vi = np.clip(np.round(v).astype(int), 0, H - 1)
            gval = grads[i][vi, ui]
            score = inc * cval * (1.0 + gval)
        else:
            score = inc * cval

        upd = valid & (score > best_score)
        best_score[upd] = score[upd]
        best_view[upd] = i
        best_uv[upd] = np.stack([u[upd], v[upd]], 1)
        best_inc[upd] = inc[upd]

    # ---- sample colour from each face's best view (full-res, optional supersample)
    face_col = np.full((nf, 3), 128, np.uint8)
    for f in range(nf):
        i = best_view[f]
        if i < 0:
            continue
        u, v = best_uv[f]
        if supersample <= 1:
            ui = int(round(u)); vi = int(round(v))
            face_col[f] = images[i][np.clip(vi, 0, H - 1), np.clip(ui, 0, W - 1)]
        else:
            # supersample the 3 projected vertices
            w2c = np.linalg.inv(c2w[i]); R, t = w2c[:3, :3], w2c[:3, 3]
            Pv = V[F[f]] @ R.T + t
            z = Pv[:, 2]
            uu = K[i, 0, 0] * Pv[:, 0] / np.maximum(z, _EPS) + K[i, 0, 2]
            vv = K[i, 1, 1] * Pv[:, 1] / np.maximum(z, _EPS) + K[i, 1, 2]
            cols = images[i][np.clip(np.round(vv).astype(int), 0, H - 1),
                             np.clip(np.round(uu).astype(int), 0, W - 1)]
            face_col[f] = cols.mean(0).round().astype(np.uint8)

    # ---- bake per-face colours to per-vertex colours
    col = np.zeros((len(V), 3), np.float64)
    cnt = np.zeros(len(V), np.float64)
    for f in range(nf):
        col[F[f]] += face_col[f]
        cnt[F[f]] += 1
    cnt[cnt == 0] = 1.0
    vcol = (col / cnt[:, None]).round().astype(np.uint8)
    mesh.vertex_colors = o3d.utility.Vector3dVector(vcol.astype(np.float64) / 255.0)
    mesh.compute_vertex_normals()

    info = dict(n_faces=nf, n_views=N, unassigned=int((best_view < 0).sum()),
                mean_incidence=float(best_inc.mean()),
                atlas=_pack_atlas(face_col))
    return mesh, info


def _pack_atlas(face_col: np.ndarray, cell: int = 4) -> np.ndarray:
    """Pack per-face colours into a square atlas PNG (for v3r's texture.png)."""
    nf = len(face_col)
    g = int(np.ceil(np.sqrt(nf)))
    atlas = np.full((g * cell, g * cell, 3), 255, np.uint8)
    for f in range(nf):
        r, c = divmod(f, g)
        atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = face_col[f]
    return atlas


def emit_fullres(out_dir: str, mesh, image_paths, bundle, method: str = "M4",
                 max_angle_deg: float = 80.0, depth_tol: float = 0.10) -> dict:
    """Load full-res frames, scale Solv3R intrinsics, project, write textured GLB.

    bundle : list of per-frame dicts with 'extrinsic'(c2w) and 'K' (reduced-res).
    image_paths : full-resolution image paths (same order / count as bundle).
    """
    import json

    from PIL import Image

    from .texture import save_preview
    from .v3r_writer import write_v3r

    os.makedirs(out_dir, exist_ok=True)
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in image_paths]
    H, W = imgs[0].shape[:2]
    c2w = np.stack([np.asarray(b["extrinsic"], np.float64) for b in bundle])
    Kred = np.stack([np.asarray(b["K"], np.float64) for b in bundle])
    # scale reduced intrinsics -> full-res (principal point assumed centred in reduced img)
    Kfull = np.stack([scale_K(Kred[i], W / (2 * Kred[i, 0, 2]), H / (2 * Kred[i, 1, 2]))
                      for i in range(len(Kred))])
    depths = None
    confs = None
    if all("depth" in b and b["depth"] is not None for b in bundle):
        depths = np.stack([np.asarray(b["depth"], np.float64) for b in bundle])
    if all("conf" in b and b["conf"] is not None for b in bundle):
        confs = np.stack([np.asarray(b["conf"], np.float64) for b in bundle])

    mesh, info = project_texture(mesh, np.stack(imgs), c2w, Kfull, depths=depths,
                                 confs=confs, max_angle_deg=max_angle_deg,
                                 depth_tol=depth_tol, supersample=2)
    write_v3r(out_dir, method=method, cfg=_MiniCfg(), mesh=mesh,
              texture=info.pop("atlas"),
              cameras=[dict(fid=b.get("fid", i), extrinsic=np.asarray(b["extrinsic"]).tolist(),
                            K=Kfull[i].tolist(), width=W, height=H)
                       for i, b in enumerate(bundle)],
              manifest_extra=dict(texture_projection="fullres", **info))
    prev = os.path.join(out_dir, "preview.png")
    save_preview(mesh, [dict(extrinsic=c2w[i], K=Kfull[i], color=imgs[i])
                        for i in range(len(imgs))], prev)
    info["preview"] = prev
    return info


class _MiniCfg:
    face_budget = 200_000
    voxel_size = 0.05
    preset = "t4"
    cap_4gb = False
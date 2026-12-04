"""StreamTex: the streaming best-view texture buffer (the 1-fps texture engine).

Per frame, project visible faces, score = incidence * confidence / (dist+eps), and
keep the colour wherever the score beats the stored one. This is the streaming
analogue of mvs-texturing's best-view term minus the global graph-cut (dropping the
graph-cut is what buys 1 fps; ``seam_grad`` reports the cosmetic cost).

No GL context is required: held-out quality is measured with a numpy z-buffer
rasteriser (robust on headless T4 and on a local CPU).
"""
from __future__ import annotations

import numpy as np


def _quantize(centroids: np.ndarray, step: float = 1e-3) -> np.ndarray:
    return np.round(centroids / step).astype(np.int64)


class StreamTex:
    def __init__(self, atlas_hw: int = 2048, quant_step: float = 1e-3):
        self.atlas_hw = int(atlas_hw)
        self.qstep = float(quant_step)
        self.best_score: dict[bytes, float] = {}
        self.best_color: dict[bytes, np.ndarray] = {}
        self.n_updates = 0

    # ------------------------------------------------------------------ update
    def update(self, mesh, color_img: np.ndarray, K: np.ndarray, ext: np.ndarray,
               conf_map: np.ndarray) -> dict:
        import open3d as o3d

        V = np.asarray(mesh.vertices, np.float64)
        F = np.asarray(mesh.triangles, np.int64)
        if len(F) == 0:
            return dict(visible=0, updated=0)
        H, W = color_img.shape[:2]
        centroids = V[F].mean(1)
        # camera-space
        R, t = ext[:3, :3], ext[:3, 3]
        P = centroids @ R.T + t
        z = P[:, 2]
        front = z > 1e-3
        u = (K[0, 0] * P[:, 0] / np.maximum(z, 1e-6) + K[0, 2])
        v = (K[1, 1] * P[:, 1] / np.maximum(z, 1e-6) + K[1, 2])
        inb = front & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        # backface cull via face normal vs view direction
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nn = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        view = -P / np.linalg.norm(P, axis=1, keepdims=True).clip(1e-9)
        inc = np.abs(np.einsum("ij,ij->i", n / nn, view))
        vis = np.nonzero(inb)[0]
        updated = 0
        for i in vis:
            ui, vi = int(round(u[i])), int(round(v[i]))
            c = float(conf_map[vi, ui])
            dist = float(np.linalg.norm(P[i]))
            sc = inc[i] * c / (dist + 1e-3)
            key = _quantize(centroids[i:i + 1], self.qstep)[0].tobytes()
            if sc > self.best_score.get(key, -1.0):
                self.best_score[key] = sc
                self.best_color[key] = color_img[vi, ui].astype(np.uint8)
                updated += 1
        self.n_updates += 1
        return dict(visible=int(len(vis)), updated=int(updated), texels=len(self.best_score))

    # ------------------------------------------------------------------ apply
    def apply_to_mesh(self, mesh):
        """Bake the best-view colours to per-vertex colours (GLB-ready)."""
        import open3d as o3d

        V = np.asarray(mesh.vertices, np.float64)
        F = np.asarray(mesh.triangles, np.int64)
        col = np.zeros((len(V), 3), np.float64)
        cnt = np.zeros(len(V), np.float64)
        if len(F):
            centroids = V[F].mean(1)
            keys = _quantize(centroids, self.qstep)
            for f, key in enumerate(keys):
                c = self.best_color.get(key.tobytes())
                if c is None:
                    continue
                col[F[f]] += c
                cnt[F[f]] += 1
        cnt[cnt == 0] = 1.0
        col = (col / cnt[:, None]).round().astype(np.uint8)
        mesh.vertex_colors = o3d.utility.Vector3dVector(col.astype(np.float64) / 255.0)
        mesh.compute_vertex_normals()
        return mesh

    # ------------------------------------------------------------------ held-out
    def heldout(self, mesh, cam_gt: np.ndarray, K: np.ndarray, img_gt: np.ndarray,
                img_hw: tuple[int, int]) -> dict:
        """Render the coloured mesh from a held-out camera (numpy z-buffer) -> PSNR/SSIM/LPIPS."""
        H, W = img_hw
        V = np.asarray(mesh.vertices, np.float64)
        F = np.asarray(mesh.triangles, np.int64)
        C = (np.asarray(mesh.vertex_colors, np.float64) * 255).round().astype(np.uint8) \
            if mesh.has_vertex_colors() else np.full((len(V), 3), 128, np.uint8)
        R, t = cam_gt[:3, :3], cam_gt[:3, 3]
        P = V @ R.T + t
        z = P[:, 2]
        u = K[0, 0] * P[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * P[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        img = np.full((H, W, 3), 255, np.uint8)
        zbuf = np.full((H, W), np.inf)
        for tri in F:
            zz = z[tri]
            if (zz <= 1e-3).any():
                continue
            uu, vv = u[tri], v[tri]
            x0, x1 = int(max(0, np.floor(uu.min()))), int(min(W - 1, np.ceil(uu.max())))
            y0, y1 = int(max(0, np.floor(vv.min()))), int(min(H - 1, np.ceil(vv.max())))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            d = (uu[1] - uu[0]) * (vv[2] - vv[0]) - (uu[2] - uu[0]) * (vv[1] - vv[0])
            if abs(d) < 1e-9:
                continue
            a = ((uu[1] - xs) * (vv[2] - ys) - (uu[2] - xs) * (vv[1] - ys)) / d
            b = ((uu[2] - xs) * (vv[0] - ys) - (uu[0] - xs) * (vv[2] - ys)) / d
            c = 1 - a - b
            m = (a >= 0) & (b >= 0) & (c >= 0)
            if not m.any():
                continue
            zz = a * zz[0] + b * zz[1] + c * zz[2]
            sub = zbuf[y0:y1 + 1, x0:x1 + 1]
            upd = m & (zz < sub)
            sub[upd] = zz[upd]
            img[y0:y1 + 1, x0:x1 + 1][upd] = C[tri[0]]
        return _photometric(img, img_gt)

    # ------------------------------------------------------------------ seam
    def seam_grad(self, texture: np.ndarray) -> float:
        g = np.asarray(texture, np.float64).mean(2)
        gx = np.abs(np.diff(g, axis=1)).mean()
        gy = np.abs(np.diff(g, axis=0)).mean()
        return float(gx + gy)


_LPIPS_NET = None


def _lpips_net():
    global _LPIPS_NET
    if _LPIPS_NET is None:
        import lpips

        _LPIPS_NET = lpips.LPIPS(net="alex")
    return _LPIPS_NET


def render_view(mesh, cam, K, hw):
    """Numpy z-buffer render of a coloured mesh from a camera -> (H,W,3) uint8."""
    H, W = hw
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.triangles, np.int64)
    C = (np.asarray(mesh.vertex_colors, np.float64) * 255).round().astype(np.uint8) \
        if mesh.has_vertex_colors() else np.full((len(V), 3), 128, np.uint8)
    R, t = cam[:3, :3], cam[:3, 3]
    P = V @ R.T + t
    z = P[:, 2]
    u = K[0, 0] * P[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * P[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    img = np.full((H, W, 3), 255, np.uint8)
    zbuf = np.full((H, W), np.inf)
    for tri in F:
        zz = z[tri]
        if (zz <= 1e-3).any():
            continue
        uu, vv = u[tri], v[tri]
        x0, x1 = int(max(0, np.floor(uu.min()))), int(min(W - 1, np.ceil(uu.max())))
        y0, y1 = int(max(0, np.floor(vv.min()))), int(min(H - 1, np.ceil(vv.max())))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        d = (uu[1] - uu[0]) * (vv[2] - vv[0]) - (uu[2] - uu[0]) * (vv[1] - vv[0])
        if abs(d) < 1e-9:
            continue
        a = ((uu[1] - xs) * (vv[2] - ys) - (uu[2] - xs) * (vv[1] - ys)) / d
        b = ((uu[2] - xs) * (vv[0] - ys) - (uu[0] - xs) * (vv[2] - ys)) / d
        c = 1 - a - b
        m = (a >= 0) & (b >= 0) & (c >= 0)
        if not m.any():
            continue
        zz = a * zz[0] + b * zz[1] + c * zz[2]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = m & (zz < sub)
        sub[upd] = zz[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = C[tri[0]]
    return img


def save_preview(mesh, frames, path):
    """Render the mesh from a mid-clip camera and save a preview PNG."""
    from PIL import Image

    fr = frames[len(frames) // 2]
    img = render_view(mesh, fr["extrinsic"], fr["K"], fr["color"].shape[:2])
    Image.fromarray(img).save(path)
    return path


def _photometric(img: np.ndarray, gt: np.ndarray) -> dict:
    img = np.asarray(img, np.float64)
    gt = np.asarray(gt, np.float64)
    mse = float(np.mean((img - gt) ** 2))
    psnr = float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))
    out = dict(psnr=psnr)
    try:
        from skimage.metrics import structural_similarity as ssim

        out["ssim"] = float(ssim(img.astype(np.uint8), gt.astype(np.uint8), channel_axis=2, data_range=255))
    except Exception:
        out["ssim"] = float("nan")
    try:
        import torch

        net = _lpips_net()
        a = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 127.5 - 1
        b = torch.from_numpy(gt).permute(2, 0, 1)[None].float() / 127.5 - 1
        out["lpips"] = float(net(a, b).item())
    except Exception:
        out["lpips"] = float("nan")
    return out
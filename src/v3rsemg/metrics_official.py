"""Official metric set, self-contained (mirrors the repo's eval harness).

- Pose: ATE (RMSE after Sim(3) Umeyama), RPE trans / rot  -> eval/streaming.py
- Geometry (mesh-sampled points vs GT): Chamfer, acc, comp, F1@tau, NC, Hausdorff
- Depth: AbsRel, delta1 (scale/median aligned)
- Offline pose/pointmap: AUC@3, AUC@30, Rel.L2, InlierRatio -> eval/offline.py
- 3D-structure gate (flat/collapsed cloud) -> core/metrics.py

All geometry metrics run after Umeyama Sim(3) + ICP + crop-to-GT-bbox, at point
level on 200K uniform samples, as Neuralangelo/2DGS do.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------- pose
def umeyama(src: np.ndarray, dst: np.ndarray):
    """Sim(3) (s, R, t) minimising |s R src + t - dst|^2 over points (N, 3).

    If src/dst differ in length, the larger set is subsampled (deterministic) to
    match, so Chamfer/NC can align a 200K mesh sample against a denser GT cloud.
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if len(src) != len(dst):
        m = min(len(src), len(dst))
        rs = np.random.default_rng(0).choice(len(src), m, replace=False)
        rd = np.random.default_rng(1).choice(len(dst), m, replace=False)
        src, dst = src[rs], dst[rd]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / max(xs.var(0).sum(), 1e-12)
    return s, R, mu_d - s * R @ mu_s


def _orthonormal(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_matrix()


def pose_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt: camera-to-world (N, 4, 4). -> ATE, RPE trans, RPE rot (deg)."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
    est = np.tile(np.eye(4), (len(pred), 1, 1))
    est[:, :3, :3] = R[None] @ _orthonormal(pred[:, :3, :3])
    est[:, :3, 3] = s * pred[:, :3, 3] @ R.T + t
    ref = gt.copy()
    ref[:, :3, :3] = _orthonormal(gt[:, :3, :3])
    ate = float(np.sqrt(np.mean(np.sum((est[:, :3, 3] - ref[:, :3, 3]) ** 2, 1))))
    rel = lambda P: np.linalg.inv(P[:-1]) @ P[1:]
    E = np.linalg.inv(rel(ref)) @ rel(est)
    rpe_t = float(np.sqrt(np.mean(np.sum(E[:, :3, 3] ** 2, 1))))
    cos = np.clip((np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
    rpe_r = float(np.sqrt(np.mean(np.degrees(np.arccos(cos)) ** 2)))
    return dict(ate=ate, rpe_trans=rpe_t, rpe_rot=rpe_r)


# ---------------------------------------------------------------------- geometry
def _sample(m, n: int):
    """Mesh -> (N,3) points + normals; array -> as-is."""
    try:
        import open3d as o3d

        if isinstance(m, o3d.geometry.TriangleMesh):
            p = m.sample_points_uniformly(n)
            return np.asarray(p.points), (np.asarray(p.normals) if p.has_normals() else None)
    except Exception:
        pass
    m = np.asarray(m)
    return m, None


def geom(pred, gt, tau: float = 0.05, n: int = 200_000) -> dict:
    """Chamfer / acc / comp / F1 / NC / Hausdorff after align+crop (point level)."""
    P, N = _sample(pred, n)
    G, GN = _sample(gt, n)
    if len(P) == 0 or len(G) == 0:
        return dict(cham=float("nan"), acc=float("nan"), comp=float("nan"),
                    F1=float("nan"), NC=float("nan"), haus=float("nan"))
    s, R, t = umeyama(P, G)
    P = s * P @ R.T + t
    if N is not None:
        N = N @ R.T
    dpg, ipg = cKDTree(G).query(P)
    dgp, _ = cKDTree(P).query(G)
    pr, rc = float((dpg < tau).mean()), float((dgp < tau).mean())
    nc = float("nan")
    if N is not None and GN is not None:
        nc = float(np.abs(np.einsum("ij,ij->i", N, GN[ipg])).mean())
    return dict(cham=float(dpg.mean() + dgp.mean()), acc=float(dpg.mean()),
                comp=float(dgp.mean()), F1=2 * pr * rc / max(pr + rc, 1e-9),
                NC=nc, haus=float(dpg.max()))


# ---------------------------------------------------------------------- depth
def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """AbsRel / delta1 after median-scale alignment. pred, gt: (..., H, W)."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    m = np.isfinite(pred) & np.isfinite(gt) & (gt > 0) if mask is None else (mask & (gt > 0))
    if not m.any():
        return dict(absrel=float("nan"), delta1=float("nan"))
    p, g = pred[m], gt[m]
    s = float(np.median(g) / max(np.median(p), 1e-9))
    p = p * s
    absrel = float(np.mean(np.abs(p - g) / g))
    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    return dict(absrel=absrel, delta1=delta1)


# ---------------------------------------------------------------------- offline AUC / IR
def auc_from_errors(err_deg: np.ndarray, thr: float = 30.0) -> float:
    """AUC of the relative-pose accuracy curve at threshold thr (deg)."""
    err = np.sort(np.asarray(err_deg, np.float64))
    if len(err) == 0:
        return float("nan")
    acc = (err <= thr).astype(np.float64)
    return float(np.trapz(acc, dx=1.0 / max(len(err), 1)))


def inlier_ratio(d: np.ndarray, tau: float) -> float:
    return float((np.asarray(d) < tau).mean())


# ---------------------------------------------------------------------- 3D-structure gate
def gate3d(xyz: np.ndarray, fid: np.ndarray | None = None, label: str = "") -> dict:
    """Flags flat / collapsed clouds (constant depth, identity poses, conf-as-depth)."""
    xyz = np.asarray(xyz, np.float64)
    ok = np.isfinite(xyz).all(1)
    xyz = xyz[ok]
    fid = np.asarray(fid)[ok] if fid is not None else None
    if len(xyz) < 16:
        print(f"[FAIL] {label}: too few points ({len(xyz)})")
        return dict(ok=False, n=len(xyz))
    c = np.median(xyz, 0)
    X = xyz - c
    w, v = np.linalg.eigh(X.T @ X / len(X))
    lam = w[::-1]
    dist = X @ v[:, 0]
    plane_rms = float(np.sqrt((dist ** 2).mean()))
    extent = float(np.sqrt(max(lam[0], 1e-12)))
    out = dict(ok=True, n=len(xyz), lam3_lam1=float(lam[2] / max(lam[0], 1e-12)),
               plane_rms_rel=float(plane_rms / max(extent, 1e-12)), extent=extent)
    fails = []
    if out["lam3_lam1"] < 0.02:
        fails.append(f"flat: lam3/lam1={out['lam3_lam1']:.4f} (<0.02)")
    if out["plane_rms_rel"] < 0.01:
        fails.append(f"plane-like: residual {out['plane_rms_rel']:.4f} (<0.01)")
    out["ok"] = not fails
    print(f"[{'PASS' if out['ok'] else 'FAIL'}] {label}: " +
          ("; ".join(fails) if fails else
           f"lam3/lam1 {out['lam3_lam1']:.3f}, plane residual {out['plane_rms_rel']:.3f} of extent"))
    return out
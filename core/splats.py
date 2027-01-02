"""Depth -> Gaussian conversion (deterministic, numpy only) plus 3DGS PLY and .splat writers.

Per valid pixel (conf >= cut, finite depth > 0, depth <= 3 x median depth):
    mean = level.apply(unproject(depth, K, c2w))
    normal_cam = normalize(cross(dP/du, dP/dv)); n_world = R_c2w @ R_level @ normal_cam (towards camera)
    spacing = median neighbour distance; scale_xy = spacing, scale_z = 0.1 x spacing (surfel)
    quat = shortest arc +Z -> n_world (wxyz)
    opacity_logit = logit(clip(0.05 + 0.9 x conf_norm, 0.02, 0.98)); sh_dc = RGB2SH(color/255)
Cap/downsample to splat_max (seed 0); optional voxel downsample.
PLY: x,y,z,nx,ny,nz,f_dc_0..2,f_rest_0..44,opacity,scale_0..2,rot_0..3 (binary LE).
.splat: 32 bytes/point = mean xyz, quat wxyz, scale_xy (scale_z = 0.1 x scale_xy).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from core.ground import LevelFrame

_C0 = 0.28209479177294193
_SH_REST = 45


@dataclass(frozen=True)
class SplatCloud:
    means: NDArray[np.float32]
    normals: NDArray[np.float32]
    scales: NDArray[np.float32]
    quats: NDArray[np.float32]
    opacity_logit: NDArray[np.float32]
    sh_dc: NDArray[np.float32]
    colors: NDArray[np.uint8]


def unproject(depth: NDArray, c2w: NDArray, intrinsics: NDArray) -> NDArray[np.float32]:
    height, width = depth.shape
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    camera = np.stack(
        [
            (u - intrinsics[0, 2]) / intrinsics[0, 0] * depth,
            (v - intrinsics[1, 2]) / intrinsics[1, 1] * depth,
            depth.astype(np.float64),
        ],
        -1,
    )
    return (camera @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)


def _unit(vector: NDArray) -> NDArray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(norm < 1e-12, 1.0, norm)


def _shortest_arc(a: NDArray, b: NDArray) -> NDArray:
    a, b = _unit(a), _unit(b)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    if dot < -0.999999:
        axis = _unit(np.cross(a, np.array([1.0, 0.0, 0.0])))
        if np.linalg.norm(axis) < 1e-12:
            axis = _unit(np.cross(a, np.array([0.0, 1.0, 0.0])))
        return np.array([0.0, *axis], np.float32)
    return _unit(np.array([np.sqrt(max(1.0 - dot * dot, 0.0)), *np.cross(a, b)])).astype(np.float32)


def _logit(p: NDArray) -> NDArray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).astype(np.float32)


def depth_to_gaussians(
    depth: NDArray,
    conf: NDArray,
    colors: NDArray,
    K: NDArray,
    c2w: NDArray,
    level: LevelFrame,
    conf_cut: float = 0.3,
    splat_max: int = 200_000,
    voxel_m: float = 0.0,
) -> SplatCloud:
    depth = np.asarray(depth, np.float64)
    conf = np.asarray(conf, np.float64)
    colors = np.asarray(colors)
    height, width = depth.shape
    finite = np.isfinite(depth) & (depth > 0.0)
    positive = depth[finite]
    median_depth = float(np.median(positive)) if positive.size else 0.0
    valid = finite & (depth <= 3.0 * median_depth) & (conf >= conf_cut)
    if not valid.any():
        empty = np.zeros((0, 3), np.float32)
        return SplatCloud(
            empty,
            empty.copy(),
            empty.copy(),
            np.zeros((0, 4), np.float32),
            np.zeros((0,), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.uint8),
        )
    means = level.transform.apply(unproject(depth, c2w, K).reshape(-1, 3)).reshape(height, width, 3)
    cam = unproject(depth, np.eye(4), K).astype(np.float64)
    normal_cam = _unit(np.cross(np.gradient(cam, axis=1), np.gradient(cam, axis=0)))
    view = cam / np.where(depth[..., None] > 0, depth[..., None], 1.0)
    normal_cam = np.where(np.sum(normal_cam * view, -1)[..., None] < 0, -normal_cam, normal_cam)
    rot = level.transform.rotation
    normals = _unit((normal_cam.reshape(-1, 3) @ c2w[:3, :3].T) @ rot.T).reshape(height, width, 3)
    rolls = [np.roll(means, s, axis=a) for a in (1, 1, 0, 0) for s in (1, -1)]
    dist = np.min([np.linalg.norm(r - means, axis=-1) for r in rolls], axis=0)
    dist = np.where(valid, dist, np.inf)
    spacing = float(np.median(dist[valid])) if dist[valid].size else float(max(height, width))
    scale_xy, scale_z = spacing, 0.1 * spacing
    conf_valid = conf[valid]
    ptp = float(conf_valid.max() - conf_valid.min())
    if ptp > 1e-9:
        conf_norm = np.clip((conf_valid - conf_valid.min()) / ptp, 0.0, 1.0)
    else:
        conf_norm = np.full(conf_valid.shape, 0.5)
    opacity_logit = _logit(np.clip(0.05 + 0.9 * conf_norm, 0.02, 0.98))
    normals_flat = normals.reshape(-1, 3)
    mask = valid.reshape(-1)
    quats = np.stack([_shortest_arc(np.array([0.0, 0.0, 1.0]), n) for n in normals_flat])[mask]
    sh_dc = ((colors.reshape(-1, 3).astype(np.float64) / 255.0 - 0.5) / _C0).astype(np.float32)[mask]
    means_v = means[valid]
    cloud = SplatCloud(
        means_v.astype(np.float32),
        normals[valid].astype(np.float32),
        np.tile([scale_xy, scale_xy, scale_z], (means_v.shape[0], 1)).astype(np.float32),
        quats.astype(np.float32),
        opacity_logit,
        sh_dc,
        colors.reshape(-1, 3)[mask].astype(np.uint8),
    )
    fields = ("means", "normals", "scales", "quats", "opacity_logit", "sh_dc", "colors")
    if voxel_m > 0.0:
        keys = np.floor(cloud.means / voxel_m).astype(np.int64)
        keep = np.sort(np.unique(keys, axis=0, return_index=True)[1])
        cloud = SplatCloud(*(getattr(cloud, f)[keep] for f in fields))
    if cloud.means.shape[0] > splat_max:
        keep = np.sort(np.random.default_rng(0).choice(cloud.means.shape[0], splat_max, replace=False))
        cloud = SplatCloud(*(getattr(cloud, f)[keep] for f in fields))
    return cloud


def write_ply(path: str, cloud: SplatCloud) -> str:
    n = cloud.means.shape[0]
    f_rest = np.zeros((n, _SH_REST), np.float32)
    table = np.concatenate(
        [
            cloud.means,
            cloud.normals,
            cloud.sh_dc,
            f_rest,
            cloud.opacity_logit.reshape(-1, 1),
            np.log(cloud.scales).astype(np.float32),
            cloud.quats,
        ],
        axis=1,
    ).astype(np.float32)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(_SH_REST))
        + "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        + "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        + "end_header\n"
    )
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        table.tofile(handle)
    return path


def write_splat(path: str, cloud: SplatCloud) -> str:
    table = np.concatenate([cloud.means, cloud.quats, cloud.scales[:, :1]], axis=1).astype(np.float32)
    assert table.shape[1] == 8
    with open(path, "wb") as handle:
        table.tofile(handle)
    return path

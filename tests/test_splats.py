"""Characterization of core/splats.py: depth -> Gaussian conversion is deterministic and the PLY
and .splat writers emit the 3DGS contract."""

from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np

from core.align import Sim3
from core.ground import LevelFrame
from core.splats import SplatCloud, depth_to_gaussians, unproject, write_ply, write_splat

_K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
_C2W = np.eye(4)


def _level_frame() -> LevelFrame:
    return LevelFrame(Sim3(1.0, np.eye(3), np.zeros(3)), "relative", 0.0)


def _cloud(conf_cut: float = 0.3, splat_max: int = 10_000) -> SplatCloud:
    depth = np.full((48, 64), 10.0, np.float32)
    conf = np.ones((48, 64), np.float32)
    colors = np.full((48, 64, 3), 128, np.uint8)
    return depth_to_gaussians(depth, conf, colors, _K, _C2W, _level_frame(), conf_cut, splat_max)


def test_gaussian_means_finite() -> None:
    cloud = _cloud()
    assert np.isfinite(cloud.means).all()
    assert cloud.means.shape[1] == 3


def test_sigmoid_opacity_in_unit_interval() -> None:
    cloud = _cloud()
    if cloud.opacity_logit.size:
        p = 1.0 / (1.0 + np.exp(-cloud.opacity_logit.astype(np.float64)))
        assert (p > 0.0).all() and (p < 1.0).all()


def test_exp_scale_positive() -> None:
    cloud = _cloud()
    if cloud.scales.size:
        assert (np.exp(cloud.scales.astype(np.float64)) > 0).all()


def test_unit_quats() -> None:
    cloud = _cloud()
    if cloud.quats.size:
        norm = np.linalg.norm(cloud.quats.astype(np.float64), axis=1)
        assert np.allclose(norm, 1.0, atol=1e-5)


def test_ply_has_3dgs_properties() -> None:
    cloud = _cloud()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "cloud.ply"
        write_ply(str(path), cloud)
        header = path.read_bytes().split(b"end_header", 1)[0].decode("ascii")
        for prop in (
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ):
            assert f"property float {prop}" in header, prop
        assert header.count("f_rest_") == 45


def test_splat_is_32_bytes_per_point() -> None:
    cloud = _cloud()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "cloud.splat"
        write_splat(str(path), cloud)
        size = path.stat().st_size
        assert size == cloud.means.shape[0] * 32
        vals = struct.unpack("<8f", path.read_bytes()[:32])
        assert len(vals) == 8


def test_cap_is_deterministic() -> None:
    depth = np.full((48, 64), 10.0, np.float32)
    conf = np.ones((48, 64), np.float32)
    colors = np.full((48, 64, 3), 128, np.uint8)
    level = _level_frame()
    a = depth_to_gaussians(depth, conf, colors, _K, _C2W, level, 0.3, 100)
    b = depth_to_gaussians(depth, conf, colors, _K, _C2W, level, 0.3, 100)
    assert a.means.shape[0] == 100 == b.means.shape[0]
    assert np.array_equal(a.means, b.means) and np.array_equal(a.quats, b.quats)


def test_cap_honors_splat_max() -> None:
    cloud = _cloud(splat_max=50)
    assert cloud.means.shape[0] <= 50


def test_unproject_matches_manual() -> None:
    depth = np.full((4, 4), 10.0, np.float32)
    world = unproject(depth, _C2W, _K)
    v, u = np.mgrid[0:4, 0:4].astype(np.float64)
    x = (u - 320.0) / 500.0 * 10.0
    y = (v - 240.0) / 500.0 * 10.0
    want = np.stack([x, y, np.full_like(x, 10.0)], -1)
    assert np.allclose(world, want.astype(np.float32), atol=1e-4)


def test_invalid_pixels_are_dropped() -> None:
    depth = np.full((8, 8), 10.0, np.float32)
    depth[2, 2] = np.nan
    conf = np.ones((8, 8), np.float32)
    conf[3, 3] = 0.0
    colors = np.zeros((8, 8, 3), np.uint8)
    cloud = depth_to_gaussians(depth, conf, colors, _K, _C2W, _level_frame(), 0.3, 10_000)
    assert cloud.means.shape[0] == 62

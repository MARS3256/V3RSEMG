"""Writes Gaussian splats for accepted windows into run/splats/ (core/splats.py, numpy only).

Per accepted window: convert depth/confidence/colour into a SplatCloud in the level frame,
write run/splats/w_XXXX.ply + .splat, and append to the cumulative run/splats/scene.ply + .splat.
No torch, no Blender here.
"""

from __future__ import annotations

import numpy as np

from core.debugio import RunFolder
from core.ground import LevelFrame
from core.splats import SplatCloud, depth_to_gaussians, write_ply, write_splat
from worker.live_settings import LiveSettings
from worker.mapping import Recon


class SplatWriter:
    """Turns accepted windows into Gaussian splats, per window and cumulatively."""

    def __init__(self, live: LiveSettings, run: RunFolder) -> None:
        self.live, self.run = live, run
        self._means: list = []
        self._normals: list = []
        self._scales: list = []
        self._quats: list = []
        self._opacity: list = []
        self._sh_dc: list = []
        self._colors: list = []

    def write(self, window: int, recon: Recon, level: LevelFrame) -> tuple[str, str] | None:
        """Convert one accepted window and persist its splats; None when splats are off."""
        if self.live.splat_mode != "gaussians" or recon.depth is None:
            return None
        if recon.intrinsics is None or recon.c2w is None:
            return None

        frames: list[SplatCloud] = []
        for slot in range(recon.points.shape[0]):
            cloud = depth_to_gaussians(
                recon.depth[slot],
                recon.conf[slot],
                recon.colors[slot],
                recon.intrinsics[slot],
                recon.c2w[slot],
                level,
                conf_cut=self.live.cloud_conf_quantile,
                splat_max=self.live.splat_max,
                voxel_m=self.live.splat_voxel,
            )
            frames.append(cloud)
        cloud = _merge(frames)
        ply = str(self.run.splat_ply(window))
        splat = str(self.run.splat_splat(window))
        write_ply(ply, cloud)
        write_splat(splat, cloud)
        self._means.append(cloud.means)
        self._normals.append(cloud.normals)
        self._scales.append(cloud.scales)
        self._quats.append(cloud.quats)
        self._opacity.append(cloud.opacity_logit)
        self._sh_dc.append(cloud.sh_dc)
        self._colors.append(cloud.colors)
        self._scene()
        return ply, splat

    def _scene(self) -> None:
        """Rewrite the cumulative scene.ply and scene.splat from every accepted window."""
        if not self._means:
            return

        cloud = self._merge_all()
        write_ply(str(self.run.scene_ply()), cloud)
        write_splat(str(self.run.scene_splat()), cloud)

    def _merge_all(self) -> SplatCloud:
        return SplatCloud(
            np.concatenate(self._means),
            np.concatenate(self._normals),
            np.concatenate(self._scales),
            np.concatenate(self._quats),
            np.concatenate(self._opacity),
            np.concatenate(self._sh_dc),
            np.concatenate(self._colors),
        )


def _merge(clouds: list[SplatCloud]) -> SplatCloud:
    return SplatCloud(
        np.concatenate([c.means for c in clouds]),
        np.concatenate([c.normals for c in clouds]),
        np.concatenate([c.scales for c in clouds]),
        np.concatenate([c.quats for c in clouds]),
        np.concatenate([c.opacity_logit for c in clouds]),
        np.concatenate([c.sh_dc for c in clouds]),
        np.concatenate([c.colors for c in clouds]),
    )

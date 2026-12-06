"""Runtime configuration with a 4 GB (local AMD / 1050 Ti) preset and a T4 preset.

The same code runs on a Kaggle/T4 (uncapped, pretty numbers) and on a local
low-end GPU (capped, shippable numbers). ``preset="auto"`` picks by VRAM.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _detect_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    except Exception:
        pass
    return 0.0


@dataclass
class Config:
    # ---- preset ----
    preset: str = "auto"  # "auto" | "t4" | "local4gb"
    cap_4gb: bool = False

    # ---- frontend (Solv3R) ----
    long_side: int = 504
    stream_preset: str = "S4"  # L8 | L4 | S4
    max_frames: int = 48  # cap the shared clip (Solv3R global attention grows with frames)
    depth: bool = True
    fp16: bool = True

    # ---- bundle cache ----
    cache_dir: str = "cache/frames"

    # ---- mesher knobs (low-end safe defaults) ----
    voxel_size: float = 0.05
    max_blocks: int = 2000
    chunk_size: int = 1000
    conf_tau: float = 0.5
    face_budget: int = 200_000
    atlas_hw: int = 2048
    mise_iter: int = 1
    detail_level: float = 1.0
    poisson_depth: int = 9

    # ---- texture / eval ----
    holdout_every: int = 8
    sample_points: int = 200_000
    tau_indoor: float = 0.01
    tau_outdoor: float = 0.05

    # ---- paths ----
    data_dir: str = "data"
    out_dir: str = "output/out"
    cache_root: str = "cache"

    # ---- ablation / sweep knobs (comparison runner) ----
    use_d1: bool = True   # Δ1 confidence weighting
    use_d2: bool = True   # Δ2 learned prior-mean denoise
    sweep_sigma: float = 0.0   # relative noise σ applied to points before meshing
    sweep_keep: float = 1.0    # fraction of points kept (subsample)

    # ---- comparison models (wired, not run in this pass) ----
    run_comparison: bool = False

    def __post_init__(self) -> None:
        if self.preset == "auto":
            vram = _detect_vram_gb()
            self.preset = "t4" if vram >= 8.0 else "local4gb"
        if self.preset == "local4gb":
            self._apply_local_lowend()

    def _apply_local_lowend(self) -> None:
        self.voxel_size = max(self.voxel_size, 0.08)
        self.max_blocks = min(self.max_blocks, 1500)
        self.chunk_size = min(self.chunk_size, 500)
        self.atlas_hw = min(self.atlas_hw, 1024)
        self.face_budget = min(self.face_budget, 150_000)
        self.cap_4gb = True
        self.fp16 = True

    def summary(self) -> dict:
        return dict(preset=self.preset, cap_4gb=self.cap_4gb, voxel_size=self.voxel_size,
                    max_blocks=self.max_blocks, chunk_size=self.chunk_size, atlas_hw=self.atlas_hw,
                    face_budget=self.face_budget, stream_preset=self.stream_preset)
"""The four live methodologies (M1-M4) + the trained head (Δ2) + comparison adapters."""
from . import m1_tsdf, m2_poisson, m3_vksr, m4_voxel, delta2_mlp, comparison

METHODS = {"M1": m1_tsdf, "M2": m2_poisson, "M3": m3_vksr, "M4": m4_voxel}
__all__ = ["METHODS", "m1_tsdf", "m2_poisson", "m3_vksr", "m4_voxel", "delta2_mlp", "comparison"]
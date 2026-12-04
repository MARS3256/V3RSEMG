"""4 GB emulation harness: run the T4 development path under a hard 4 GB cap so
the notebook *measures* the 1050 Ti / 1650 fit instead of asserting it.
"""
from __future__ import annotations

CAP_DEFAULT = 4 * 2 ** 30
BYTES_PER_BLOCK = 2300  # ~ (8^3)*(4 float + 1 uint8 color + 1 uint8 weight)


def cap_4gb(cap_bytes: int = CAP_DEFAULT) -> bool:
    """Torch-side hard cap. No-op when CUDA is unavailable (local AMD/CPU)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        frac = cap_bytes / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(frac, device=0)
        return True
    except Exception:
        return False


def o3d_block_budget(max_blocks: int, vox: float = 0.05) -> int:
    """Open3D VoxelBlockGrid has no torch fraction; cap total blocks instead."""
    return int(max_blocks)


def budget_ok(torch_peak_bytes: int, o3d_blocks: int, atlas_bytes: int,
              cap: int = CAP_DEFAULT) -> bool:
    tot = torch_peak_bytes + o3d_blocks * BYTES_PER_BLOCK + atlas_bytes
    ok = tot < cap
    if not ok:
        print(f"[BUDGET] OVER 4GB: {tot / 2 ** 30:.2f} GB (cap {cap / 2 ** 30:.1f} GB) -> a RESULT, not a bug")
    return ok


def peak_torch_bytes() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    return 0
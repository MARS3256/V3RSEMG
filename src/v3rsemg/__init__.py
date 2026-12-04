"""V3RSEMG: streaming feed-forward drone video -> low-poly textured mesh on a consumer GPU.

Four live methodologies (M1-M4) over a shared Solv3R frontend cache, a per-step
ledger (P1-P5), the official metric set (ATE/RPE, Chamfer/F1/NC, AbsRel/delta1,
AUC/IR), a 4 GB emulation harness, and a v3r-interchange writer.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .config import Config
from .ledger import ROWS, ledger, to_dataframe, to_csv, PROBES

__all__ = ["Config", "ROWS", "ledger", "to_dataframe", "to_csv", "PROBES", "__version__"]
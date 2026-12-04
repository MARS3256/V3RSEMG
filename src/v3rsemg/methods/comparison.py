"""Comparison-model adapters (WIRED, not executed in this pass).

Each adapter consumes the SAME per-frame BUNDLE and emits the SAME ledger probes, so
dropping the comparison pass in later is only a matter of setting cfg.run_comparison=True.
Signatures are taken from each repo's README; do not guess - open the README and map args.

Run order for the comparison pass (deferred):
  VGGT, pi3, DA3, SLAM3R  -> frontends (replace Solv3R in bundle.py, same BUNDLE schema)
  NKSR, VKSR vanilla      -> meshers (replace M3, same mesh->StreamTex path)
  2DGS, SuGaR             -> per-scene GS baselines (feed Solv3R poses as COLMAP to skip COLMAP)
  ODM                     -> CPU photogrammetry baseline (docker)
"""
from __future__ import annotations

from ..ledger import ledger

REGISTRY = ["VGGT", "pi3", "DA3", "SLAM3R", "NKSR", "VKSR", "2DGS", "SuGaR", "ODM"]


def _stub(name: str):
    def adapter(frames, cfg, out_dir: str):
        raise NotImplementedError(
            f"{name} adapter is wired but not run in this pass. Set cfg.run_comparison=True "
            f"and implement per the {name} README (see module docstring).")
    return adapter


VGGT = _stub("VGGT")
pi3 = _stub("pi3")
DA3 = _stub("DA3")
SLAM3R = _stub("SLAM3R")
NKSR = _stub("NKSR")
VKSR = _stub("VKSR")
GS2D = _stub("2DGS")
SuGaR = _stub("SuGaR")
ODM = _stub("ODM")


def run_comparison(frames, cfg):
    """Placeholder: iterate REGISTRY, call each adapter, collect ledger rows."""
    ledger("COMPARISON", -1, stage="P5_system", wired=list(REGISTRY), executed=False)
    return dict(wired=REGISTRY, executed=False)
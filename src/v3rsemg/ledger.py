"""The STEP LEDGER: identical probes (P1..P5) for every method -> one DataFrame.

Each method calls ``ledger(method, fid, stage=..., **metrics)`` at the end of each
stage. The union of rows is the explainable per-step record and the dashboard source.
"""
from __future__ import annotations

from typing import Any

ROWS: list[dict[str, Any]] = []
PROBES = ["P1_frontend", "P2_mesh", "P3_texture", "P4_post", "P5_system"]


def ledger(method: str, fid: int, stage: str = "", **kw: Any) -> None:
    ROWS.append(dict(method=method, fid=int(fid), stage=stage, **kw))


def to_dataframe():
    import pandas as pd

    return pd.DataFrame(ROWS)


def to_csv(path: str):
    df = to_dataframe()
    df.to_csv(path, index=False)
    return df


def reset() -> None:
    ROWS.clear()
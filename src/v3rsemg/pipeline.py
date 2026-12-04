"""Orchestration: bundle (run once, reuse) -> run methods -> ledger.csv + console table."""
from __future__ import annotations

import os

from . import bundle as B
from .config import Config
from .ledger import ledger, reset, to_csv, to_dataframe
from .methods import METHODS

# methods that take a cap= kwarg (M3 runs uncapped on T4 to avoid the 4 GB OOM)
_CAPABLE = {"M1"}


def ensure_bundle(cfg: Config, frames, model=None, device: str = "cuda"):
    if os.path.isdir(cfg.cache_dir) and any(f.endswith(".npz") for f in os.listdir(cfg.cache_dir)):
        print(f"[bundle] reusing cache in {cfg.cache_dir}")
        return B.load_bundle(cfg.cache_dir)
    print("[bundle] running Solv3R frontend (once)...")
    _, res, imgs = B.run_frontend(frames, cfg, model=model, device=device)
    meta = B.save_bundle(res, imgs, cfg)
    print(f"[bundle] cached {meta['T']} frames -> {cfg.cache_dir} ({meta['ms_per_frame']:.1f} ms/frame)")
    return B.load_bundle(cfg.cache_dir)


def run_all(cfg: Config, frames, methods=("M4", "M1", "M3", "M2"), device: str = "cuda",
            do_cap: bool = True):
    reset()
    os.makedirs(cfg.out_dir, exist_ok=True)
    bundle = ensure_bundle(cfg, frames, device=device)
    results = {}
    for name in methods:
        fn = METHODS[name]
        out_dir = os.path.join(cfg.out_dir, name.lower())
        cap = do_cap and name in _CAPABLE
        try:
            if name in _CAPABLE:
                res = fn.run(bundle, cfg, out_dir, cap=cap)
            else:
                res = fn.run(bundle, cfg, out_dir)
            results[name] = res
            print(f"[{name}] done -> {out_dir}")
        except Exception as e:  # a failed method is a ledger row, not a crash
            ledger(name, -1, stage="P5_system", error=f"{type(e).__name__}: {e}")
            results[name] = dict(error=str(e))
            print(f"[{name}] FAILED: {e}")
    df = to_csv(os.path.join(cfg.out_dir, "ledger.csv"))
    summary = _summarize()
    summary.to_csv(os.path.join(cfg.out_dir, "summary.csv"), index=False)
    _write_results_json(cfg, frames, results, summary)
    return results, df


def _write_results_json(cfg, frames, results, summary):
    import datetime
    import json

    def clean(v):
        if hasattr(v, "tolist"):
            return v.tolist()
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)

    payload = dict(
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        config=cfg.summary(),
        dataset=frames if isinstance(frames, str) else "in-memory-tensor",
        metric_schema=["ate", "rpe_trans", "rpe_rot", "chamfer", "acc", "comp", "f1", "nc",
                       "absrel", "delta1", "auc3", "auc30", "ir", "psnr", "ssim", "lpips",
                       "fps", "peak_gb", "n_faces", "solve_ms", "watertight", "seam_grad"],
        methods={m: {k: clean(v) for k, v in (res or {}).items() if k != "mesh"}
                 for m, res in results.items()},
        summary=summary.to_dict(orient="records"),
    )
    with open(os.path.join(cfg.out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=str)


def _summarize():
    import pandas as pd

    df = to_dataframe()
    out = []
    for m, g in df.groupby("method"):
        p5 = g[g.stage == "P5_system"]
        p3 = g[g.stage == "P3_texture"]
        rec = {"method": m}
        if len(p3):
            for c in ("psnr", "ssim", "lpips"):
                rec[c] = p3[c].iloc[-1]
        if len(p5):
            for c in ("fps", "peak_gb", "n_faces", "solve_ms", "watertight", "offline", "backend", "error"):
                if c in p5.columns:
                    rec[c] = p5[c].iloc[-1]
        out.append(rec)
    return pd.DataFrame(out)
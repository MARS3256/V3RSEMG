"""Resumable comparison runner (Kaggle script kernel).

Reads src/pending.txt (one cell per line: "model:dataset:scene", or "all"), runs each,
writes per-cell output + metrics to /kaggle/working/out/compare/, and a state.json with
done/failed. Re-push with a pending.txt listing only the failed cells to rerun just those.

Cells: {vggt,pi3,da3} x {7scenes:chess, 7scenes:fire, dtu:24, tnt:Truck}
"""
from __future__ import annotations

import json
import os
import sys

for _p in (os.path.dirname(os.path.abspath(__file__)), "/kaggle/input/v3rsemg-src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

PKG = "/kaggle/input/datasets/marsvxi3/v3rsemg-src"
if os.path.isdir(PKG) and PKG not in sys.path:
    sys.path.insert(0, PKG)

OUT = "/kaggle/working/out/compare"
STATE = "/kaggle/working/state.json"


def _bootstrap():
    import importlib
    import subprocess

    def pip(*a):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=False)

    for mod, spec in {"open3d": "open3d", "skimage": "scikit-image", "addict": "addict"}.items():
        try:
            importlib.import_module(mod)
        except Exception:
            pip(spec)
    for mod, spec in {
        "vggt": "git+https://github.com/facebookresearch/vggt.git",
        "pi3": "git+https://github.com/yyfz/Pi3.git",
        "depth_anything_3": "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git",
        "solv3r": "git+https://github.com/ubc-vision/solv3r.git",
    }.items():
        try:
            importlib.import_module(mod)
        except Exception:
            print(f"[bootstrap] pip install {spec}", flush=True)
            pip("--ignore-requires-python", spec)


ALL_CELLS = [f"{m}:{d}:{s}" for m in ("ours", "vggt", "pi3", "da3")
             for d, s in (("usegeo", "1"), ("7scenes", "chess"))]


def _pending():
    for cand in (os.path.join(PKG, "pending.txt"), "pending.txt"):
        if os.path.isfile(cand):
            txt = open(cand).read().strip()
            if txt and txt != "all":
                return [c for c in txt.splitlines() if c.strip()]
    return ALL_CELLS


def _load_state():
    return json.load(open(STATE)) if os.path.isfile(STATE) else {}


def main():
    _bootstrap()
    from v3rsemg.compare import datasets, evaluate, frontends, ours
    from v3rsemg.config import Config

    cfg = Config(preset="t4")
    cfg.long_side = 252
    os.makedirs(OUT, exist_ok=True)
    state = _load_state()
    for cell in _pending():
        model, ds, scene = cell.split(":")
        if state.get(cell, {}).get("status") == "done":
            print(f"[skip] {cell} (done)", flush=True)
            continue
        print(f"[run] {cell}", flush=True)
        try:
            frames, gt = datasets.get(ds, scene, max_frames=8)
            if model == "ours":
                result = ours.run_ours(frames, cfg, device="cuda")
            else:
                result = frontends.run(model, frames, device="cuda")
            metrics = evaluate.evaluate(result, gt)
            cdir = os.path.join(OUT, f"{model}_{ds}_{scene}")
            os.makedirs(cdir, exist_ok=True)
            json.dump(metrics, open(os.path.join(cdir, "metrics.json"), "w"), indent=2, default=str)
            np = __import__("numpy")
            np.savez_compressed(os.path.join(cdir, "result.npz"),
                                points=result["points"], c2w=result["c2w"], K=result["K"])
            state[cell] = {"status": "done", "metrics": metrics}
            print(f"[done] {cell} {metrics}", flush=True)
        except Exception as e:
            import traceback

            traceback.print_exc()
            state[cell] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
            print(f"[FAIL] {cell}: {e}", flush=True)
        json.dump(state, open(STATE, "w"), indent=2, default=str)
    print("[compare] complete", flush=True)


if __name__ == "__main__":
    main()
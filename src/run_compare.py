"""Resumable comparison runner (Kaggle script kernel).

Cell grammar:  model:dataset:scene[:long_side:frames]
  model  : ours | ours_base | ours_d1 | ours_d2 | ours_sweep | vggt | pi3 | da3

Solv3R is run ONCE per (dataset,scene,long_side,frames) and the bundle is reused
across every ours cell and the sweep (faster init). Writes metrics.json (+ result.npz,
mesh.glb, sweep.json) to /kaggle/working/out/compare/ and state.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

for _p in (os.path.dirname(os.path.abspath(__file__)), "/kaggle/input/v3rsemg-src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

PKG = "/kaggle/input/datasets/marsvxi3/v3rsemg-src"
if os.path.isdir(PKG) and PKG not in sys.path:
    sys.path.insert(0, PKG)

OUT = "/kaggle/working/out/compare"
STATE = "/kaggle/working/state.json"

PARAMS = {"vggt": "1.26B", "pi3": "959M", "da3": "411M", "ours": "117M+head",
          "ours_base": "117M", "ours_d1": "117M", "ours_d2": "117M+head",
          "ours_sweep": "117M+head"}

_BUNDLE: dict = {}   # (ds,scene,long_side,frames) -> (frames_l, gt, bundle, solv3r_ok)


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


def _pending():
    for cand in (os.path.join(PKG, "pending.txt"), "pending.txt"):
        if os.path.isfile(cand):
            txt = open(cand).read().strip()
            if txt and txt != "all":
                return [c for c in txt.splitlines() if c.strip() and not c.startswith("#")]
    return []


def _load_state():
    return json.load(open(STATE)) if os.path.isfile(STATE) else {}


def _parse(cell):
    tok = cell.split(":")
    long_side = int(tok[3]) if len(tok) > 3 and tok[3] else 504
    frames = int(tok[4]) if len(tok) > 4 and tok[4] else 16
    return tok[0], tok[1], tok[2], long_side, frames


def _cfg(long_side, frames, model):
    from v3rsemg.config import Config

    cfg = Config(preset="t4")
    cfg.long_side = long_side
    cfg.max_frames = frames
    cfg.use_d1 = model in ("ours", "ours_d1", "ours_sweep")
    cfg.use_d2 = model in ("ours", "ours_d2", "ours_sweep")
    return cfg


def _peak_gb():
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception:
        pass
    return 0.0


def _get_bundle(ds, scene, frames, cfg):
    """Run Solv3R once per key; reuse across cells (cache for fast init)."""
    from v3rsemg.compare import datasets, ours

    key = (ds, scene, cfg.long_side, frames)
    if key not in _BUNDLE:
        frames_l, gt = datasets.get(ds, scene, max_frames=frames)
        bundle, ok = ours.build_bundle(frames_l, cfg, device="cuda")
        _BUNDLE[key] = (frames_l, gt, bundle, ok)
        print(f"[cache] built bundle {key} (solv3r_ok={ok})", flush=True)
    return _BUNDLE[key]


def _run_cell(cell, state):
    from v3rsemg.compare import evaluate, frontends, ours

    model, ds, scene, long_side, frames = _parse(cell)
    cfg = _cfg(long_side, frames, model)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    t0 = time.perf_counter()
    if model == "ours_sweep":
        return _run_sweep(ds, scene, frames, cfg, cell, state)

    if model.startswith("ours"):
        frames_l, gt, bundle, ok = _get_bundle(ds, scene, frames, cfg)
        t1 = time.perf_counter()
        result = ours.run_ours_bundle(bundle, cfg)
        result["solv3r_ok"], result["fallback"] = ok, (not ok)
        solve_s = time.perf_counter() - t1
    else:
        from v3rsemg.compare import datasets

        frames_l, gt = datasets.get(ds, scene, max_frames=frames)
        t1 = time.perf_counter()
        result = frontends.run(model, frames_l, device="cuda")
        solve_s = time.perf_counter() - t1
    total_s = time.perf_counter() - t0

    metrics = evaluate.evaluate(result, gt)
    metrics.update(dict(model=model, dataset=ds, scene=scene, long_side=long_side,
                        frames=len(frames_l), params=PARAMS.get(model, "?"),
                        solve_s=round(solve_s, 3), total_s=round(total_s, 3),
                        ms_per_frame=round(1e3 * solve_s / max(len(frames_l), 1), 2),
                        peak_gb=round(_peak_gb(), 3), solv3r_ok=bool(result.get("solv3r_ok", True))))

    cdir = os.path.join(OUT, f"{model}_{ds}_{scene}")
    os.makedirs(cdir, exist_ok=True)
    json.dump(metrics, open(os.path.join(cdir, "metrics.json"), "w"), indent=2, default=str)
    import numpy as np

    np.savez_compressed(os.path.join(cdir, "result.npz"),
                        points=np.asarray(result["points"]).reshape(-1, 3),
                        c2w=result["c2w"], K=result["K"])
    mesh = result.get("mesh")
    if mesh is not None:
        try:
            import open3d as o3d

            gp = os.path.join(cdir, "mesh.glb")
            o3d.io.write_triangle_mesh(gp, mesh)
            metrics["faces"] = int(len(mesh.triangles))
            metrics["out_mb"] = round(os.path.getsize(gp) / 1e6, 3)
            try:
                metrics["watertight"] = bool(mesh.is_watertight())
            except Exception:
                pass
            json.dump(metrics, open(os.path.join(cdir, "metrics.json"), "w"), indent=2, default=str)
        except Exception as e:
            metrics["mesh_err"] = str(e)
    state[cell] = {"status": "done", "metrics": metrics}
    print(f"[done] {cell} {metrics}", flush=True)
    return metrics


def _run_sweep(ds, scene, frames, cfg, cell, state):
    """Noise/subsample sweep on the CACHED bundle (no re-running Solv3R)."""
    import numpy as np

    from v3rsemg.compare import ours
    from v3rsemg.metrics_official import geom

    _, gt, bundle, _ = _get_bundle(ds, scene, frames, cfg)
    G = gt.get("points_gt")
    rows = []
    for sig in (0.0, 0.02, 0.05):
        for keep in (1.0, 0.5, 0.25, 0.10):
            c = _cfg(cfg.long_side, cfg.max_frames, "ours")
            c.use_d1, c.use_d2 = True, False
            c.sweep_sigma, c.sweep_keep = sig, keep
            r = ours.run_ours_bundle(bundle, c)
            P = np.asarray(r["points"]).reshape(-1, 3)
            m = geom(P, G) if G is not None else {}
            rows.append(dict(sigma=sig, keep=keep, **m))
            print(f"[sweep] sigma={sig} keep={keep} {m}", flush=True)
    cdir = os.path.join(OUT, f"ours_sweep_{ds}_{scene}")
    os.makedirs(cdir, exist_ok=True)
    json.dump(rows, open(os.path.join(cdir, "sweep.json"), "w"), indent=2, default=str)
    state[cell] = {"status": "done", "sweep": rows}
    return rows


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _bootstrap()
    os.makedirs(OUT, exist_ok=True)
    state = _load_state()
    for cell in _pending():
        if state.get(cell, {}).get("status") == "done":
            print(f"[skip] {cell} (done)", flush=True)
            continue
        print(f"[run] {cell}", flush=True)
        try:
            _run_cell(cell, state)
        except Exception as e:
            import traceback

            traceback.print_exc()
            state[cell] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
            print(f"[FAIL] {cell}: {e}", flush=True)
        json.dump(state, open(STATE, "w"), indent=2, default=str)
    print("[compare] complete", flush=True)


if __name__ == "__main__":
    main()
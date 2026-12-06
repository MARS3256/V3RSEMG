"""Generate every figure for the IEEE report from out/ + out_compare/ + results/.

Run from the repo root:  python report/figures.py
Outputs PNGs (150 dpi) into report/figures/. Robust to missing data: a figure is
skipped with a printed note if its source is absent.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {p}", flush=True)


def _ledger():
    import csv

    p = os.path.join(ROOT, "output", "out", "ledger.csv")
    if not os.path.isfile(p):
        return []
    return list(csv.DictReader(open(p)))


def _compare_metrics():
    """{model_dataset_scene: metrics} from out_compare (latest pulled)."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, "output", "compare", "out", "compare", "*", "metrics.json")):
        try:
            out[os.path.basename(os.path.dirname(p))] = json.load(open(p))
        except Exception:
            pass
    return out


def _sweep():
    for p in glob.glob(os.path.join(ROOT, "output", "compare", "out", "compare",
                                    "ours_sweep_*", "sweep.json")):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return []


# ---------------------------------------------------------------- fig: VRAM bar
def fig_vram():
    rows = _ledger()
    peak = {}
    for r in rows:
        if r.get("peak_gb"):
            try:
                peak[r["method"]] = max(peak.get(r["method"], 0), float(r["peak_gb"]))
            except ValueError:
                pass
    cm = _compare_metrics()
    for k, m in cm.items():
        if m.get("peak_gb"):
            peak[k.split("_")[0]] = max(peak.get(k.split("_")[0], 0), float(m["peak_gb"]))
    if not peak:
        print("[fig] vram: no data")
        return
    names = list(peak)
    vals = [peak[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(names, vals, color=["#2b6cb0" if n.startswith("M") else "#dd6b20" for n in names])
    ax.axhline(4.0, ls="--", c="r", lw=1, label="4 GB floor")
    ax.axhline(8.0, ls=":", c="gray", lw=1, label="8 GB")
    ax.set_ylabel("peak VRAM (GB)")
    ax.set_title("Peak GPU memory by method")
    ax.legend(fontsize=7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=7)
    _save(fig, "vram_bar.png")


# ---------------------------------------------------------------- fig: fps vs PSNR
def fig_fps_psnr():
    rows = _ledger()
    pts = {}
    for r in rows:
        if r.get("psnr") and r.get("solve_ms"):
            try:
                m = r["method"]
                ms = float(r["solve_ms"])
                psnr = float(r["psnr"])
                pts.setdefault(m, []).append((ms, psnr))
            except ValueError:
                pass
    if not pts:
        print("[fig] fps-psnr: no data")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m, v in pts.items():
        ms = [x[0] for x in v]
        ps = [x[1] for x in v]
        ax.scatter(ms, ps, label=m, s=40)
    ax.set_xlabel("solve time (ms)  (lower better)")
    ax.set_ylabel("held-out PSNR (dB)")
    ax.set_title("Speed vs texture quality")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _save(fig, "fps_psnr.png")


# ---------------------------------------------------------------- fig: sparse/noisy curve
def fig_sweep():
    rows = _sweep()
    if not rows:
        print("[fig] sweep: no data")
        return
    keeps = sorted({r["keep"] for r in rows})
    sigs = sorted({r["sigma"] for r in rows})
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for s in sigs:
        xs, ys = [], []
        for k in keeps:
            r = next((x for x in rows if x["keep"] == k and x["sigma"] == s), None)
            if r and r.get("cham") == r.get("cham"):
                xs.append(k * 100)
                ys.append(r["cham"])
        if xs:
            ax.plot(xs, ys, marker="o", label=f"σ={s*100:.0f}%")
    ax.set_xlabel("points kept (%)")
    ax.set_ylabel("Chamfer (m)")
    ax.set_title("Robustness: subsample + noise sweep")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _save(fig, "sweep_curve.png")


# ---------------------------------------------------------------- fig: preview montage
def fig_montage():
    cands = []
    for pat in ("output/out/out/M*/preview.png", "output/out/M*/preview.png",
                "output/compare/out/ours/preview.png", "output/compare/out/**/preview.png"):
        cands += glob.glob(os.path.join(ROOT, pat), recursive=True)
    cands = sorted(set(cands))
    if not cands:
        print("[fig] montage: no previews")
        return
    import matplotlib.image as mpimg

    n = len(cands)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, p in zip(axes, cands):
        ax.imshow(mpimg.imread(p))
        ax.set_title(os.path.basename(os.path.dirname(p)), fontsize=7)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    _save(fig, "preview_montage.png")


if __name__ == "__main__":
    fig_vram()
    fig_fps_psnr()
    fig_sweep()
    fig_montage()
    print("[figures] done")
# V3RSEMG — Context & Completion Report

*State as of 2026-12-05. Everything runs via Kaggle CLI. Active dir: `D:\Study\Caps\V3RSEMG`.*

---

## 1. What is DONE
- **Our setup on `sample.mp4` (48 frames, T4)** → `out/`:
  - M4 voxel 192k faces, PSNR 17.75 / SSIM 0.40 / LPIPS 0.54, 2.8 s.
  - M3 VKSR+Δ2 200k faces, PSNR 18.04, 27 s (Δ2 loss 0.011→0.0006).
  - M2 Poisson 200k faces, PSNR 18.11 (offline).
  - Each `out/out/M*/` has `mesh.glb`, `preview.png`, `cameras.json`, `manifest.json`.
- **Ours on 7-Scenes chess (Solv3R predicted, 252px/8f)** → real metrics:
  - **ATE 0.878 m · RPE_trans 0.658 m · RPE_rot 15.76° · AbsRel 6.0 · δ1 0.34** (depth poor at low-res).
- **Published anchors** (`report/published-results.md`): VGGT/π³/DA3 on 7-Scenes (AUC@3 10.9/13.3/18.7, AbsRel 0.073/0.068/0.063, ATE 0.124/0.088); VGGT on UseGeo (CD 1.61, ATE 8.32).
- **Reports**: `report/report.md` (methodology), `report/comparative-report.md` (tables), `report/published-results.md`, this file.
- **Infra**: kernels `marsvxi3/v3rsemg-immediate` (main), `marsvxi3/v3rsemg-compare` (compare); dataset `marsvxi3/v3rsemg-src` (+ `kmader/rgbd-scene-time-lapses` for 7-Scenes); helpers `kaggle/push.py`, `kaggle/push_compare.py`, `kaggle/collect.py`.

## 2. What is LEFT (empty tables)
- **§5 Pose/depth**: ours row has ATE/RPE; AbsRel poor (re-run at 504px/16f for fair depth). VGGT/π³/DA3 rows = published (fill from `published-results.md`).
- **§1 Efficiency/GPU**: peak VRAM, ms/frame, faces, MB per method — mostly empty (have from `out/ledger.csv`; needs tabulation).
- **§2 Geometry**: 7-Scenes Cham/NC (ours pending), UseGeo Cham/F1 (ours + π³ + DA3 pending; VGGT published).
- **§3 Mesh&texture**: faces/MB/watertight/PSNR — have for M4/M3/M2; needs tabulation.
- **§4 Ablation** (Δ1/Δ2 on/off): not run.
- **Noise/subsample sweep curve**: not run.
- **Graphs/images**: VRAM bar, fps-vs-PSNR scatter, sparse/noisy CD curve, qualitative grid (ODM/2DGS/ours), preview montage — not generated.

## 4. Kaggle CLI steps to finish (one cell batch at a time)
Edit `src/pending.txt` (cells `model:dataset:scene`), re-version dataset if package changed, push, poll, pull:
```powershell
# set pending cells, then:
kaggle datasets version -p src -m "pending" -r zip
python kaggle/push_compare.py push
python kaggle/push_compare.py status     # queued|running|complete|error
python kaggle/collect.py                  # archive -> results/<run>/ (out + run.log)
# read results/<run>/out/summary.csv + out/compare/*/metrics.json
```
**Remaining cells (fill the empty tables):**
- `ours:7scenes:chess` at 504px/16f (fair depth) — edit `run_compare.py` cfg.long_side=504, max_frames=16.
- `pi3:7scenes:chess`, `da3:7scenes:chess` — only if you want *our-run* numbers; else cite published (skip).
- `ours:usegeo:1`, `pi3:usegeo:1`, `da3:usegeo:1` — **requires manual UseGeo** (see §5).
- Ablation: add cells `ours_base:7scenes:chess` (no Δ2), `ours_d1:7scenes:chess` (Δ1 on) — implement flags in `ours.py`.
- Noise sweep: add `ours_sweep:7scenes:chess` with σ/keep loop — implement in `ours.py`.

## 5. UseGeo (drone) — manual step
Nextcloud `/download` 404 + SSL; UAVFF3D = Baidu. Do once:
1. Download UseGeo strip1 from `https://eostore.itc.utwente.nl:5001/sharing/1gJRLdQ71` (browser, `?download`).
2. `kaggle datasets create -p usegeo_strip1` (private).
3. Add `"usegeo_strip1"` to `dataset_sources` in `src/kernel-metadata-compare.json`.
4. Implement `load_usegeo` to read `/kaggle/input/usegeo_strip1/` (images + poses + LiDAR `.ply`).
5. Run `ours/pi3/da3:usegeo:1`.

## 6. Graphs/images to generate (from `out/` + `results/`)
- **VRAM budget bar** — peak_gb per method (from `ledger.csv` P5 rows).
- **fps@4GB vs held-out PSNR scatter** — from `summary.csv`.
- **Sparse/noisy Chamfer curve** — from the sweep (Phase D).
- **Qualitative grid** — ODM / 2DGS / ours textured mesh (preview.png montage).
- **Preview montage** — `out/M4/preview.png`, `out/M3/preview.png`, `out/M2/preview.png`.
All plottable from the CSVs/JSON via a small `report/figures.py` (matplotlib) run locally or in-kernel.

## 7. File map
`src/` project · `notebooks/` Colab · `kaggle/` push/collect · `report/` (report, comparative, published, this) · `plan/` (plan + immediate) · `out/` our-setup · `out_compare/`/`results/` archived runs · `data/`,`cache/` caches.

## 8. Gotchas
- Kaggle script kernels upload ONLY code_file → package via dataset; mount at `/kaggle/input/<slug>/` or `datasets/<owner>/<slug>/` (recursive resolver).
- Python 3.13: `solv3r` needs `--ignore-requires-python`; `vksr` no setup.py → git clone; `faiss-gpu` no 3.13 wheel → VKSR Poisson fallback; bf16→fp16 on T4.
- `load_images` (installed solv3r) has NO `long_side` kwarg → resize manually.
- 7-Scenes depth invalid = 65535 mm → mask to 0.
- Logs only after completion; save UTF-8 (Δ char).
- 2 concurrent batch sessions; delete kernel to free slots; T4x2 pool via `--accelerator NvidiaTeslaT4`.
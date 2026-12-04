# V3RSEMG — Immediate Action Plan (implementation-ready)

Build-now plan for the "4 Finalized Live Methodologies → textured low-poly mesh @ ≥1 fps / 4 GB" section of `plan/plan.md` (lines 449–667). Goal: a **runnable contribution** = 4 unique methodologies (M1–M4) producing a textured low-poly mesh + Solv3R camera set in the `v3r` schema, with **ATE + the full official metric set** recorded per method per stage, executed on **Kaggle 2×T4 headless** and runnable **out of the box on a local 1050 Ti 4 GB** with low-end params. Comparison models are **wired but not executed** in this pass.

---

## 1. Locked decisions (from planning Q&A)
- **Runtime:** Kaggle **script kernels** via `kaggle` CLI (`--accelerator NvidiaTeslaT4` = 2×T4, 16 GB each). One `push` → poll `status` → pull `output` (results + full log). Same code runs locally on the 1050 Ti via a config switch.
- **Comparison:** wire adapters for VGGT / π³ / DA3 / SLAM3R / NKSR / 2DGS / ODM; **run only M1–M4 now**.
- **Datasets:** pull GT **now** — 7-Scenes (chess, fire), DTU (2–3 scans), Tanks & Temples (Truck, Barn). Self-contained clips (your drone clip + `sample.mp4`) used for held-out photometric + qualitative.
- **No time estimates** in this plan (phases only).

## 2. What exists / what is reused (do not rewrite)
- Frontend: `solv3r/` (`model.py`, `streaming.py`, `images.py`, `export.py`). Decode gives `depth, depth_conf, rays, world_points, pose_enc`; `cameras_from_pose_enc`/`cameras_from_rays`; `StreamingSolver`/`run_stream`.
- Metrics already present:
  - ATE / RPE trans / RPE rot → `eval/streaming.py::pose_metrics` (Umeyama Sim(3)).
  - Depth AbsRel / δ1 → `eval/offline.py` (DVLT pipeline).
  - Pose AUC@3 / AUC@30, pointmap Rel.L2, Inlier Ratio → `eval/offline.py::summarize`.
  - Relocalization median cm/° + recall → `eval/relocalization.py`.
  - 3D-structure "is it a real surface" gate → `v3r_solv3r_bundle/.../core/metrics.py::cloud_metrics/check_3d`.
  - Canonical colored point cloud (depth-edge removal, conf quantile, +0.5 pixel centre, c2w_exit placement, cross-frame depth agreement) → `core/pointcloud.py::build_point_cloud`.
- `v3r` bundle contract: `manifest.json` + `core/{pointcloud,metrics,onnx_stream}.py` + `reference/`. Camera convention: OpenCV, c2w rows, frame 0 = world; points placed with `c2w_exit`; Blender Z-up handled at import.

## 3. External bind points (verified)
- **M3 VKSR:** `from vksr import Reconstructor; Reconstructor(device='cuda').reconstruct(pts, normals, k=, reg_weight=)` → mesh `.export()`. Fixed-memory knob = query `chunk_size` (CLI `--chunk_size`, default 1000). Needs PyTorch/CUDA + `point_cloud_utils`; install risk on Kaggle (see §9).
- **M3-quality NKSR:** `nksr.Reconstructor(device).reconstruct(xyz, normal, detail_level=).extract_dual_mesh(mise_iter=)`; requires CUDA compile (`pip install --no-build-isolation package/`). Heavy; 8 GB path only.
- **M2 texture (offline):** `mvs-texturing` C++ `texrecon` (cmake + libpng/jpg/tiff/tbb). Offline only; Poisson stage is pure Open3D.

## 4. Architecture (new package `V3RSEMG/v3rsemg/`)
```
v3rsemg/
  config.py          # Config dataclass: preset "t4" | "local4gb"; auto-detect VRAM; low-end knobs
  bundle.py          # run Solv3R (or load cache) -> per-frame BUNDLE npz {color,depth,extrinsic,K,conf}
  cap4gb.py          # cap_4gb(), o3d_block_budget(), budget_ok()  (from plan §0)
  ledger.py          # ROWS, ledger(method,fid,**probes), to_dataframe(), to_csv(); probes P1..P5
  texture.py         # StreamTex (streaming best-view buffer), heldout_psnr/ssim/lpips, seam_grad
  metrics_official.py# thin wrappers: ate/rpe, geom(chamfer/F1/NC), depth(absrel/delta1), auc/ir, gate3d
  v3r_writer.py      # emit manifest.json, mesh.glb, texture.png, cameras.json, confidence.json,
                     #   ledger.csv  AND legacy npz (c2w,c2w_exit,K,depth,depth_conf) for current v3r
  methods/
    m1_tsdf.py       # M1  streaming TSDF (VoxelBlockGrid) + StreamTex
    m2_poisson.py    # M2  conf-weighted screened Poisson + optional mvs-texturing (offline)
    m3_vksr.py       # M3  VKSR chunked + StreamTex + Δ2 prior-mean MLP
    m4_voxel.py      # M4  voxel occupancy + skimage.measure.marching_cubes + direct UV bake
    delta2_mlp.py    # Δ2  tiny prior-mean MLP (PointNet-lite kNN -> offset+conf), train+apply
    comparison.py    # adapters (VGGT/π³/DA3/SLAM3R/NKSR/2DGS/ODM) -> same BUNDLE+ledger (run later)
run_local.py         # CLI entrypoint, local 1050 Ti, preset=local4gb
run_kaggle.py        # script-kernel entrypoint; writes to /kaggle/working; reads /kaggle/input
kaggle/kernel-metadata.json, kaggle/push.py   # headless push/status/output helper
notebooks/V3RSEMG_immediate.ipynb             # thin orchestrator (Colab optional)
```

## 5. Data flow
`Solv3R stream (K=16, fp16, ≤504px)` → **BUNDLE** npz per frame → (Δ2 MLP optional) → **method (M1–M4)** → raw mesh → **QEM retopo** to face budget → **StreamTex** (live) or **mvs-texturing** (offline) → **v3r_writer** (GLB+atlas+cameras+confidence+ledger+manifest) → **metrics_official** appends ATE/RPE + geom + depth + photometric to ledger → **dashboard** (fps@4GB vs heldout-PSNR scatter, peak-VRAM bar, per-stage ms stack, seam_grad bar).

## 6. Ordered build tasks
**Phase A — harness (no methods yet)**
1. `config.py`: `Config(preset)`; `local4gb` sets `voxel_size↑, atlas=1024², chunk_size small, max_blocks↓, cap_4gb=True`; `t4` = uncapped. Auto-pick by `torch.cuda.get_device_properties(0).total_memory`.
2. `bundle.py`: run `StreamingSolver(depth=True)` over a clip; save `cache/frames/{fid:05d}.npz` with `color,depth,extrinsic(c2w),K,conf`; P1 probe (`n_pts, mean_conf, pose_drift, depth_vs_reproj_px`). Reuse `core/pointcloud.py` conventions.
3. `cap4gb.py` + `ledger.py`: port `cap_4gb/o3d_block_budget/budget_ok` and the P1–P5 `ledger()` from plan §0.
4. `metrics_official.py`: wrap `pose_metrics` (ATE/RPE), add `geom()` (Chamfer/acc/comp/F1/NC/Hausdorff via cKDTree, 200K uniform samples, Umeyama+ICP+crop), `depth()` (scale-align AbsRel/δ1), `auc_ir()` (from `eval/offline.py` summary keys), `gate3d()` (from `core/metrics.py`).
5. `v3r_writer.py`: write both the new contract and the legacy npz; validate reload with `core/pointcloud.build_point_cloud`.

**Phase B — methods (run all four now)**
6. `m4_voxel.py` first (lowest risk): conf-weighted voxel occupancy → `skimage.measure.marching_cubes(level=0.5)` → per-face best-view colour → UV atlas. Proves the 4 GB / ≥1 fps floor.
7. `m1_tsdf.py`: `o3d.t.pipelines.integration.VoxelBlockGrid` update on dirty blocks + `extract_triangle_mesh` + `StreamTex`. Run twice: uncapped (T4) and `cap_4gb()` (shippable number).
8. `texture.py::StreamTex`: vectorised best-view scatter (`np.maximum.at` / torch `scatter_reduce`), `heldout_psnr/ssim/lpips` (hold out every 8th frame, render from Solv3R pose via pyrender/Open3D), `seam_grad`.
9. `m3_vksr.py`: bind `vksr.Reconstructor`; conf-filter + (Δ2) → `reconstruct(...,k=,reg_weight=,chunk_size=)` → MC → `StreamTex`. Emit chunk↔VRAM↔solve_ms curve + `seam_CD` at chunk borders. Fallbacks in §9.
10. `delta2_mlp.py`: PointNet-lite kNN features → per-point offset + confidence (~1–2 M params); train on T4; apply before M3 solve; log `‖offset‖` histogram (trained-model evidence).
11. `m2_poisson.py` (offline quality yardstick): conf-weighted normals (kNN-PCA weighted by `c`) → `o3d.geometry.create_from_point_cloud_poisson` → QEM → optional `mvs-texturing` full MRF. Expected `fps≪1`; ledger row is the explainable "not live".

**Phase C — metrics + datasets + comparison wiring**
12. Datasets: download 7-Scenes (chess, fire), DTU (2–3 scans), T&T (Truck, Barn) into `data/` (Kaggle: attach as dataset sources or fetch with `enable_internet=true`). Add loaders that emit GT `{c2w,K,depth,points}`.
13. Wire `comparison.py` adapters to the same BUNDLE+ledger (import-and-call per repo README; do not fake signatures). Leave execution for the next pass.
14. `run_kaggle.py` + `kaggle/push.py`: `push` (writes `/kaggle/working/out`), `status`, `output` loop; script sets internal timeout < 12 h and saves to `/kaggle/working` only.

**Phase D — run + package**
15. Execute M4 → M1 → M3 → M2 on the self-contained clip **and** on 7-Scenes/DTU/T&T; each method twice (T4 uncapped + `cap_4gb`).
16. Emit dashboard + `ledger.csv` + `out/` v3r bundles per method; verify `v3r` reload; collect the log.

## 7. Per-method acceptance (the contribution)
| Method | Live? | Must show | Pass condition |
|:--|:--|:--|:--|
| **M1** TSDF+StreamTex | yes | P1–P5, heldout PSNR, fps@4GB | `fps@4GB ≥ 1` and peak `< 4 GB` |
| **M3** VKSR+Δ2 | yes | chunk↔VRAM curve, `‖Δ2 offset‖` hist, seam_CD | `fps@4GB ≥ 1`, peak `< 2.5 GB`, structured offsets |
| **M4** voxel | yes | occupancy fill, aliasing, fps | always `≥1 fps / 4 GB` (floor) |
| **M2** Poisson+MRF | no | heldout PSNR (highest), fps≪1 | labelled OFFLINE; quality ceiling |

All four emit the **same** ledger probes + ATE/RPE + geom + depth + photometric → apples-to-apples.

## 8. Metrics recorded "throughout" (per method, per stage)
- **Pose:** ATE, RPE_trans, RPE_rot (m / m / deg) — `pose_metrics`. For self-contained clips: ATE vs Solv3R offline reference (labelled).
- **Geometry (mesh-sampled 200K pts vs GT):** Chamfer, acc, comp, F1@τ, NC, Hausdorff — `geom()`.
- **Depth:** AbsRel, δ1 (scale-aligned) — `depth()`.
- **Offline pose/pointmap:** AUC@3, AUC@30, Rel.L2, InlierRatio — `auc_ir()`.
- **Mesh/texture:** faces, file MB, watertight %, heldout PSNR/SSIM/LPIPS, decimation Hausdorff, seam_grad.
- **System:** peak VRAM, per-stage ms (fe/mesh/tex/post), achieved fps, **fps@4GB**.
- **3D-structure gate:** `cloud_metrics`/`check_3d` (fails flat/collapsed clouds).

## 9. Risks & fallbacks
- **VKSR install on Kaggle** (PyTorch/CUDA/faiss/`point_cloud_utils`): if `pip`/conda build fails, M3 falls back to **NKSR** (heavier) or to **M1 mesh + Δ2 head** so the "trained component" story survives; log the failure as a result.
- **NKSR / mvs-texturing compile** (CUDA build / cmake+libtbb): keep these **offline/T4-only**, behind feature flags; never block M1/M3/M4 live path.
- **1050 Ti 4 GB**: `cap_4gb()` + `local4gb` preset; if M3 OOMs, auto-downgrade to M1 (Δ6 controller behaviour) and record the OOM number.
- **bf16 on T4**: Solv3R autocast uses bf16; T4 has no bf16 → force fp16 in `run_kaggle.py`/config (Kaggle T4 requires fp16).
- **Dataset download size**: DTU/T&T are large; cache to `/kaggle/working` and reuse via Kaggle dataset sources to avoid re-download.

## 10. Validation
- `v3r_writer` output reloads via `core/pointcloud.build_point_cloud` and `check_3d` PASS.
- Each live method: `budget_ok(...)` asserts `< 4 GB` under `cap_4gb()`; `fps@4GB ≥ 1` for M1/M3/M4.
- ATE/RPE finite and consistent across M1–M4 (shared frontend) and within paper range on 7-Scenes.
- Held-out PSNR ordering sanity: M2 ≥ M1 ≳ M3 > M4 (explainable quality ladder).
- Kaggle run: `status=complete`, `output` contains `out/*/ledger.csv` + logs, no unhandled traceback.

## 11. Out of scope (this pass)
- Executing comparison models (wired only).
- Δ7 GS refinement, Blender plugin UI, ONNX re-export.
- Claiming SOTA dense Chamfer (parity is fine).

## 12. Open questions
- None blocking. (Kaggle token must be created by you before Phase D; local run needs `pip install open3d scikit-image lpips pyrender point_cloud_utils` + `vksr`.)
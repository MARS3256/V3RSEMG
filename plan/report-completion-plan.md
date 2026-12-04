# Plan — Completing the V3RSEMG Results Report

Goal: turn the working 4-method pipeline into a submission-ready results report with official metrics, comparison models, ablations, and figures.

---

## Phase A — Lock the methods (fast)
1. Canonical set now: **M4** (live 4 GB floor), **M3** (trained Δ2 + Poisson fallback), **M2** (offline quality). M1 dropped (no `VoxelBlockGrid` in the open3d build).
2. `out/M4`, `out/M3`, `out/M2` each have `mesh.glb` + `preview.png` + `ledger.csv` + `results.json`.
3. Capture the **preview images** + a **VRAM bar** + a **fps@4GB vs held-out PSNR** scatter.
4. Freeze `out/` as the canonical self-contained result.

## Phase B — Ground truth + official metrics
1. Download small GT sets: **7-Scenes chess/fire** (poses), **DTU** 2–3 scans (mesh + `alignment.csv`), **Tanks & Temples** Truck/Barn (laser mesh + transform).
2. Run each method on each GT scene; compute with `metrics_official`: **ATE/RPE**, **reloc med cm/° + %within**, **AUC@3/@30**, **AbsRel/δ1**, **Chamfer/F1@τ/NC/Hausdorff** (official alignment for DTU/T&T).
3. Produce the **master geometry/pose table** (methods × scenes).

## Phase C — Comparison models (adapters)
1. Write one adapter per model emitting the shared schema: **VGGT, π³, DA3-L, SLAM3R** (frontends), **NKSR, VKSR vanilla** (meshers), **2DGS** (per-scene ref), **ODM** (CPU baseline).
2. Run `evaluate.py <adapter_output> <dataset>` → same columns as ours.
3. Assemble the **supervisor's comparison table** (ours + external, identical protocol).

## Phase D — Ablations & the persuasive figures
1. **Ablation grid** (Base → +Δ1 → +Δ2 → +Δ3 → +Δ6): DTU Chamfer, sparse Chamfer, peak VRAM, seam artifacts, 4 GB fit.
2. **Noise/subsample sweep** (σ = 0/1/2/5 %, keep = 100/50/25/10 %) → the **sparse/noisy Chamfer curve** (ours above vanilla VKSR) — the single most persuasive figure.
3. **Qualitative grid**: ODM vs 2DGS vs ours (textured mesh + close-up).

## Phase E — Write the report
1. Sections: thesis/gap → method (M1–M4 + Δ1–Δ6) → metric protocol → results tables → ablations → related work → honest framing.
2. Embed the mermaid pipeline + all figures; state the official-alignment vs self-alignment distinction.
3. Submit `report/report.md` + `out/` bundles + figures.

---

## Papers to benchmark / cite (few, high-signal)
| Paper | Why | Use in report |
|:--|:--|:--|
| **VKSR** (ECCV'26) | our backbone; its stated sparse/noisy weakness + "learned prior mean" future work = Δ1/Δ2 | primary baseline + motivation |
| **NKSR** (CVPR'23) | quality path (Δ6) + official DTU/T&T eval scripts | quality backend + eval protocol |
| **DUSt3R / VGGT** | feed-forward pose+points; AUC/pose protocol | frontend comparison + Table-3 columns |
| **2DGS / SuGaR** | per-scene GS→mesh, best geometry baseline | Route-A3 baseline |
| **ODM / COLMAP+OpenMVS** | classical drone photogrammetry | Route-D honest baseline |
| **Raw-Obs Artist Mesh** | noisy pc→artist mesh (object scale) | closest prior art to differentiate |

## Risks
- M1 CUDA path must be validated on real NVIDIA (Colab fell back to CPU) — run once on the 1050 Ti/T4.
- DTU/T&T official alignment files are required for published-number parity; internal ranking uses Umeyama.
- 2DGS/ODM/NKSR installs are heavy — keep them offline/T4-only, never block the live path.
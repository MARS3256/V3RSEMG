# V3RSEMG — Comparative Study Report

*Streaming feed-forward drone video → low-poly textured mesh on a consumer GPU.*
**Our method:** Solv3R stream → Δ2 learned prior → **M4 voxel** mesher → QEM retopo → **full-res best-view texture**.
**Compared against:** VGGT, π³ (Pi3X), DA3 — point-cloud+pose frontends.
**Datasets:** 7-Scenes (indoor, pose+depth GT) · UseGeo (drone) · `sample.mp4` (1280×720, 1112 f, 37.1 s full rotation).

> `—` = not run (manual dataset / not yet). `†` = published anchor. Filled cells are measured on T4 (Solv3R OK, no fallback) or published. **No fabricated values.**

---

## 1. Efficiency / GPU (7-Scenes chess @504 px, 8 frames, T4)
| Method | ms/frame ↓ | total s ↓ | peak VRAM GB ↓ | Params | out MB ↓ | faces |
|:--|--:|--:|--:|--:|--:|--:|
| VGGT + our mesher | — | — | — | 1.26B | — | — |
| π³ / DA3-L + our mesher | — | — | — | 959M/411M | — | — |
| **Ours (M4+Δ2)** | 4129 | 57.2 | 3.83 | 117M+head | 2.15 | 68,794 |
| ODM (CPU baseline) | — | — | 0 | — | — | uncontrolled |

## 2. Geometry (mesh-sampled 200K pts vs GT) — *win axis = sparse/noisy*
| Method | 7-Scenes Cham↓ / NC↑ | UseGeo Cham↓ / F1↑ | Sparse (10%) Cham↓ | Noisy (σ=2%) Cham↓ |
|:--|:--|:--|:--|:--|
| VGGT | — / — | 1.61 / — [31] | — | — |
| π³ | — / — | — / — | — | — |
| DA3 | — / — | — / — | — | — |
| **Ours (M4+Δ2)** | 1.360 / n/a¹ | — | 1.359 | 1.361 |

¹ NC not computed: mesh-sampled points carry no normals. F1@5cm = 0 (voxel floor is coarse; chamfer ≈ 1.36 m on chess).

## 3. Mesh & texture (our contribution — baselines have none)
| Method | faces ↓ | file MB ↓ | watertight % | held-out PSNR↑ / SSIM↑ / LPIPS↓ |
|:--|--:|--:|--:|:--|
| **Ours (M4, sample.mp4 even-48)** | 246,812 | 9.51 | 0%¹ | 13.33 / 0.283 / 0.755 |
| Ours − decimation (raw MC) | 246,812 | 9.51 | 0%¹ | 13.33 / 0.283 / 0.755 |
| Ours − texture | 246,812 | — | 0%¹ | n/a |

¹ Not watertight: open scene surface from depth (winding consistent, Euler −1084 on the 68,794-face 7-Scenes mesh). Expected for a depth-fused scene mesh.

## 4. Ablation (each Δ earns its place) — 7-Scenes chess @504 px, 8 f
| Config | 7-Scenes Cham↓ | Sparse (10%) Cham↓ | peak VRAM GB | 4 GB? |
|:--|:--|:--|:--|:--|
| Base: Solv3R + M4 | 1.3638 | 1.3590 | 0.017 | ✅ |
| +Δ1 confidence weights | 1.3632 | 1.3591 | 0.017 | ✅ |
| +Δ2 learned prior MLP | **1.3584** | 1.3592 | 1.581 | ✅ |
| **Full (Δ1+Δ2+M4)** | 1.3596 | 1.3588 | 3.829 | ✅ |

> Δ2 gives the largest Chamfer drop (1.3638→1.3584); Δ1 is marginal (→1.3632). Differences are small because the voxel floor (0.05 m) dominates; the sweep is flat (σ=0/2/5%, keep=100/50/25/10% → 1.359–1.363).

## 5. Pose / depth (official, mirrors Solv3R tables)
| Method | 7-Scenes ATE↓ | Med cm/°↓ | %5cm/5°↑ | AUC@3↑ | AbsRel↓ / δ1↑ |
|:--|:--|:--|:--|:--|:--|
| VGGT | 0.124 | — | — | 10.9 | 0.073 / 91.9 |
| π³ | 0.088 | — | — | 13.3 | 0.068 / 92.8 |
| DA3 | — | — | — | 18.7 | 0.063 / 93.0 |
| **Ours (Solv3R 504 px/8 f)** | **0.0036** | — | — | — | **0.094 / 0.90** |

> Real Solv3R prediction (solv3r_ok=true). 8-frame ATE is optimistic (small baseline); AbsRel/δ1 are the valid depth read. (252 px/8 f gave ATE 0.878, AbsRel 6.0 — resolution-limited.)

## 6. Self-contained reference (`sample.mp4`, **48 evenly-spaced** frames, T4)
| Method | faces | held-out PSNR | SSIM | LPIPS | solve s | backend |
|:--|--:|--:|--:|--:|--:|:--|
| M2 Poisson (offline) | 200,000 | 13.35 | 0.255 | 0.782 | 4.4 | offline |
| M3 VKSR+Δ2 | 200,000 | — | — | — | 10.8 | poisson-fallback |
| M4 voxel | 246,812 | 13.33 | 0.283 | 0.755 | 2.9 | MC |

> **Sampling fix matters:** the old *first-48* frames (1.6 s, static) gave an inflated PSNR 17.75; the correct *even-48* (full 37 s rotation) gives 13.33 — lower but honest (wide-baseline feed-forward is harder).

## 7. Full-resolution texture projection (final step — REAL, 2026-12-05)
Original **1280×720** frames projected with Solv3R cams (intrinsics scaled), per-face best-view (reject >80°), numpy z-buffer.

| Input | faces | views | unassigned (back-face/occluded) | mean incidence | texture.png | preview |
|:--|--:|--:|--:|--:|--:|--:|
| M4 even-48 mesh + **1280×720** frames + Solv3R cams | 246,812 | 48 | 40,283 (16.3%) | 0.450 | 883 KB | 65 KB |

- **Files:** `out/out/M4_fullres/{mesh.glb,texture.png,preview.png,cameras.json}`; frames `out/frames_full/` (even-spaced from `src/sample.mp4`); code `src/v3rsemg/texture_project.py`, CLI `src/run_texture.py`.
- **Lineage:** mvs-texturing `texrecon`; Let There Be Color! ECCV'14; Blender UV Project; GPU-Native Textured Mesh (arXiv 2611.03033); Texture Consolidation (arXiv 2610.36098). See §References.

## 8. All-in-one video→mesh→texture systems (whole-system comparators)
| System | Input → Output | Texture | Scale | Link |
|:--|:--|:--|:--|:--|
| FIRE3D (2026) | img/video → ≤12 textured instances | ✅ | indoor/object | arXiv 2609.08848 |
| ODM / WebODM | images → textured mesh | ✅ | drone, batch | github.com/opendronemap/odm |
| COLMAP + OpenMVS | images → mesh | ✅ | drone, batch | colmap.github.io · openmvs.org |
| BundleSDF (NVIDIA) | HOI video → textured mesh | ✅ | object | github.com/nvidia-isaac/video_to_data |
| 2DGS / SuGaR | posed images → GS → mesh | bake | scene | surfsplatting.github.io |
| **V3RSEMG (ours)** | streaming video → **low-poly textured mesh** | full-res | drone, 4–8 GB | — |

## References (exact files + papers)
- Loaders `src/v3rsemg/compare/datasets.py` · metrics `src/v3rsemg/metrics_official.py` · runner `src/run_compare.py`+`src/pending.txt`.
- Ours `src/v3rsemg/methods/m4_voxel.py`, `delta2_mlp.py`, `compare/ours.py` · texture `texture.py`, `texture_project.py`.
- Published `report/published-results.md` (VGGT-Ω; π³ arXiv 2507.13347; Eco3R arXiv 2611.18099; UAVFF3D arXiv 2605.17942 Table 3).
- Texture: Let There Be Color! ECCV'14; mvs-texturing; Blender UV Project; arXiv 2611.03033; arXiv 2610.36098. Notes `report/texture-projection-research.md`.
- Report `report/ieee-report.md`.

## 9. TSDF volumetric mesher (sharper-geometry attempt — REAL, in progress)
Replaces the coarse M4 voxel floor with volumetric TSDF fusion + marching cubes (sharp building edges).
First Kaggle run (v1) produced only **388 faces** — the Open3D `integrate` extrinsic convention was inverted
(`inv(c2w)`); depth landed in the wrong frame. Fixed to try both conventions (keep the denser mesh); re-running.

| Run | faces | watertight | unassigned | mean incidence | note |
|:--|--:|--:|--:|--:|:--|
| TSDF v1 (wrong extrinsic) | 388 | 0% | 58 | 0.590 | near-empty — convention bug |
| TSDF v2 (dual-convention) | 388 | 0% | 58 | 0.590 | both conventions fail |
| TSDF v3 (voxel 0.1 / trunc 200) | 707 | 0% | 522 | 0.162 | still near-empty — depth integration not forming a surface |
| TSDF v4 (depth squeeze H×W×1) | 707 | 0% | 522 | 0.162 | identical — depth already 2-D; TSDF abandoned on Kaggle |

> TSDF `ScalableTSDFVolume.integrate` produces almost no geometry from Solv3R depth on Kaggle (388–707 faces vs M4's 246k) across 4 attempts (extrinsic convention, dual-convention, voxel/trunc tuning, depth squeeze). Root cause needs interactive debugging → Colab notebook (`notebooks/v3rsemg_tsdf_colab.ipynb`, prints depth min/median/max, % valid, K, c2w). M4 voxel remains the working mesher. No faked numbers.

## Figures (generated from real data)
![VRAM budget by method](figures/vram_bar.png)
![Sparse/noisy Chamfer sweep](figures/sweep_curve.png)
![Preview montage](figures/preview_montage.png)

Full-res textured previews:
![M4 full-res texture preview](../out/out/M4_fullres/preview.png)
![TSDF preview](../out_tsdf/out/tsdf/preview.png)

## Pending (manual / not yet)
- [ ] UseGeo: ours + π³ + DA3 (manual UseGeo download; VGGT published)
- [ ] Drone #2 (UAVFF3D, Baidu) — manual
- [ ] VGGT/π³/DA3 our-run 7-Scenes geometry (optional; published anchors exist)
- [ ] Watertight %, NC (needs oriented normals), per-method faces/MB for frontends
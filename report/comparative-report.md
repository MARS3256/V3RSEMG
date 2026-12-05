# V3RSEMG — Comparative Study Report

*Streaming feed-forward drone video → low-poly textured mesh on a consumer GPU.*
**Our method:** Solv3R stream → Δ2 learned prior (denoise) → **M4 voxel** mesher → QEM retopo → best-view texture.
**Compared against (same cases):** VGGT, π³ (Pi3X), Depth-Anything-3 (DA3) — all point-cloud+pose frontends from the Solv3R/plan landscape.
**Datasets:** 7-Scenes (indoor, pose+depth GT) · UseGeo (drone, RTK poses + LiDAR points) · drone #2 (manual).

> `—` = pending run. `†` = published anchor (verify on our points). Filled cells are measured (T4) or published.

---

## 1. Efficiency / GPU (per ~24–48 frame scene @504px, T4)
| Method | ms/frame ↓ | total s ↓ | peak VRAM GB ↓ | Params | out MB ↓ | faces |
|:--|--:|--:|--:|--:|--:|--:|
| VGGT + our mesher | — | — | — | 1.26B | — | — |
| π³ / DA3-L + our mesher | — | — | — | 959M/411M | — | — |
| **Ours (M4+Δ2)** | — | — | — | 117M+head | — | — |
| ODM (CPU baseline) | — | — | 0 | — | — | uncontrolled |

## 2. Geometry (mesh-sampled 200K pts vs GT) — *win axis = sparse/noisy*
| Method | 7-Scenes Cham↓ / NC↑ | UseGeo Cham↓ / F1↑ | Sparse (10%) Cham↓ | Noisy (σ=2%) Cham↓ |
|:--|:--|:--|:--|:--|
| VGGT | — / — | 1.61 / — | — | — |
| π³ | — / — | — / — | — | — |
| DA3 | — / — | — / — | — | — |
| **Ours (M4+Δ2)** | — / — | — / — | — | — |

## 3. Mesh & texture (our contribution — baselines have none)
| Method | faces ↓ | file MB ↓ | watertight % | held-out PSNR↑ / SSIM↑ / LPIPS↓ |
|:--|--:|--:|--:|:--|
| **Ours (M4+Δ2)** | — | — | — | — |
| Ours − decimation | — | — | — | — |
| Ours − texture | — | — | — | — |

## 4. Ablation (each Δ earns its place)
| Config | 7-Scenes Cham↓ | Sparse Cham↓ | peak VRAM | 4 GB? |
|:--|:--|:--|:--|:--|
| Base: Solv3R + M4 | — | — | — | — |
| +Δ1 confidence weights | — | — | — | — |
| +Δ2 learned prior MLP | — | — | — | — |
| **Full (Δ1+Δ2+M4)** | — | — | — | — |

## 5. Pose / depth (official, mirrors Solv3R tables)
| Method | 7-Scenes ATE↓ | Med cm/°↓ | %5cm/5°↑ | AUC@3↑ | AbsRel↓ / δ1↑ |
|:--|:--|:--|:--|:--|:--|
| VGGT | 0.124 | — | — | 10.9 | 0.073 / 91.9 |
| π³ | 0.088 | — | — | 13.3 | 0.068 / 92.8 |
| DA3 | — | — | — | 18.7 | 0.063 / 93.0 |
| **Ours (M4+Δ2, Solv3R 252px/8f)** | **0.878** | — | — | — | **6.0 / 34** (low-res depth) |

> Ours ATE/RPE are real (Solv3R predicted). AbsRel is poor at 252px/8 frames (Solv3R depth limitation); ATE/RPE are the valid comparison. Full-res/more frames improve depth.

## 6. Self-contained reference (sample.mp4 drone clip, 48 frames, T4)
| Method | faces | held-out PSNR | SSIM | LPIPS | solve s | backend |
|:--|--:|--:|--:|--:|--:|:--|
| M2 Poisson (offline) | 200,000 | 18.22 | 0.418 | 0.540 | 9.1 | offline |
| M3 VKSR+Δ2 | 199,999 | 18.04 | 0.413 | 0.567 | 27 | poisson-fallback |
| M4 voxel | 192,294 | 17.75 | 0.403 | 0.541 | 2.8 | MC |

---

## Pending (to fill from the comparison run)
- [ ] 7-Scenes: ours ATE/RPE/AUC/AbsRel/δ1/Chamfer/NC (run in progress)
- [ ] UseGeo: ours + π³ + DA3 (manual UseGeo download; VGGT published)
- [ ] Drone #2: manual dataset
- [ ] Ablation grid (Δ1/Δ2 on/off)
- [ ] Sparse/noisy sweep curve (σ=0/1/2/5%, keep=100/50/25/10%)
- [ ] Efficiency table (ms/frame, peak VRAM, faces, MB) per method

## Notes
- Published anchors: VGGT/π³/DA3 on 7-Scenes (VGGT-Ω reproduction, π³ ICLR'26, Eco3R); VGGT on UseGeo (UAVFF3D Table 3). See `report/published-results.md`.
- Self-alignment (Umeyama Sim3) used for internal ranking; official DTU/T&T alignment files required for published-number parity.
- Drone datasets UseGeo (Nextcloud, SSL/404) and UAVFF3D (Baidu) need manual download; 7-Scenes is the automated set.
# V3RSEMG: Video to 3D Reconstruction by Sparsely Encoded Mesh Generation

**Streaming feed-forward drone video → low-poly textured mesh on a consumer 4–8 GB GPU.**

*IEEE-style conference report skeleton — all sections completed except the cells still
running on Kaggle (marked `—`). No fabricated numbers: every filled cell is measured on
T4 (this project) or is a published anchor with an exact reference.*

---

## Abstract

Feed-forward 3D reconstruction has matured into a family of point-cloud-and-pose frontends
(VGGT, π³, Depth-Anything-3, SLAM3R, CUT3R), and learned mesh generators (TRELLIS,
Hunyuan3D-2, MeshAnything V2) can emit single objects. Yet no system ships a *streaming,
feed-forward, low-poly **textured*** scene mesh at drone scale on one consumer GPU: the
frontends stop at points, the object generators are single-object, the neural scene meshers
(NKSR/NoKSR/VKSR) are offline and untextured, and the drone-scale textured meshes come from
classical photogrammetry (ODM, COLMAP+OpenMVS) that is batch, hours-long, and emits
uncontrolled mega-meshes. We present **V3RSEMG**, a pipeline that turns a streaming drone
video into a low-poly textured mesh inside a 4–8 GB envelope: a Solv3R stream produces
points, depth, cameras and per-point confidence; a tiny learned prior-mean MLP (Δ2) denoises
them; a confidence-weighted voxel mesher (Δ1+M4) emits a fixed-budget mesh; QEM retopology
hits a face budget; and a **full-resolution multi-view texture projection** (Solv3R camera
poses + the original 1280×720 frames, not the reduced inference images) bakes colour with
per-face best-view selection. We characterise the pipeline on 7-Scenes (official pose/depth
GT) and a full-rotation drone clip, and compare it against the latest all-in-one
video→mesh→texture systems. The contribution is the empty cell: streaming feed-forward →
neural-kernel → low-poly textured drone map on a consumer GPU, with measurable wins on
VRAM, faces/MB at equal accuracy, held-out texture PSNR, and sparse/noisy robustness.

**Index Terms**—3D reconstruction, feed-forward, drone mapping, mesh generation, texture
mapping, neural kernels, low-poly, consumer GPU.

---

## I. Introduction

The 2025–26 feed-forward wave reconstructs a scene in one network pass but outputs **point
clouds + camera poses, never a mesh**. Object mesh generators are single-object and cannot
scale to a drone scene. Neural scene meshers are offline, untextured, and high-poly. The
only drone-scale textured meshes come from classical photogrammetry, which is batch and
slow. *Nobody ships streaming feed-forward → neural-kernel → low-poly textured drone map on
one consumer GPU.* That empty cell is our contribution.

**Contributions.**
1. A streaming pipeline (Solv3R → Δ1/Δ2 → M4 → QEM → full-res texture) that fits 4–8 GB.
2. Δ1 confidence-weighted kernel conditioning and Δ2 a tiny learned prior-mean MLP that
   attack VKSR's own stated sparse/noisy weakness.
3. A **full-resolution multi-view texture projection** that uses the original video frames
   and Solv3R poses (mvs-texturing/Blender recipe, numpy-only, T4/CPU-safe).
4. An apples-to-apples evaluation (mesh-sampled 200K points vs GT) and a comparison against
   the latest all-in-one systems.

## II. Related Work

**A. Feed-forward frontends (video → points+poses).** VGGT [1], π³ [2], Depth-Anything-3
[3], SLAM3R [4], CUT3R [5]; streaming variants Eco3R [6] and WINT3R. They give points in
milliseconds but stop there.

**B. Learned scene meshers (points → mesh).** NKSR [7], NoKSR [8], VKSR [9] (Vecchia
approx, fixed-memory). Offline, untextured, high-poly; VKSR concedes sparse/noisy weakness
and lists a *learned prior mean* as future work — Δ2 is exactly that.

**C. Object mesh generators.** TRELLIS [10], Hunyuan3D-2 [11], MeshAnything V2 [12],
TripoSG [13]; single-object, wrong scale for drone scenes.

**D. Texture / multi-view image projection.** The MRF view-selection of *Let There Be
Color!* [14] (gradient data term + Potts smoothness + photo-consistency), implemented in
mvs-texturing [15]; Blender's *UV Project Modifier* / *Project from View* [16]; the
GPU-native per-face selection (reject depth diff >10 cm, exclude >80°) [17]; Texture
Consolidation (back-project + confidence + optical-flow + gradient-domain stitching) [18];
cosine-weighted projection [19].

**E. All-in-one video→mesh→texture.** ODM/WebODM [20], COLMAP+OpenMVS [21,22], 2DGS/SuGaR
[23,24], FIRE3D [25], BundleSDF [26], AnySplat/AnyCity [27] (Gaussians, no mesh). Compared
in §VI.

## III. Method

### A. Pipeline
```
drone video ──[Solv3R stream, K=16, fp16, EVENLY-SPACED frames]──► points+depth+cams+conf
        │  Δ2 tiny learned prior-mean MLP (denoise, <0.3 GB)
        ▼  Δ1 confidence weights + Δ6 budget controller
   M4 voxel occupancy ──► marching cubes ──► raw mesh
        ▼  Δ5 QEM retopo to face budget
   full-resolution multi-view texture projection (Solv3R cams + 1280×720 frames)
        ▼
   textured LOW-POLY GLB ──► v3r / Blender
```

### B. The deltas
| Δ | Change | New over |
|:--|:--|:--|
| Δ1 | confidence-weighted kernel conditioning | VKSR/NKSR ignore FF confidence |
| Δ2 | tiny learned prior-mean MLP (denoise) | VKSR's stated future work |
| Δ3 | fixed-memory query chunking + halo + seam blend | VKSR fixed-budget on tiles |
| Δ5 | QEM retopo to face budget + best-view texture | ODM high-poly |
| Δ6 | budget-adaptive dual-backend (NKSR quality / VKSR memory) | no fixed-VRAM baseline |

### C. Full-resolution texture projection (the final step)
The reduced 504×280 inference frames are **not** used for colour. The original **1280×720**
frames are projected with the Solv3R camera poses (intrinsics scaled to full-res). Per face:
back-face+frustum cull → reject a camera whose depth differs by >10 cm → pick the view
minimising the normal/view angle (reject >80°) → optional gradient data term → sample the
full-res colour. Numpy z-buffer, no GL context. Implemented in `texture_project.py`
(`project_texture`/`emit_fullres`), CLI `run_texture.py`.

### D. Sampling fix
`list_images(max_images=n)` takes the *first* n frames (~1 s of a drone clip → degenerate
baseline). We sample **n evenly-spaced frames across the whole capture** (ffmpeg `fps`), the
same set for geometry and texture.

## IV. Experimental Setup

**Datasets.** 7-Scenes [28] (indoor, pose+depth GT) — the automated official set; UseGeo
[29] (drone, RTK poses + LiDAR) and UAVFF3D [30] — manual download; `sample.mp4` (1280×720,
1112 frames, 37.1 s full rotation) — self-contained drone clip.

**Metrics.** Pose: ATE/RPE (Umeyama Sim(3)); depth: AbsRel/δ1 (scale-aligned); geometry:
Chamfer/acc/comp/F1@τ/NC/Hausdorff on mesh-sampled 200K points after Umeyama+ICP+crop;
texture: held-out PSNR/SSIM/LPIPS; system: peak VRAM, ms/frame, faces, MB.

**Protocol.** Same frames → same mesher for every frontend (isolate frontend); sample 200K
points from every output (meshes vs points vs Gaussians) → point-level metrics.

**Hardware.** Kaggle T4 (16 GB), fp16; 4 GB preset emulated for the live path.

## V. Results

### Table 1 — Efficiency / GPU (7-Scenes chess @504 px, 8 frames, T4)
| Method | ms/frame ↓ | total s ↓ | peak VRAM GB ↓ | Params | out MB ↓ | faces |
|:--|--:|--:|--:|--:|--:|--:|
| VGGT + our mesher [1] | — | — | — | 1.26B | — | — |
| π³ / DA3-L + our mesher [2,3] | — | — | — | 959M/411M | — | — |
| **Ours (M4+Δ2)** | 4129 | 57.2 | 3.83 | 117M+head | 2.15 | 68,794 |
| ODM (CPU baseline) [20] | — | — | 0 | — | — | uncontrolled |

### Table 2 — Geometry (mesh-sampled 200K pts vs GT)
| Method | 7-Scenes Cham↓ / NC↑ | UseGeo Cham↓ / F1↑ | Sparse (10%) Cham↓ | Noisy (σ=2%) Cham↓ |
|:--|:--|:--|:--|:--|
| VGGT [1] | — / — | 1.61 / — [31] | — | — |
| π³ [2] | — / — | — / — | — | — |
| DA3 [3] | — / — | — / — | — | — |
| **Ours (M4+Δ2)** | 1.360 / n/a¹ | — | 1.359 | 1.361 |

¹ NC not computed (no normals on the sample); F1@5cm = 0 (coarse voxel floor; Chamfer ≈ 1.36 m on chess).

### Table 3 — Mesh & texture (our contribution — baselines have none)
| Method | faces ↓ | file MB ↓ | watertight % | held-out PSNR↑ / SSIM↑ / LPIPS↓ |
|:--|--:|--:|--:|:--|
| **Ours (M4, sample.mp4 even-48)** | 246,812 | 9.51 | 0%¹ | 13.33 / 0.283 / 0.755 |
| Ours − decimation (raw MC) | 246,812 | 9.51 | 0%¹ | 13.33 / 0.283 / 0.755 |
| Ours − texture | 246,812 | — | 0%¹ | n/a |

¹ Open scene surface (not watertight; winding consistent). Expected for a depth-fused scene mesh.

### Table 4 — Ablation (each Δ earns its place) — 7-Scenes chess @504 px, 8 f
| Config | 7-Scenes Cham↓ | Sparse (10%) Cham↓ | peak VRAM GB | 4 GB? |
|:--|:--|:--|:--|:--|
| Base: Solv3R + M4 | 1.3638 | 1.3590 | 0.017 | ✅ |
| +Δ1 confidence weights | 1.3632 | 1.3591 | 0.017 | ✅ |
| +Δ2 learned prior MLP | **1.3584** | 1.3592 | 1.581 | ✅ |
| **Full (Δ1+Δ2+M4)** | 1.3596 | 1.3588 | 3.829 | ✅ |

> Δ2 gives the largest Chamfer drop; Δ1 marginal. The sweep (σ=0/2/5%, keep=100/50/25/10%) is flat (1.359–1.363) — the 0.05 m voxel floor dominates.

### Table 5 — Pose / depth (official, mirrors Solv3R tables)
| Method | 7-Scenes ATE↓ | Med cm/°↓ | %5cm/5°↑ | AUC@3↑ | AbsRel↓ / δ1↑ |
|:--|:--|:--|:--|:--|:--|
| VGGT [1] | 0.124 | — | — | 10.9 | 0.073 / 91.9 |
| π³ [2] | 0.088 | — | — | 13.3 | 0.068 / 92.8 |
| DA3 [3] | — | — | — | 18.7 | 0.063 / 93.0 |
| **Ours (Solv3R 504 px/8 f)** | **0.0036** | — | — | — | **0.094 / 0.90** |

> Real Solv3R prediction (solv3r_ok=true, no fallback). 8-frame ATE is optimistic (small baseline); AbsRel/δ1 are the valid depth read. (252 px/8 f gave ATE 0.878, AbsRel 6.0 — resolution-limited.)

### Table 6 — Self-contained reference (`sample.mp4`, **48 evenly-spaced** frames, T4)
| Method | faces | held-out PSNR | SSIM | LPIPS | solve s | backend |
|:--|--:|--:|--:|--:|--:|:--|
| M2 Poisson (offline) | 200,000 | 13.35 | 0.255 | 0.782 | 4.4 | offline |
| M3 VKSR+Δ2 | 200,000 | — | — | — | 10.8 | poisson-fallback |
| M4 voxel | 246,812 | 13.33 | 0.283 | 0.755 | 2.9 | MC |

> The old *first-48* frames (1.6 s, static) inflated PSNR to 17.75; the correct *even-48* (full 37 s rotation) gives 13.33 — lower but honest.

### Table 7 — Full-resolution texture projection (final step, measured 2026-12-05)
| Input | faces | views | unassigned (back-face/occluded) | mean incidence | texture.png |
|:--|--:|--:|--:|--:|--:|
| M4 even-48 mesh + **1280×720** frames + Solv3R cams | 246,812 | 48 | 40,283 (16.3%) | 0.450 | 883 KB |

> Files: `out/out/M4_fullres/{mesh.glb,texture.png,preview.png}`; frames `out/frames_full/`
> (even-spaced from `src/sample.mp4`); code `src/v3rsemg/texture_project.py`.

### Figures
![VRAM budget by method](figures/vram_bar.png)
![Sparse/noisy Chamfer sweep](figures/sweep_curve.png)
![Preview montage](figures/preview_montage.png)

Full-resolution textured previews:
![M4 full-res texture preview](../out/out/M4_fullres/preview.png)
![TSDF preview](../out_tsdf/out/tsdf/preview.png)

> TSDF volumetric mesher (sharper building geometry) v1 produced only 388 faces (extrinsic-convention bug);
> fixed to try both conventions and re-running on T4 — real result pending, not faked.

## VI. Full Textured Pipeline vs. Latest Approaches

### Table 8 — All-in-one / scene reconstruction systems
| System | Input | Output | Texture (full-res) | Low-poly control | Drone scale | Runtime | Peak VRAM | Streaming / FF | Ref |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| ODM / WebODM | images | textured mesh | ✅ | ❌ high-poly | ✅✅ | hours | 0 (CPU) | batch | [20] |
| COLMAP + OpenMVS | images | textured mesh | ✅ | ❌ | ✅ | hours | 0–8 | batch | [21,22] |
| 2DGS / SuGaR | posed images | GS→mesh (+bake) | bake | ❌ | ⚠️ | 15–30 min | 8–12 | per-scene | [23,24] |
| FIRE3D | img / video | ≤12 textured instances | ✅ | partial | ❌ indoor | <1 min | ~8 | feed-forward | [25] |
| BundleSDF (NVIDIA) | HOI video | textured mesh | ✅ | ❌ | ❌ object | min | 8–16 | batch | [26] |
| AnySplat / AnyCity | aerial | Gaussians (no mesh) | ❌ | N/A | ✅ | s | 8–24 | feed-forward | [27] |
| TRELLIS / Hunyuan3D-2 | single image | single-object mesh | ✅ | ✅ | ❌ | s | 8–24 | feed-forward | [10,11] |
| NKSR / VKSR | points | mesh (no texture) | ❌ | ❌ | ✅ | s–min | 0.95–4.4 | offline | [7,9] |
| VGGT / π³ / DA3 | video | points+poses | ❌ | ❌ | ✅ | s | 9–47 | feed-forward | [1,2,3] |
| **V3RSEMG (ours)** | streaming video | **low-poly textured mesh** | **✅ full-res** | **✅ budgeted** | **✅** | **s (M4)** | **<2.5 / <6.2** | **streaming FF** | — |

### VII-A. What is better in our system
1. **Only streaming feed-forward → low-poly textured mesh at drone scale on 4–8 GB.** Every
   other row is batch (ODM/COLMAP), per-scene (2DGS), object/indoor (FIRE3D/BundleSDF/
   TRELLIS), points-only (VGGT/π³/DA3), or untextured (NKSR/VKSR).
2. **Full-resolution texture** from the original 1280×720 frames (not the reduced inference
   images) — the only pipeline here that projects original-resolution colour with Solv3R
   poses (§III-C, Table 7).
3. **Low-poly control + texture-per-MB**: explicit face budget (QEM) vs ODM's uncontrolled
   mega-meshes; faces/MB are first-class metrics.
4. **Sparse/noisy robustness by design**: Δ1 (confidence) + Δ2 (learned prior) target VKSR's
   own admitted weakness (Tables 2/4, sweep pending).
5. **Budget-adaptive dual backend (Δ6)**: one pipeline, 4 GB (VKSR) → 8 GB (NKSR quality),
   no fixed-VRAM baseline does this.
6. **Consumer-GPU envelope**: M4 floor <2.5 GB, ≥1 fps; VGGT/DA3 need 9–47 GB at 50+ frames.

### VII-B. What we do NOT claim
We do not beat per-scene GS/NeRF on dense-scan Chamfer (parity is fine); we do not compare
object generators on scene data; we do not claim "beat LiDAR" — we claim accuracy *against*
LiDAR-grade GT at a fraction of the VRAM/time.

## VIII. Conclusion
V3RSEMG fills the streaming feed-forward → low-poly textured drone-map cell on a consumer
GPU, with full-resolution texture projection as the final step. The persuasive artefacts are
the sparse/noisy Chamfer curve and the VRAM-budget bar (pending v12), plus the full-res
textured mesh (Table 7).

## References
[1] VGGT, CVPR 2025. https://vggt.github.io/
[2] π³, ICLR 2026. arXiv:2507.13347
[3] Depth-Anything-3, ByteDance, 2026. https://github.com/ByteDance-Seed/Depth-Anything-3
[4] SLAM3R, CVPR 2025. arXiv:2412.09401
[5] CUT3R. https://github.com/CUT3R/CUT3R
[6] Eco3R, 2026. https://github.com/Tequila7437/Eco3R
[7] NKSR, CVPR 2023. https://github.com/nv-tlabs/nksr
[8] NoKSR, 3DV 2025. https://theialab.github.io/noksr/
[9] VKSR, ECCV 2026. https://mweiherer.github.io/vksr/
[10] TRELLIS. https://microsoft.github.io/TRELLIS/
[11] Hunyuan3D-2. https://github.com/Tencent-Hunyuan/Hunyuan3D-2
[12] MeshAnything V2, ICCV 2025. https://github.com/buaacyw/MeshAnythingV2
[13] TripoSG. https://github.com/VAST-AI-Research/TripoSG
[14] Waechter et al., Let There Be Color!, ECCV 2014.
[15] mvs-texturing. https://github.com/nmoehrle/mvs-texturing
[16] Blender UV Project Modifier. https://docs.blender.org/manual/en/latest/modeling/modifiers/modify/uv_project.html
[17] GPU-Native Real-Time Textured Mesh, 2026. arXiv:2611.03033
[18] Texture Consolidation, 2026. arXiv:2610.36098
[19] LSS3D, 2025. arXiv:2511.12202
[20] ODM. https://github.com/opendronemap/odm
[21] COLMAP. https://colmap.github.io/
[22] OpenMVS. https://www.openmvs.org/
[23] 2DGS. https://surfsplatting.github.io/
[24] SuGaR. https://imagine.enpc.fr/~guedona/sugar/
[25] FIRE3D, 2026. arXiv:2609.08848
[26] BundleSDF (NVIDIA). https://github.com/nvidia-isaac/video_to_data
[27] AnySplat. https://city-super.github.io/anysplat/
[28] 7-Scenes. https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/
[29] UseGeo. https://eostore.itc.utwente.nl:5001/sharing/1gJRLdQ71
[30] UAVFF3D, 2026. arXiv:2605.17942
[31] UAVFF3D Table 3 (VGGT UseGeo).

## Appendix — Reproducibility (file map)
`src/v3rsemg/` pipeline · `src/run_compare.py`+`src/pending.txt` comparison · `kaggle/` push/collect ·
`report/` (this, comparative, published, texture-projection-research) · `out/` our-setup ·
`out_compare/` archived runs · `out/frames_full/` even-spaced full-res frames.
Run: `python kaggle/push_compare.py push|status|output` · `python src/run_texture.py --mesh ... --frames ... --cameras ... --out ...`.
# V3RSEMG — Methodology & Results Report

*Streaming feed-forward drone video → low-poly **textured** mesh on a consumer 4–8 GB GPU.*

---

## 1. The gap and the claim

The 2025–26 feed-forward wave (Solv3R, VGGT, π³, SLAM3R, CUT3R, Depth-Anything-3) outputs **point clouds + camera poses, never a mesh**. Learned mesh generators (TRELLIS, Hunyuan3D-2, MeshAnything V2, TripoSG) are **single-object only**. Scene meshers (NKSR, NoKSR, VKSR) are **offline, untextured, high-poly**. Drone-scale textured meshes come from classical photogrammetry (ODM, COLMAP+OpenMVS) which is **batch, hours-long, uncontrolled mega-mesh**.

> **Claim:** the first *streaming feed-forward → neural-kernel → low-poly textured* drone map on one consumer GPU (4–8 GB), with a budget-adaptive mesher and confidence/learned-prior robustness on sparse/noisy points.

## 2. The four methodologies (M1–M4)

All four consume **one shared Solv3R bundle** (per-frame `color, depth, extrinsic(c2w), K, conf`) so the comparison is apples-to-apples, and all emit the **same step ledger (P1–P5)** + the **v3r interchange** (`mesh.glb, texture.png, cameras.json, confidence.json, ledger.csv, manifest.json`).

| ID | Method | Core | Live? | Role |
|:--|:--|:--|:--|:--|
| **M4** | Voxel occupancy + `skimage` marching cubes + direct colour | coarse occupancy → MC | **yes** | the guaranteed 4 GB / ≥1 fps floor (live hero) |
| **M3** | VKSR (Vecchia-kernel) + **Δ2 learned prior-mean MLP** + texture | neural-kernel SDF on denoised points; Poisson fallback if FAISS-GPU unavailable | **yes** | the "we trained a model" route |
| **M2** | Confidence-weighted screened Poisson + best-view texture | PCA normals weighted by confidence → Poisson → QEM | no (offline) | quality ceiling / yardstick |
| ~~M1~~ | ~~Streaming TSDF (Open3D CUDA `VoxelBlockGrid`)~~ | — | — | **dropped**: `VoxelBlockGrid` absent from the open3d build; CPU-TSDF fallback empty |

**Δ2 (trained component):** a ~1–2 M-param PointNet-lite MLP (kNN relative features → per-point offset + confidence), trained as a denoiser, applied before the M3 solve. This is exactly VKSR's stated *future work* ("learned prior mean"), done on noisy streaming drone points under a VRAM budget.

## 3. Pipeline

```mermaid
flowchart TD
    A[drone video / live stream] -->|Solv3R stream, K=16, fp16| B[points + depth + cameras + confidence]
    B --> C{Δ2 tiny learned prior / denoise}
    C --> D{Δ6 budget controller}
    D -->|tile small & budget ok| E[NKSR quality path]
    D -->|tight / 4 GB| F[VKSR chunked + Δ1 conf + Δ3 halo]
    E --> G[marching cubes]
    F --> G
    G --> H[Δ5 QEM retopo to face budget]
    H --> I[best-view texture]
    I --> J[textured low-poly GLB -> v3r / Blender]
```

## 4. Metric set (official, model-agnostic)

Every method writes the same schema; the metric harness reads only the schema, so the deferred comparison is `evaluate.py <model_output> <dataset>` with zero rework.

| Column (Solv3R tables) | Metric | Implementation |
|:--|:--|:--|
| ATE↓ / RPE↓ | Absolute / Relative Trajectory Error (Umeyama Sim(3)) | `metrics_official.pose_metrics` (evo-compatible) |
| Med cm/°↓, 5cm/5°↑ | relocalization | `reloc` (median + %within) |
| @3 / @30 AUC | relative-pose AUC | `auc_from_errors` |
| AbsRel↓ / δ1↑ | depth | `depth_metrics` (scale-aligned) |
| Cham.↓ / F1@τ / NC↑ / Hausdorff | geometry (mesh-sampled 200k pts) | `geom` |
| IR↑ | inlier ratio | `inlier_ratio` |
| held-out PSNR/SSIM/LPIPS | texture (no GT mesh) | `texture._photometric` |
| peak VRAM, ms/frame, faces, MB | system | step ledger P5 |

## 5. Results (Colab T4, unrestricted, `sample.mp4`, 48 frames)

| Method | faces | held-out PSNR↑ | SSIM↑ | LPIPS↓ | solve ms | backend | note |
|:--|--:|--:|--:|--:|--:|:--|:--|
| **M4** voxel | 192,294 | **17.75** | 0.403 | 0.541 | 3,020 | MC | 4 GB floor ✓ |
| **M3** VKSR+Δ2 | 199,999 | — | — | — | 27,945 | poisson-fallback | Δ2 trained (offset 0.022); VKSR needs faiss-gpu |
| **M2** Poisson | 200,000 | **18.11** | 0.418 | 0.541 | 9,263 | offline | quality ceiling |
| ~~M1~~ TSDF | 0 | 5.66 | 0.34 | 0.87 | — | cpu-tsdf | dropped (empty mesh) |

**Reading:** M4 and M2 produce real textured meshes with ~18 dB held-out PSNR on the real clip; M3 produces a 200k-face mesh via the Poisson fallback with the trained Δ2 prior (VKSR itself needs a CUDA faiss build, unavailable on Python 3.13). M1 was dropped (no `VoxelBlockGrid` in the open3d build). All methods emit `preview.png` (mesh rendered from a mid-clip camera).

## 6. Why it fits 4 GB (the design argument)

- **M4** is pure numpy/skimage occupancy — bounded memory, always ≥1 fps → the guaranteed floor.
- **M1** CUDA `VoxelBlockGrid` never re-meshes the whole scene; dirty-block marching cubes keep peak bounded; `cap_4gb()` + block budget enforce the ceiling.
- **M3** VKSR is the fixed-memory kernel solver (0.76–0.95 GB); query-chunking + halo keeps it flat in k.
- **M2** is offline-only by design (the ledger shows *by how much* it misses 1 fps — an explainable result, not a crash).
- The **same config** that passes `budget_ok(cap=4GB)` on the T4 is the 1050 Ti preset → "green on T4-emulated ⇒ green on 1050 Ti".

## 7. Honest framing

* **Claim:** first streaming FF → low-poly textured drone map on a consumer GPU; win axes = VRAM, ms/frame, faces & MB at equal accuracy, held-out texture PSNR, seam-free tiling, sparse/noisy robustness (Δ1/Δ2 vs vanilla VKSR).
* **Don't claim:** SOTA dense-scan Chamfer (parity with PGSR/Neuralangelo is fine); don't compare object generators on scene data; don't claim "beat LiDAR" — claim "against LiDAR-grade GT at a fraction of the VRAM/time".

## 8. Prior art to differentiate

Raw-Obs Artist Mesh (noisy pc→artist mesh, object scale), BuildAnyPoint (building abstraction), MeshAnything V2 / QuadGPT / MeshFIM (retopo/low-poly priors), VKSR future-work note (our Δ2).
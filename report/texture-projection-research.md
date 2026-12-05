# Texture / Multi-View Image Projection — Research Notes

*Compiled 2026-12-05. Exact links used for the V3RSEMG report. This is the research
base for the final pipeline step: project the **full-resolution** video frames onto the
mesh using Solv3R camera poses (not the reduced 252/504 px inference images).*

---

## 1. The classic formulation — "Let There Be Color!" (the MRF view-selection)

Waechter, Moehrle, Goesele, *Let There Be Color! Large-Scale Texturing of 3D Reconstructions*, ECCV 2014.
PDF: https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/ECCV_2014/papers/8693/86930836.pdf
Mirror: https://download.hrz.tu-darmstadt.de/pub/FB20/GCC/paper/Waechter-2014-LTB.pdf

Energy minimized with graph-cuts / α-expansion:
`E(l) = Σ_Fi E_data(Fi,li) + Σ_(Fi,Fj) E_smooth(Fi,Fj,li,lj)`
- **Data term** = image gradient magnitude inside the face's projection (prefers sharp, close, well-resolved views): `E_data = −∫ φ(Fi,li) ‖∇I_li(p)‖² dp`.
- **Photo-consistency** = mean-shift over per-view mean colours to reject occluders / outliers.
- **Smoothness** = Potts model `[li ≠ lj]` (compact, seam-minimizing patches).

## 2. mvs-texturing (Nöllre, the tool we already cite)

Repo: https://github.com/nmoehrle/mvs-texturing
`texrecon` pipeline: import images → texture views → build face adjacency graph → data costs → **MRF view selection (graph cut)** → UV pack → texture.
Data cost = gradient magnitude (same family as §1); smoothness = Potts.
DeepWiki pipeline overview: https://deepwiki.com/nmoehrle/mvs-texturing/3-texturing-pipeline

## 3. Blender — how the DCC does it (the "function in Blender" the user means)

- **UV Project Modifier** (non-destructive, projector object): each face chooses the *closest and best-aligned projector with its surface normal*; up to 10 projectors; emits from the projector's −Z axis; camera projectors honour perspective/ortho + aspect/scale.
  Manual: https://docs.blender.org/manual/en/latest/modeling/modifiers/modify/uv_project.html
- **UV → Project from View** (destructive, one-shot): projects selected faces through the current view/camera; options Orthographic, Camera Bounds, Correct Aspect, Clip/Scale to Bounds.
  Manual: https://docs.blender.org/manual/en/latest/modeling/meshes/editing/uv.html
- Note the documented limitation we must handle: perspective projection on low-poly + vertices behind camera → subdivide / clip. Our per-face sampling + backface/angle cull avoids both.

## 4. Modern (2025–26) texture mapping / consolidation

- **Texture Consolidation of Generated Multi-View Renderings**, Liu, Wang, Kim, Kazhdan, 2026.
  arXiv: https://arxiv.org/pdf/2610.36098 · project: https://hliuw.github.io/texture-consolidation/ · code: https://github.com/hliuw/TextureConsolidation
  Pipeline = back-project renderings → per-texel **normal+depth confidence** → optical-flow registration on the mesh → **gradient-domain stitching**. Directly the "project from many views, resolve seams" recipe.
- **GPU-Native Real-Time Textured Mesh Reconstruction with Seam-Aware Multi-View Radiometric Correction**, 2026.
  arXiv: https://arxiv.org/abs/2611.03033
  Per-face **view selection**: reject a camera if a vertex depth differs from the camera depth by > **10 cm**; pick the view minimizing the angle between face normal and view direction, **excluding > 80°**; then a per-camera low-frequency gain field removes exposure seams. (This is the exact rule set we implement.)
- **LSS3D** (2025) cosine-weighted multi-view projection: `Col(v)=Σ_i V(v,i)(n_i·n_v)² Col_i / Σ_i V(v,i)` — https://arxiv.org/html/2511.12202
- **SeqTex** (2025) end-to-end UV-texture from video diffusion — https://doi.org/10.1145/3757377.3763863
- **Texture-Guided Gaussian-Mesh Joint Optimization** (2025) — https://arxiv.org/html/2511.03950

## 5. All-in-one video → mesh → texture systems (our whole-system comparators)

| System | Input → Output | Texture | Scale | Link |
|:--|:--|:--|:--|:--|
| **FIRE3D** (2026) | single img / casual video → ≤12 textured instances | ✅ feed-forward | indoor/object | https://arxiv.org/html/2609.08848 · https://xiahongchi.github.io/Fire3D/ |
| **ODM / WebODM** | images → textured mesh | ✅ | drone ✅ | https://github.com/opendronemap/odm |
| **COLMAP + OpenMVS** | images → mesh | ✅ | drone ✅ | https://colmap.github.io/ · https://www.openmvs.org/ |
| **BundleSDF (NVIDIA v2d)** | HOI video → textured mesh | ✅ | object | https://github.com/nvidia-isaac/video_to_data/tree/main/reconstruction/modules/v2d_hoi_object_reconstruction |
| **2DGS / SuGaR / GS2Mesh** | posed images → GS → mesh (+bake) | ✅ bake | scene | https://surfsplatting.github.io/ · https://imagine.enpc.fr/~guedona/sugar/ |
| **Helix4D** (2026) | video → 4D textured mesh | ✅ | object 4D | https://arxiv.org/html/2605.26109 |
| **AnySplat / AnyCity** | aerial → GS (no mesh) | ❌ | drone | https://city-super.github.io/anysplat/ |
| **V3RSEMG (ours)** | streaming video → **low-poly textured mesh** | ✅ full-res projection | drone/scene, 4–8 GB | — |

**Gap our system fills:** the only *streaming feed-forward → low-poly textured* path at
drone scale on one consumer GPU; FIRE3D/BundleSDF are object/indoor; ODM/COLMAP are
batch CPU/GPU hours; GS methods output Gaussians or need per-scene optimisation.

## 6. What we implement (full-res projection)

`src/v3rsemg/texture_project.py` — `project_texture(mesh, images_fullres, c2w, K_fullres)`:
per-face best-view by **min normal/view angle (reject >80°)** + **depth-consistency (<10 cm)**
+ **gradient data term**, confidence-weighted, sampled from the **original full-resolution**
frames with Solv3R camera intrinsics scaled to full-res. Outputs a textured GLB (vertex
colours + atlas PNG) and a re-rendered preview. This is the mvs-texturing/Blender recipe,
numpy-only (no GL context), T4/CPU-safe.
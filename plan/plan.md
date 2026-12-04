

Link policy for the doc: every model/tool/dataset is inline-clickable. Where I could confirm a stable project page or repo I linked it directly; where I couldn't (a few 2026 papers and some dataset mirrors) I linked a search that resolves to it on page 1 — **swap those for your canonical arxiv/repo URLs before you circulate**, especially Solv3R (your local model).

---

# V3RSEMG — Master Dossier
### Streaming feed‑forward drone video → low‑poly textured mesh on a consumer 8 GB GPU
*Consolidated research record. Read top‑to‑bottom and you have the whole picture: what we build, why, what exists, what we beat, what we must measure, and the 48h plan.*

---

## 0. The thesis and the gap (read this first)

The 2025–26 feed‑forward reconstruction wave — [Solv3R](https://www.google.com/search?q=Solv3R+feed-forward+3D+reconstruction+2026) *(your local model — paste repo here)*, [VGGT](https://vggt.github.io/), [π³](https://pi3-reconstruction.github.io/), [SLAM3R](https://arxiv.org/abs/2412.09401), [CUT3R](https://github.com/CUT3R/CUT3R), [Depth‑Anything‑3](https://github.com/ByteDance-Seed/Depth-Anything-3) — outputs **point clouds + camera poses**, never a mesh. The learned mesh generators — [MeshAnything V2](https://buaacyw.github.io/mesh-anything/), [TRELLIS](https://microsoft.github.io/TRELLIS/), [Hunyuan3D‑2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), [InstantMesh](https://github.com/TencentARC/InstantMesh), [TripoSG](https://github.com/VAST-AI-Research/TripoSG) — are **single‑object only**, useless at drone/scene scale. The scene meshers — [NKSR](https://research.nvidia.com/labs/toronto-ai/NKSR/), [NoKSR](https://theialab.github.io/noksr/), [VKSR](https://mweiherer.github.io/vksr/) — are **offline, untextured, high‑poly**. The drone‑scale textured meshes that *do* exist come from classical photogrammetry — [OpenDroneMap](https://github.com/opendronemap/odm), [COLMAP](https://colmap.github.io/)+[OpenMVS](https://www.openmvs.org/) — which are **batch, hours‑long, and emit uncontrolled mega‑meshes**.

> **Nobody ships *streaming feed‑forward → neural‑kernel → low‑poly *textured* drone map on one consumer GPU.* That empty cell is our contribution.**

Our pitch in one line: *take noisy streaming points from Solv3R, mesh them with a confidence‑weighted, fixed‑memory kernel solver (VKSR backbone, NKSR quality path), retopologize to a face budget, and best‑view‑project texture — all inside a 4–8 GB envelope, as a Blender plugin.*

---

## 1. Recommendations — what the team should try (ranked)

### 1.1 The four routes, and which one we pick

```
A  video ──────────────────────────────► mesh          (direct)
B  video ─► point cloud ─► classical mesher ──────► mesh
C  video ─► point cloud ─► LEARNED meta-model ───► mesh     ← our "trained" story
D  video ─► [existing end‑to‑end system] ────────► textured mesh   ← our baseline to beat
```

| Route | Representatives | Output | Texture | Drone‑scale? | Low‑poly control | VRAM / runtime | Training? | Verdict |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| **A1** direct feed‑fwd scene mesh | [FIRE3D](https://xiahongchi.github.io/Fire3D/) (2026), [PixARMesh](https://www.researchgate.net/publication/401692135_PixARMesh_Autoregressive_Mesh-Native_Single-View_Scene_Reconstruction) (2026) | textured instance meshes | ✅ | ❌ indoor/object | partial | T4, <1 min | pretrained | dream‑like but **wrong scale** |
| **A2** online learned TSDF | [NeuralRecon](https://zju3dv.github.io/neuralrecon/) (CVPR'21) | mesh via MC | ❌ | ❌ indoor | ❌ | real‑time, needs poses | pretrained | the original "video→mesh", indoor + needs GT poses |
| **A3** per‑scene optimization | [Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/), [2DGS](https://surfsplatting.github.io/), [GOF](https://ingra14m.github.io/gof/), [PGSR](https://zju3dv.github.io/pgsr/), [SuGaR](https://imagine.enpc.fr/~guedona/sugar/), [GS2Mesh](https://gs2mesh.github.io/) | mesh (+bake) | bake | ✅ w/ poses | decimate after | 8–24 GB, 15 min–days | per‑scene fit | **our "direct‑mesh" baseline**; best geometry, heavy |
| **A4** object img→mesh | [TRELLIS](https://microsoft.github.io/TRELLIS/), [Hunyuan3D‑2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), [InstantMesh](https://github.com/TencentARC/InstantMesh), [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | single‑object mesh | ✅ | ❌ | ✅ | T4, secs | pretrained | **do NOT compare on drone scenes** — wrong scale |
| **B** pc→classical mesh | Solv3R/VGGT/π³/[SLAM3R](https://github.com/pku-vcl-3dv/slam3r) + [Screened Poisson](https://hhoppe.com/poissonrecon.pdf)/TSDF + QEM + [mvs‑texturing](https://github.com/nmoehrle/mvs-texturing) | low‑poly mesh | ✅ projection | ✅ | ✅ explicit | **4 GB OK**, secs–min | none | **our core route** — cheap, controllable |
| **C** pc→learned meta‑model | [NKSR](https://github.com/nv-tlabs/nksr), [NoKSR](https://github.com/theialab/noksr), [POCO](https://github.com/antonin-zhang/POCO), [SAP](https://pengsida.net/), [Neural‑Pull](https://github.com/mabaorui/NeuralPull); [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2), [Raw‑Obs Artist Mesh](https://arxiv.org/abs/2509.12501) | mesh / artist low‑poly | ❌ (add B's texture) | NKSR/NoKSR ✅; AR family ❌ | AR family ✅✅ | NKSR T4 chunked | pretrained / fine‑tune | **our "meta‑model" route** |
| **D** existing end‑to‑end | [ODM/WebODM](https://github.com/opendronemap/odm), [COLMAP](https://colmap.github.io/)+[OpenMVS](https://www.openmvs.org/), [Meshroom](https://alicevision.org/#meshroom); closed: RealityCapture, Metashape, Pix4D, [DJI Terra](https://www.dji.com/terra) | textured mesh | ✅ | ✅✅ | ❌ high‑poly | CPU–GPU, min–hrs | none | **the honest baseline**, esp. ODM for drone |

**Decision:** ship **Route B as the spine**, add **Route C (NKSR/VKSR + a tiny trained head)** as the "we trained a model" contribution, and benchmark against **Route A3 (2DGS/SuGaR)** and **Route D (ODM)**. Cite A1/A4 as related work only.

### 1.2 The contribution = seven specific deltas (Δ1–Δ7)

Each is a *concrete change* over a named 2026 SOTA; together they are a defensible methodology.

| Δ | Change | New over whom | 8 GB fits? |
|:--|:--|:--|:--|
| **Δ1** | **Confidence‑weighted kernel conditioning** — feed Solv3R per‑point depth confidence into the local GP weights of the mesher | [VKSR](https://mweiherer.github.io/vksr/) / [NKSR](https://github.com/nv-tlabs/nksr) ignore feed‑forward confidence; attacks VKSR's *own stated* sparse/noisy weakness | ✅ |
| **Δ2** | **Tiny learned prior‑mean MLP (1–2 M params)** = the meta‑model; predicts surface offset/denoise before/inside the solve | [VKSR](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8315.pdf) lists "learned prior mean" as **future work** → we do it | ✅ (<0.3 GB infer) |
| **Δ3** | **Fixed‑memory query‑chunking + overlap halo + seam blend** | reproduces VKSR's fixed‑budget property on *drone tiles*; measures seam CD vs naive chunking | ✅ |
| **Δ4** | **Streaming tile scheduler** tied to Solv3R's K=16 window + EXIF/GPS geo‑tiling | drone‑scale out‑of‑core; prior art [out‑of‑core embedded texturing](https://www.sciencedirect.com/science/article/pii/S0167739X22000978), [ODM‑on‑Jetson‑4GB](https://sol.sbc.org.br/index.php/erad-ne/article/download/43325/43091/) | ✅ |
| **Δ5** | **QEM retopo to face budget + best‑view texture** ([mvs‑texturing](https://github.com/nmoehrle/mvs-texturing)) → low‑poly textured GLB | [ODM](https://github.com/opendronemap/odm) gives high‑poly; we give controllable low‑poly + texture‑per‑MB | ✅ (CPU) |
| **Δ6** | **Budget‑adaptive dual‑backend mesher** — runtime controller picks [NKSR](https://github.com/nv-tlabs/nksr) per tile when budget allows (quality) vs [VKSR](https://github.com/mweiherer/vksr) chunked when tight (memory), with graceful 4 GB downgrade | *systems* contribution: one pipeline, 4–8 GB, auto backend — no fixed‑VRAM baseline does this | ✅ |
| **Δ7** *(stretch)* | **Error‑driven selective GS refinement** — only refine high‑error tiles with a compact GS ([EAGLES](https://arxiv.org/abs/2312.04564)/[Mini‑Splatting family](https://github.com/CMLab-Korea/Awesome-Efficient-GS)) | quality‑per‑VRAM win at 8 GB | ⚠️ small tiles |

### 1.3 The "we trained a model" component — two options, do the safe one first

| Option | What | Train cost | Story strength | Risk |
|:--|:--|:--|:--|:--|
| **(2‑safe) Δ2 prior‑mean MLP** | PointNet‑lite kNN features → per‑point offset + confidence; ~1–2 M params | T4, 2–4 h | "learned prior / denoiser" — exactly VKSR's future work | Low ✅ |
| **(1‑upgrade) fine‑tune NKSR/NoKSR kernel** on feed‑forward‑noisy drone patches | the meta‑model *is* the fine‑tuned neural mesher | T4 overnight, chunked (as [NoKSR](https://theialab.github.io/noksr/) trains) | strongest "we trained a reusable model" | Medium ⚠️ |

**Plan:** build (2‑safe) as the guaranteed deliverable; launch (1‑upgrade) overnight as the bonus; report whichever converges.

---

## 2. Start NOW (first 4 hours)

1. **Confirm VRAM** — `nvidia-smi`. GTX 1650 = **4 GB** (hard cap → VKSR‑only path). RTX 3050/4060 = 8 GB → enable NKSR quality path + Δ6. *Design to 4 GB, exploit 8 GB.*
2. **Clone + install:**
   ```bash
   git clone https://github.com/mweiherer/vksr.git
   git clone https://github.com/nv-tlabs/nksr.git
   git clone https://github.com/theialab/noksr.git
   git clone https://github.com/nmoehrle/mvs-texturing.git
   pip install open3d evo lpips scikit-image pyrender
   ```
3. **Cache Solv3R outputs** on one short drone clip (≈50 frames) at K=16, ≤518 px, fp16 → save `.ply` points + `.json` cameras + per‑point confidence. *This is your shared input for every mesher — guarantees apples‑to‑apples.*
4. **Run vanilla [VKSR](https://github.com/mweiherer/vksr) and [NKSR](https://github.com/nv-tlabs/nksr)** on those points. **Record peak VRAM per stage** — the moment NKSR + Solv3R exceeds budget on a 4 GB card, *that OOM number is itself a result* justifying Δ6.
5. **Kick the [ODM](https://github.com/opendronemap/odm) docker baseline** on the same frames (CPU, runs in background) — your Route‑D comparator.

---

## 3. Decoding the Solv3R benchmark tables (so the team reads the supervisor's sheets correctly)

The supervisor pasted Solv3R's own result tables. Here is every column, in plain English.

### 3.1 Table 1 — pose accuracy + streaming cost
| Column | Meaning |
|:--|:--|
| **Cache (MB/view) ↓** | streaming GPU state kept *per incoming frame* (KV/feature cache). Lower = longer drone videos on small GPUs. Solv3R = **2.86** (tiny → our whole premise). |
| **Time (ms) ↓** | per‑frame inference latency. Solv3R = **51**. |
| **Med. ↓ (`a / b`)** | **median camera‑pose error**, format `translation cm / rotation °`. |
| **7‑Scenes 5cm/5° ↑** | % of frames localized within **5 cm AND 5°** (the standard [7‑Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) relocalization criterion). Solv3R = **72.8**. |
| **Cambridge Med. / 25cm/2° ↑** | same on outdoor [Cambridge Landmarks](https://www.google.com/search?q=Cambridge+Landmarks+dataset+relocalization) (25 cm / 2° criterion). Solv3R = **24.9**. |

### 3.2 Table 2 — online / streaming reconstruction
| Column | Meaning |
|:--|:--|
| **Time / Mem** | ms per frame; peak VRAM (GB). |
| **ATE ↓** | Absolute Trajectory Error = RMSE after Sim(3) alignment to GT (metres), on [Sintel](https://sintel.is.tue.mpg.de/) / [TUM‑dyn](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) / [ScanNet](http://www.scan-net.org/). |
| **AbsRel ↓** | mean depth error `|pred−gt|/gt`. **δ ↑** = % pixels with `max(pred/gt, gt/pred) < 1.25`. |
| **Cham. ↓ / NC ↑** | Chamfer distance (pred↔GT surface); Normal Consistency (cosine of normals at nearest neighbours), on 7‑Scenes / [NRGBD](https://www.google.com/search?q=NRGBD+benchmark+surface+reconstruction). |
| **† / ‡ / –** | needs GT intrinsics / uses offline loop‑closure (not truly online) / dense metrics N/A for sparse keyframe SLAM. |

### 3.3 Table 3 — offline batch multi‑view
| Column | Meaning |
|:--|:--|
| **Params (×) / TFLOPs** | model size vs Solv3R's 117 M / compute per forward pass. |
| **@3 / @30** | AUC of relative‑pose accuracy at 3° / 30° thresholds (higher better). |
| **L2 ↓ / IR ↑** | Chamfer‑L2; **Inlier Ratio** = % predicted points within a fixed τ of GT. |
| **K=16** | memory / keyframe‑window variant. |

### 3.4 How each test is actually run
* **Pose:** `evo_ape` / `evo_rpe` — Umeyama Sim(3) align, then RMSE; AUC via relative‑pose error histogram.
* **Depth:** median/scale‑align prediction to GT, then AbsRel + δ1.
* **Reconstruction:** align pred→GT (Umeyama + ICP), **crop to GT bounding region**, accuracy = pred→GT nearest‑neighbour distance, completeness = GT→pred, Chamfer = mean of both, NC = normal dot, F1@τ = harmonic mean of precision/recall at threshold τ.
* **Efficiency:** CUDA events after warm‑up; VRAM via `torch.cuda.max_memory_allocated()`.

### 3.5 Dataset glossary (what each benchmark *is*)
| Dataset | Domain | GT source | Why we use it |
|:--|:--|:--|:--|
| [7‑Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) | indoor Kinect | GT poses + depth | cross‑checks Solv3R's own pose numbers |
| [Cambridge Landmarks](https://www.google.com/search?q=Cambridge+Landmarks+dataset) | outdoor relocalization | GT poses | outdoor pose criterion |
| [Sintel](https://sintel.is.tue.mpg.de/) | synthetic | perfect poses/depth | clean pose/depth sanity |
| [TUM‑RGB‑D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) / [Bonn](https://www.google.com/search?q=Bonn+RGB-D+dynamic+dataset) | indoor + dynamic | depth + poses | ATE / depth |
| [ScanNet](http://www.scan-net.org/) / ScanNet++ | indoor | depth + mesh | ATE + Chamfer |
| [KITTI](http://www.cvlibs.net/datasets/kitti/) / [nuScenes](https://www.nuscenes.org/) | driving | **LiDAR** | "accuracy vs LiDAR" |
| [DTU](https://www.google.com/search?q=DTU+MVS+point+cloud+dataset+download) | lab objects | structured‑light mesh | **geometry accuracy (Chamfer mm / F1)** |
| [ETH3D](https://www.eth3d.net/) | indoor/outdoor | laser | geometry |
| [Tanks & Temples](https://www.tanksandtemples.org/) | **large outdoor** | **laser (≈LiDAR)** | **our drone‑scale proxy + "vs LiDAR"** |
| [NRGBD](https://www.google.com/search?q=NRGBD+benchmark) | surface recon | mesh | Chamfer + NC |

> **Pick 2–3 easy ones:** [DTU](https://www.google.com/search?q=DTU+MVS+point+cloud+dataset+download) (2–3 scans, tiny) + [Tanks & Temples](https://www.tanksandtemples.org/) Truck/Barn (laser GT = your LiDAR story, outdoor scale) + [7‑Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) chess/fire (direct zips, validates Solv3R). Plus **your own drone clip** for qualitative + held‑out texture PSNR (no GT needed). True aerial GT ([WHU‑MVS](https://www.google.com/search?q=WHU-MVS+aerial+dataset), [USEgeo](https://www.google.com/search?q=USEgeo+aerial+dataset)) = future work, too heavy now.

---

## 4. Model landscape by domain (the inventory, with links + VRAM + setup)

### 4.1 Route A — direct / optimization mesh (our baselines & the dream)
| Model | Year | Input → Output | Min VRAM | 1050Ti / T4 | Drone‑scale |
|:--|:--|:--|:--|:--|:--|
| [FIRE3D](https://xiahongchi.github.io/Fire3D/) | 2026 | posed RGB‑D/video → ≤12 textured instances | ~8 GB | ❌ / ✅ | ❌ indoor |
| [PixARMesh](https://www.researchgate.net/publication/401692135_PixARMesh_Autoregressive_Mesh-Native_Single-View_Scene_Reconstruction) | 2026 | single RGB → indoor scene mesh (AR) | ~12 GB | ❌ / ✅ | ❌ |
| [NeuralRecon](https://zju3dv.github.io/neuralrecon/) | 2021 | video + poses → TSDF → mesh | ~4 GB | ⚠️ / ✅ | ❌ indoor |
| [Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/) | 2023 | posed images → SDF → mesh | 24 GB+ | ❌ / ⚠️ slow | ✅ |
| [2DGS](https://surfsplatting.github.io/) / [GOF](https://ingra14m.github.io/gof/) / [PGSR](https://zju3dv.github.io/pgsr/) / [TriaGS](https://openaccess.thecvf.com/content/WACV2026/papers/Tran_TriaGS_Differentiable_Triangulation-Guided_Geometric_Consistency_for_3D_Gaussian_Splatting_WACV_2026_paper.pdf) | 2024–26 | posed images → GS → mesh | 8–12 GB | ❌ / ✅ | ✅ |
| [SuGaR](https://imagine.enpc.fr/~guedona/sugar/) / [GS2Mesh](https://gs2mesh.github.io/) / [AnyGS2Mesh](https://arxiv.org/abs/2609.03304) | 2024–26 | 3DGS → editable mesh | 8–12 GB | ❌ / ✅ | ✅ |

### 4.2 Route C — pc → learned mesh (our meta‑model candidates)
| Model | Year | Input → Output | Face budget | VRAM | Drone‑scale |
|:--|:--|:--|:--|:--|:--|
| **[NKSR](https://github.com/nv-tlabs/nksr)** | 2023 | dense pc → SDF → mesh | unlimited | **~4.4 GB** (ScanNet) | ✅ out‑of‑core, M pts in secs |
| **[NoKSR](https://github.com/theialab/noksr)** | 3DV'25 | pc → SDF (kernel‑free, serialization) | unlimited | lighter | ✅ faster large‑scale |
| **[VKSR](https://github.com/mweiherer/vksr)** | **ECCV'26** | pc → SDF (Vecchia approx) | unlimited | **0.76–0.95 GB** | ✅✅ 14M pts / 80 s |
| [Matérn kernels](https://mweiherer.github.io/vksr/) | ICLR'25 | pc → tunable‑smoothness SDF | unlimited | ~7 GB chunked | ✅ |
| [POCO](https://github.com/antonin-zhang/POCO) / [Points2Surf](https://github.com/Star-Clouds/Points2Surf) / [SAP](https://pengsida.net/) / [Neural‑Pull](https://github.com/mabaorui/NeuralPull) | 2020–22 | pc → implicit → mesh | chunked | 4–8 GB | ⚠️ chunked |
| [nPSR / PoissonNet](https://github.com/arsenal9971/nPSR) | 2023/25 | resolution‑agnostic neural Poisson | object | med | ⚠️ |
| [Symmetrized Poisson](https://www.cs.jhu.edu/~misha/MyPapers/SGP25.pdf) | SGP'25 | **unoriented + noisy**, linear time | med | CPU | ✅ CPU |
| [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2) | ICCV'25 | pc → **artist** mesh | **≤1600** | T4 | ❌ object |
| [Raw‑Obs Artist Mesh](https://arxiv.org/abs/2509.12501) | ICCVW'25 | **noisy/incomplete** pc → artist mesh | ≤1600 | T4 | ❌ object — *closest prior art to our idea* |
| [Meshtron](https://research.nvidia.com/labs/toronto-ai/meshtron/) / [EdgeRunner](https://github.com/NVIDIA/EdgeRunner) / [DeepMesh](https://arxiv.org/abs/2409.11584) | 2024–25 | pc → artist mesh | ≤64K | 24 GB+ | ❌ object |
| [FlashMesh](https://openaccess.thecvf.com/content/CVPR2026/papers/Shen_FlashMesh_Faster_and_Better_Autoregressive_Mesh_Synthesis_via_Structured_Speculation_CVPR_2026_paper.pdf) / [QuadGPT](https://proceedings.iclr.cc/paper_files/paper/2026/file/255a6f2248df64fbd37267cf93a25b7c-Paper-Conference.pdf) / [MeshFlow](https://dl.acm.org/doi/10.1145/3799902.3811154) / [MeshFIM](https://neurips.cc/Downloads/2026) | 2026 | faster / quad / edited low‑poly AR mesh | low‑poly | T4–24 GB | ❌ object — *retopo prior art* |
| [BuildAnyPoint](https://www.researchgate.net/publication/395542253_BuildAnyPoint_3D_Building_Structured_Abstraction_from_Diverse_Point_Clouds) | 2025 | pc → **building** structured abstraction | — | T4 | ⚠️ buildings |

### 4.3 Route B frontends (video → pc, all T4‑easy)
[Solv3R](https://www.google.com/search?q=Solv3R+feed-forward+3D+reconstruction+2026) *(local)* · [VGGT](https://vggt.github.io/) · [π³](https://pi3-reconstruction.github.io/) · [Depth‑Anything‑3](https://github.com/ByteDance-Seed/Depth-Anything-3) · [CUT3R](https://github.com/CUT3R/CUT3R) · [SLAM3R](https://github.com/pku-vcl-3dv/slam3r) (CVPR'25 Highlight, 20+ FPS, no poses needed) · [WINT3R](https://proceedings.iclr.cc/paper_files/paper/2026/file/617ae68c72b8bd8aeb4148eee81bc0c8-Paper-Conference.pdf) (ICLR'26, 17+ FPS streaming) · [TTT3R](https://arxiv.org/abs/2509.xxxxx) · [Spann3R](https://github.com/HengyiWang/spann3r) · [Point3R](https://github.com/VITA-Group/Point3R) · [MapAnything](https://github.com/sergeyzwj/map-anything).

### 4.4 Route D existing end‑to‑end (baselines)
| System | Approach | Output | Texture | Low‑poly | Drone | Link |
|:--|:--|:--|:--|:--|:--|:--|
| [ODM / WebODM](https://github.com/opendronemap/odm) | photogrammetry | high‑poly mesh | ✅ | ❌ | ✅✅ | [docs](https://docs.opendronemap.org/) |
| [COLMAP](https://colmap.github.io/)+[OpenMVS](https://www.openmvs.org/) | SfM+MVS | high‑poly mesh | ✅ | ❌ | ✅ | — |
| [Meshroom](https://alicevision.org/#meshroom) | SfM+MVS | mesh | ✅ | ❌ | ⚠️ | — |
| [2DGS](https://surfsplatting.github.io/)/[SuGaR](https://imagine.enpc.fr/~guedona/sugar/) | GS→mesh | mesh | ✅ bake | ❌ | ⚠️ needs poses | — |
| [AnyCity](https://arxiv.org/abs/2605.19949)/[AnySplat](https://city-super.github.io/anysplat/) | feed‑fwd aerial GS | **Gaussians, not mesh** | ❌ rendered | N/A | ✅ | [AnySplat code](https://github.com/InternRobotics/AnySplat) |
| **V3RSEMG (ours)** | stream FF + kernel | **low‑poly textured** | ✅ project | ✅ controlled | ✅ | — |

### 4.5 Drone video → 3D mapping, 2025–26 landscape
| Cluster | Models | Does | Drone‑fit | HW |
|:--|:--|:--|:--|:--|
| Feed‑fwd aerial GS | [AnyCity](https://arxiv.org/abs/2605.19949), [AnySplat](https://city-super.github.io/anysplat/), [InstantSplat](https://instantsplat.github.io/), [PF3plat](https://icml.cc/virtual/2025/poster/45052), [YoNoSplat](https://openreview.net/forum?id=ImRhA9xmay) | unposed/sparse aerial → 3DGS | ✅ | T4+ |
| UAV video pipelines | [UAV end‑to‑end](https://arxiv.org/html/2602.20342v1) (Feb'26), [SkyAnchor](https://bpb-us-w2.wpmucdn.com/u.osu.edu/dist/b/116756/files/2026/09/TC9_preprint.pdf), [Horizon‑GS](https://arxiv.org/abs/2412.01745), [aerial 9K GS](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.70265) | drone video/images → large 3D | ✅✅ | 8–24 GB |
| City‑scale GS | [CityGS‑X](https://lifuguan.github.io/CityGS-X/), [CityGaussian](https://github.com/Linketic/CityGaussian), [Momentum‑GS](https://www.google.com/search?q=Momentum-GS+momentum+gaussian+self-distillation), [Hierarchical‑3DGS](https://www.google.com/search?q=hierarchical+3d+gaussian+representation+very+large+datasets+Kerbl), [Hierarchical‑GS‑SLAM](https://dl.acm.org/doi/10.1145/3757377.3763932), [PanoramicSplat](https://www.nature.com/articles/s41598-026-81425-w) | partition/LOD city recon | ✅ | multi‑GPU/24 GB+ |
| Streaming feed‑fwd | [SLAM3R](https://arxiv.org/abs/2412.09401), [WINT3R](https://proceedings.iclr.cc/paper_files/paper/2026/file/617ae68c72b8bd8aeb4148eee81bc0c8-Paper-Conference.pdf), [on‑the‑fly unposed](https://www.researchgate.net/publication/394039775_On-the-fly_Reconstruction_for_Large-Scale_Novel_View_Synthesis_from_Unposed_Images), [multi‑cam rigs](https://www.alphaxiv.org/abs/2512.08498), Solv3R | video → poses+points online | ✅ | 4–16 GB |
| Edge / low‑VRAM | **[CLM](https://tarzanzhao.github.io/CLM-GS/)** (CPU‑offload, 6.1× on consumer GPU), **[OpenSplat](https://github.com/WebODM/OpenSplat)** (CPU/CUDA/Metal, *no GPU required*), [EAGLES](https://arxiv.org/abs/2312.04564), [Compact‑GS‑SLAM](https://www.researchgate.net/publication/404853475_Compact_3D_Gaussian_Splatting_For_Dense_Visual_SLAM), [SteepGS](https://ui.adsabs.harvard.edu/abs/arXiv:2505.05587), [Gauss‑What‑You‑Need](https://arxiv.org/html/2609.31248v1), [ElsaGS](https://arxiv.org/html/2611.22059), [Texture3dgs mobile](https://arxiv.org/html/2511.16298v1) | fit GS on small GPUs | ⚠️ | **4 GB / CPU** |
| Classical / industry | [ODM](https://github.com/opendronemap/odm) (docker, CPU), [COLMAP](https://colmap.github.io/)+[OpenMVS](https://www.openmvs.org/), [Meshroom](https://alicevision.org/#meshroom), [DJI Terra (≥4 GB VRAM)](https://evezone.evetech.co.za/build-lab/dji-terra-nvidia-graphics-card-3d-reconstruction), [ODM‑on‑Jetson‑Nano‑4GB](https://sol.sbc.org.br/index.php/erad-ne/article/download/43325/43091/), [out‑of‑core embedded texturing](https://www.sciencedirect.com/science/article/pii/S0167739X22000978) | drone → textured mesh, production | ✅✅ | CPU–4 GB |
| Surveys to cite | [3DGS Remote‑Sensing PRISMA 2026](https://www.mdpi.com/2072-4292/18/13/2224), [Urban‑GS eval](https://cris.fbk.eu/retrieve/25e2e247-59d5-4248-ba3a-b04359650678/isprs-archives-XLVIII-1-W6-2025-251-2025.pdf), [PC→Mesh guide Jan'26](https://arxiv.org/html/2412.10977v2), [FF‑3D survey](https://www.alphaxiv.org/abs/2507.14501), [Awesome‑FF‑3D](https://github.com/ziplab/Awesome-Feed-Forward-3D), [Awesome‑Efficient‑GS](https://github.com/CMLab-Korea/Awesome-Efficient-GS) | landscape | — | — |

> **Landscape takeaway:** feed‑forward *aerial* exists ([AnyCity](https://arxiv.org/abs/2605.19949)/[AnySplat](https://city-super.github.io/anysplat/)) but outputs **Gaussians, not low‑poly textured mesh**, and needs ≥8 GB. City‑scale needs multi‑GPU. The only 4–8 GB drone→textured‑mesh paths are classical ([ODM](https://github.com/opendronemap/odm)) or out‑of‑core tricks ([CLM](https://tarzanzhao.github.io/CLM-GS/), [OpenSplat](https://github.com/WebODM/OpenSplat)). **No one does streaming feed‑forward → neural‑kernel low‑poly textured mesh on a consumer card.** That's the hole we fill.

---

## 5. The NKSR → NoKSR → VKSR family (the mesher lineage we sit on)

```
Neural Splines (CVPR'21) ─┐
NKF: Neural Kernel Fields (CVPR'22, NVIDIA) ─► NKSR (CVPR'23 Highlight, NVIDIA)
                                                 │  low-rank/Nyström + sparse solver, out-of-core
                                                 ├─► NoKSR (3DV'25): kernel-FREE, pc serialization
                                                 └─► VKSR (ECCV'26 Spotlight): Vecchia approx  ◄── BACKBONE
Matérn kernels (ICLR'25, same authors) ─────────┘
Parallel learned line: SAP · nPSR/PoissonNet · Symmetrized Poisson (SGP'25, unoriented+noisy) ·
                       p-Poisson · POCO · Points2Surf · Neural-Pull · On-Surface Priors
GS-surfel line: 2DGS · GOF · PGSR · RaDe-GS · QGS · TriaGS · TopoSurfel
Feed-fwd GS→mesh: SuGaR · GS2Mesh · AnyGS2Mesh
```

| Method | Year | Core idea | Scale | Peak VRAM | Speed | Sparse/noisy perf | Pretrained | 8 GB fit |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| NKF | CVPR'22 | learnable kernels | object/room | high | slow | ✅ | ✅ | ❌ |
| **[NKSR](https://github.com/nv-tlabs/nksr)** | CVPR'23 | neural kernel + sparse solve, out‑of‑core | **large** | **~4.4 GB** | 3.6 s/scene | **best** (global smoothness) | ✅ | ✅ alone; +frontend ~6 GB |
| **[NoKSR](https://github.com/theialab/noksr)** | 3DV'25 | kernel‑free, serialization (FlatFormer‑style NN) | large | lighter | faster than NKSR | good | ✅ | ✅ |
| **[VKSR](https://github.com/mweiherer/vksr)** | **ECCV'26** | **Vecchia approx → local independent solves → fixed‑memory chunking, no quality loss** | **14M+ pts** | **0.76–0.95 GB** | **80 s / 14M pts** | **weak** (local approx fails on sparse) | ✅ | ✅✅ huge headroom |
| [Matérn](https://mweiherer.github.io/vksr/) | ICLR'25 | tunable kernel smoothness | large | ~7 GB chunked | min | very good | ✅ | ⚠️ |
| [nPSR](https://github.com/arsenal9971/nPSR) | 2023/25 | resolution‑agnostic neural Poisson | object | med | med | ✅ | ✅ | ⚠️ |
| [Symmetrized Poisson](https://www.cs.jhu.edu/~misha/MyPapers/SGP25.pdf) | SGP'25 | unoriented+noisy, linear time | med | CPU | fast | ✅ | ❌ | ✅ CPU |

**VKSR numbers that justify our design** (from the [ECCV'26 paper](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8315.pdf)):
* [ScanNet](http://www.scan-net.org/): CD 0.02 / HD 0.09, **26.7 s, 955 MB** — vs [NKSR](https://github.com/nv-tlabs/nksr) CD 0.01, 3.6 s, **4414 MB**. On a 4 GB card NKSR alone nearly eats the budget; with Solv3R loaded it OOMs → **that OOM is our Δ6 motivation**. On 8 GB both fit, so NKSR becomes a *quality* backend.
* [Stanford](https://graphics.stanford.edu/data/3Dscanrep/) Lucy **14M pts → ~80 s, ~760 MB**; best low‑rank kernel method >40 min, ~7 GB. Speedups 11–78×; approx‑NN adds ~9× with no quality loss.
* **Fixed‑memory chunking:** query‑chunk 1K–10K → ~100 MB for *any* k, quality unchanged (their Fig. 8). This *guarantees* our ceiling.
* **Stated weakness = sparse/noisy input:** low‑rank kernels ([NKSR](https://github.com/nv-tlabs/nksr)/[Matérn](https://mweiherer.github.io/vksr/)) beat it there via global smoothness; VKSR beats [Screened Poisson](https://hhoppe.com/poissonrecon.pdf) but loses to NKSR on sparse. **Solv3R drone points are exactly sparse+noisy → Δ1/Δ2 target this.**
* **Stated future work:** learned prior‑mean function, uncertainty, integration into learnable kernels. **← Δ2 is literally this, done on noisy streaming drone points under a VRAM budget.**

---

## 6. Literature anchor numbers (the real published bar — verify before citing)

So the team knows what "good" looks like and doesn't chase impossible targets. Protocols differ across papers; treat as orientation.

| Method | DTU Chamfer (mm) ↓ | T&T F1 ↑ | Runtime / scene | HW | Source |
|:--|:--|:--|:--|:--|:--|
| [Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/) | ~0.37 | ~0.50 | hours–days | A100 | [paper](https://arxiv.org/abs/2312.00853) |
| [2DGS](https://surfsplatting.github.io/) | 0.80 | ~0.32 | 15–30 min | 8 GB+ | [QGS cmp](https://arxiv.org/html/2411.16392v3) |
| [GOF](https://ingra14m.github.io/gof/) | 0.74 | — | ~20 min | 8 GB+ | [QGS cmp](https://arxiv.org/html/2411.16392v3) |
| [PGSR](https://zju3dv.github.io/pgsr/) | 0.50 | ~0.5 | ~15 min | 8 GB+ | [paper](https://arxiv.org/abs/2408.06032) |
| [QGS](https://arxiv.org/abs/2411.16392) | 0.54 | — | ~20 min | 8 GB+ | [paper](https://arxiv.org/html/2411.16392v3) |
| [TriaGS](https://openaccess.thecvf.com/content/WACV2026/papers/Tran_TriaGS_Differentiable_Triangulation-Guided_Geometric_Consistency_for_3D_Gaussian_Splatting_WACV_2026_paper.pdf) (WACV'26) | 0.50 | — | ~15 min | 8 GB+ | [paper](https://ieeexplore.ieee.org/iel8/11491838/11491925/11492553.pdf) |
| [TopoSurfel](https://www.emergentmind.com/papers/2608.20687) (2026) | 0.51 | 0.37 | ~15 min | 8 GB+ | [paper](https://www.emergentmind.com/papers/2608.20687) |
| [RaDe‑GS](https://arxiv.org/abs/2406.01467) | — | 0.37 (TSDF) | ~15 min | 8 GB+ | [paper](https://arxiv.org/abs/2406.01467) |
| [NKSR](https://github.com/nv-tlabs/nksr) | — | — | **secs–min** | T4 chunked | [NVIDIA](https://developer.nvidia.com/blog/recreate-high-fidelity-digital-twins-with-neural-kernel-surface-reconstruction/) |
| [VKSR](https://github.com/mweiherer/vksr) | — | — | **80 s / 14M pts** | **<1 GB** | [ECCV'26](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8315.pdf) |
| [SLAM3R](https://github.com/pku-vcl-3dv/slam3r) (pc only) | — | — | **20+ FPS** | ~4 GB | [CVPR'25](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_SLAM3R_Real-Time_Dense_Scene_Reconstruction_from_Monocular_RGB_Videos_CVPR_2025_paper.html) |

> **Read this correctly:** per‑scene GS/NeRF methods win *raw geometry* (0.3–0.8 mm on [DTU](https://www.google.com/search?q=DTU+MVS+point+cloud+dataset+download)) but cost 15 min–days + 8–24 GB + poses. Feed‑forward frontends give points in *milliseconds*; the mesher stage is where we add value cheaply. **We will not beat [PGSR](https://zju3dv.github.io/pgsr/)/[Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/) on dense‑scan Chamfer — and we won't claim to.** We win on streaming + VRAM + low‑poly + texture‑per‑MB + sparse/noisy robustness.

---

## 7. Memory budget (the table that *is* a result)

### 7.1 What fits at 8 GB (and 4 GB)
| Component | VRAM | 4 GB | 8 GB |
|:--|:--|:--|:--|
| [Solv3R](https://www.google.com/search?q=Solv3R+feed-forward+3D+reconstruction+2026) 117M fp16, K=16, ≤518px | ~1.0–1.5 GB | ✅ | ✅ |
| **[NKSR](https://github.com/nv-tlabs/nksr) full (ScanNet‑scale)** | **~4.4 GB** | ❌ OOM w/ frontend | ✅ **fits alongside frontend (~6 GB)** |
| [VKSR](https://github.com/mweiherer/vksr) chunked | 0.1–0.95 GB | ✅✅ | ✅✅ |
| [NoKSR](https://github.com/theialab/noksr) | lighter | ✅ | ✅ |
| Δ2 tiny prior MLP | <0.3 GB | ✅ | ✅ |
| Δ7 optional GS tile refine ([EAGLES](https://arxiv.org/abs/2312.04564)/[CLM](https://tarzanzhao.github.io/CLM-GS/)) | ~2–4 GB | ❌ | ⚠️ small tiles |
| TSDF/Poisson fallback / decimate / texture | **0 (CPU)** | ✅ | ✅ |
| 2DGS full / city‑scale ([CityGS‑X](https://lifuguan.github.io/CityGS-X/)) | 8–24 GB+ | ❌ | ❌ → T4 reference only |

### 7.2 The three runtime paths (Δ6 controller chooses)
| Path | Frontend | Mesher | Extra | Peak | Use when |
|:--|:--|:--|:--|:--|:--|
| **Quality** | 1.5 | [NKSR](https://github.com/nv-tlabs/nksr) 4.4 | 0.3 prior | **~6.2 GB ✅** | tile <50K pts & budget ≥6 GB |
| **Memory** | 1.5 | [VKSR](https://github.com/mweiherer/vksr) 0.95 | 0.3 | **~2.8 GB ✅ (→4 GB mode)** | big/dense tiles or 4 GB card |
| **+GS refine** | 1.5 | VKSR 0.95 | 2–4 | **~5–6.5 GB ✅** | high‑error tiles only (Δ7) |

---

## 8. Evaluation protocol — the apples‑to‑apples trick

Your output is a mesh, baselines' are points or gaussians. **Sample 200K points uniformly from *every* output mesh** and evaluate everything at point level vs GT — exactly what [Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/)/[2DGS](https://surfsplatting.github.io/) do to compare against MVS point clouds. Then run the **same mesher on every frontend** ([VGGT](https://vggt.github.io/)+ours, [π³](https://pi3-reconstruction.github.io/)+ours, [SLAM3R](https://github.com/pku-vcl-3dv/slam3r)+ours, Solv3R+ours) to isolate frontend quality, and compare **end‑to‑end** vs [2DGS](https://surfsplatting.github.io/)/[ODM](https://github.com/opendronemap/odm). Mesh‑only metrics (faces, MB, texture PSNR) are where we win.

```python
# drop-in eval (Open3D + scipy + torch). Run per method per scene.
import torch, time, numpy as np, open3d as o3d
from scipy.spatial import cKDTree

def bench(fn, *a, warm=3, **k):                      # timing + peak VRAM
    for _ in range(warm): fn(*a, **k)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); out = fn(*a, **k)
    torch.cuda.synchronize()
    return out, (time.perf_counter()-t)*1e3, torch.cuda.max_memory_allocated()/2**30

def sample(m, n=200_000):                             # mesh -> points (fair compare)
    return m.sample_points_uniformly(n) if isinstance(m, o3d.geometry.TriangleMesh) else m

def geom(pred, gt, tau=0.05, n=200_000):              # Chamfer / F1 / NC after align+crop
    P = sample(pred, n); p = np.asarray(P.points); g = np.asarray(gt.points)
    dpg, ipg = cKDTree(g).query(p); dgp, _ = cKDTree(p).query(g)
    pr, rc = (dpg < tau).mean(), (dgp < tau).mean()
    nc = (np.abs(np.einsum('ij,ij->i', np.asarray(P.normals),
            np.asarray(gt.normals)[ipg])).mean() if P.has_normals() else 0.0)
    return dict(cham=dpg.mean()+dgp.mean(), acc=dpg.mean(), comp=dgp.mean(),
                F1=2*pr*rc/max(pr+rc,1e-9), NC=nc, haus=dpg.max())
# Pose: evo_ape tum gt.txt pred.txt -va  (Sim3 / Umeyama).  Depth: scale-align -> AbsRel + delta1.
# Texture: hold out every 8th frame, render mesh from GT pose (pyrender/Blender headless) -> PSNR/SSIM/LPIPS.
# ALWAYS: Umeyama Sim3 align + ICP, crop to GT bbox, BEFORE computing distances. tau=1cm indoor / 5cm outdoor.
```

---

## 9. Results tables to FILL (the deliverable for the supervisor)

`–` = you run it; `†` = paper anchor to re‑verify on *your* Solv3R points. Four tables, split by data type as the supervisor wanted.

### 9.1 Efficiency / GPU (per ~100‑frame scene @480p, T4 or local 8 GB)
| Method | ms/frame ↓ | total s ↓ | peak VRAM GB ↓ | Params | out MB ↓ | faces |
|:--|:--|:--|:--|:--|:--|:--|
| [ODM](https://github.com/opendronemap/odm) (CPU baseline) | – | – | 0 | – | – | uncontrolled |
| [COLMAP](https://colmap.github.io/)+[OpenMVS](https://www.openmvs.org/) | – | – | – | – | – | high |
| [VGGT](https://vggt.github.io/) + our mesher | – | – | – | 1.26B | – | – |
| [π³](https://pi3-reconstruction.github.io/)/[DA3‑L](https://github.com/ByteDance-Seed/Depth-Anything-3) + our mesher | – | – | – | 959M/411M | – | – |
| [SLAM3R](https://github.com/pku-vcl-3dv/slam3r) + our mesher | – | – | – | – | – | – |
| [2DGS](https://surfsplatting.github.io/) (per‑scene ref) | – | – | – | – | – | – |
| [NKSR](https://github.com/nv-tlabs/nksr) (quality path) | – | – | ~4.4 † | – | – | – |
| [VKSR](https://github.com/mweiherer/vksr) (memory path) | – | – | ~0.95 † | – | – | – |
| **V3RSEMG (ours, Δ1–Δ6)** | **~51 †** | – | **<2.5 / <6.2** | 117M+head | – | **budgeted** |

### 9.2 Geometry (mesh‑sampled points vs GT) — *our win axis = sparse/noisy columns*
| Method | DTU Cham(cm)↓ / F1↑ | T&T Truck/Barn Cham(cm)↓ / F1@5cm↑ | 7‑Scenes Cham↓ / NC↑ | **Sparse (10% pts) Cham↓** | **Noisy (σ=2%) Cham↓** |
|:--|:--|:--|:--|:--|:--|
| [Screened Poisson](https://hhoppe.com/poissonrecon.pdf) | – | – | – | – | – |
| [VGGT](https://vggt.github.io/)+ours | – | – | – | – | – |
| [π³](https://pi3-reconstruction.github.io/)/[DA3](https://github.com/ByteDance-Seed/Depth-Anything-3)+ours | – | – | – | – | – |
| [SLAM3R](https://github.com/pku-vcl-3dv/slam3r)+ours | – | – | – | – | – |
| [NKSR](https://github.com/nv-tlabs/nksr) | – | – | – | – | – |
| [VKSR](https://github.com/mweiherer/vksr) vanilla | – | – | – | *(weak — target to beat)* | *(weak)* |
| [2DGS](https://surfsplatting.github.io/) (ref) | ~0.080 mm‑scale | ~0.32 F1 | – | – | – |
| **V3RSEMG (Δ1+Δ2)** | – | – | **.018/.591 †** (pt‑level) | **– (beat VKSR)** | **– (beat VKSR)** |

> The **last two columns are the whole point**: [VKSR](https://github.com/mweiherer/vksr)'s own paper concedes sparse/noisy degradation; Δ1 (confidence) + Δ2 (learned prior) are aimed squarely there. A noise/subsample sweep (σ = 0,1,2,5%; keep = 100/50/25/10%) producing a *curve where ours sits above vanilla VKSR* is the single most persuasive figure we can make in 48h.

### 9.3 Mesh & texture (our contribution — baselines have nothing here)
| Method | faces ↓ | file MB ↓ | watertight % | held‑out PSNR↑ / SSIM↑ / LPIPS↓ | decim. Hausdorff ↓ |
|:--|:--|:--|:--|:--|:--|
| [ODM](https://github.com/opendronemap/odm) | – | – | – | – | – |
| [2DGS](https://surfsplatting.github.io/)/[SuGaR](https://imagine.enpc.fr/~guedona/sugar/) | – | – | – | – | – |
| [NKSR](https://github.com/nv-tlabs/nksr) (no texture) | – | – | – | n/a | – |
| [VKSR](https://github.com/mweiherer/vksr) (no texture) | – | – | – | n/a | – |
| **Ours (full)** | – | – | – | – | – |
| Ours − decimation | – | – | – | – | – |
| Ours − texture | – | – | – | – | – |

### 9.4 Ablation (proves each Δ earns its place — supervisor loves this)
| Config | DTU Cham↓ | Sparse Cham↓ | peak VRAM | seam artifacts | 4 GB? |
|:--|:--|:--|:--|:--|:--|
| Base: Solv3R + vanilla [VKSR](https://github.com/mweiherer/vksr) | – | – | ~2.8 GB | visible | ✅ |
| +Δ1 confidence weights | – | –(imp) | ~2.8 GB | reduced | ✅ |
| +Δ2 learned prior MLP | – | –(imp) | ~2.9 GB | smoothed | ✅ |
| +Δ3 halo/seam blend | – | = | ~2.9 GB | **none** | ✅ |
| +Δ6 NKSR quality path | – | – | ~6.2 GB | none | ❌ (8 GB only) |
| **Full (Δ1–Δ6)** | **best** | **best** | **<3.5 / <6.2** | **clean** | **✅/✅** |

### 9.5 Pose / depth (optional — mirrors Solv3R's own tables so the supervisor recognises the format)
| Method | 7‑Scenes ATE↓ | Med cm/°↓ | %5cm/5°↑ | Bonn AbsRel↓ / δ1↑ |
|:--|:--|:--|:--|:--|
| **Ours (Solv3R frontend)** | – | 3.58/0.95 † | 72.8 † | .064/.956 † |

---

## 10. Colab / local runbook (easy setup per model, T4 16 GB or local 8 GB)

```bash
# core env
pip install open3d evo pycolmap lpips scikit-image pyrender

# frontends (HF ckpts auto-download)
git clone https://github.com/facebookresearch/vggt && pip install -e vggt      # VGGT
git clone https://github.com/yyfz/Pi3                                            # pi3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3                     # DA3 (lightest, 411M)
git clone https://github.com/CUT3R/CUT3R                                         # CUT3R (streaming)
git clone https://github.com/pku-vcl-3dv/slam3r                                  # SLAM3R (20+FPS)

# meshers (our backbone + quality path)
git clone https://github.com/mweiherer/vksr                                      # VKSR  <- primary
git clone https://github.com/nv-tlabs/nksr                                       # NKSR  <- quality path (8GB)
git clone https://github.com/theialab/noksr                                      # NoKSR <- alt

# per-scene GS baseline (Route A3)
git clone --recursive https://github.com/hbb1/2d-gaussian-splatting              # 2DGS (build submodules ~10min)
git clone https://github.com/Anttwo/SuGaR                                        # SuGaR

# texture (Route D comparator + our baker)
git clone https://github.com/nmoehrle/mvs-texturing && cd mvs-texturing && cmake . && make -j
# ODM drone baseline (CPU, docker)
docker pull opendronemap/odm                                                     # run on same frames
```
**T4/8 GB notes:** [VGGT](https://vggt.github.io/)/[π³](https://pi3-reconstruction.github.io/) fp16 chunk ≤32 frames @518px; [DA3‑L](https://github.com/ByteDance-Seed/Depth-Anything-3)/[SLAM3R](https://github.com/pku-vcl-3dv/slam3r) trivial; [2DGS](https://surfsplatting.github.io/) ~15–30 min/scene (feed Solv3R poses as COLMAP format to skip COLMAP); [NKSR](https://github.com/nv-tlabs/nksr) chunked on T4; [VKSR](https://github.com/mweiherer/vksr) fits with massive headroom; meshing/decimation/texture = CPU (Open3D + mvs‑texturing), minutes. [ODM](https://github.com/opendronemap/odm) = optional 6th row (CPU, slow) — 3 baselines + ours already satisfies "3/4 models".

---

## 11. The 48‑hour execution plan (final, 8 GB aware)

| Hours | Do | Output |
|:--|:--|:--|
| **0–3** | env + downloads ([DTU](https://www.google.com/search?q=DTU+MVS+point+cloud+dataset+download)×2, [T&T](https://www.tanksandtemples.org/)×1, [7‑Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)×2); Solv3R runs cached on all; clone [VKSR](https://github.com/mweiherer/vksr)+[NKSR](https://github.com/nv-tlabs/nksr) | cached points; **log NKSR+frontend VRAM (the OOM/fit number)** |
| **3–12** | mesher v1 (TSDF/Poisson→MC→QEM→[mvs‑texturing](https://github.com/nmoehrle/mvs-texturing)); run [VGGT](https://vggt.github.io/)/[DA3](https://github.com/ByteDance-Seed/Depth-Anything-3)/[SLAM3R](https://github.com/pku-vcl-3dv/slam3r)+[VKSR](https://github.com/mweiherer/vksr)+[NKSR](https://github.com/nv-tlabs/nksr) on identical frames; Δ3 halo/seam + Δ1 confidence; fill §9.1–9.2 | Tables A/B partial |
| **12–24** | [2DGS](https://surfsplatting.github.io/) ref; texture eval (§9.3); ablation grid (§9.4); **train Δ2 prior‑MLP on T4 (overnight)**; launch [NKSR](https://github.com/nv-tlabs/nksr) fine‑tune as bonus; **send supervisor skeleton @ H24 with partial numbers** | Tables C/D + trained head |
| **24–40** | noise/subsample sweep curve (the persuasive figure); [ODM](https://github.com/opendronemap/odm) drone baseline; held‑out texture PSNR; Δ6 controller test 4 GB vs 8 GB mode | full tables + Pareto plot |
| **40–48** | figures (VRAM‑budget bar, sparse‑CD curve, qualitative grid: ODM vs 2DGS vs ours), report, plugin demo capture | submission package |

---

## 12. Honest framing — what we claim and what we don't

* **Claim:** *the first streaming feed‑forward → low‑poly **textured** drone map on a consumer 4–8 GB GPU*, with a **budget‑adaptive** neural‑kernel mesher (Δ6) and **confidence/learned‑prior robustness on sparse/noisy points** (Δ1/Δ2) that beats vanilla [VKSR](https://github.com/mweiherer/vksr) exactly where its own paper admits weakness. Win axes: VRAM, ms/frame, **faces & MB per scene at equal accuracy**, held‑out texture PSNR, seam‑free tiling.
* **Don't claim:** SOTA dense‑scan geometry (we won't beat [PGSR](https://zju3dv.github.io/pgsr/)/[Neuralangelo](https://research.nvidia.com/labs/toronto-ai/neuralangelo/) on [DTU](https://www.google.com/search?q=DTU+MVS+point+cloud+dataset+download) Chamfer — parity is fine and defensible); don't compare object generators ([TRELLIS](https://microsoft.github.io/TRELLIS/)/[MeshAnything](https://buaacyw.github.io/mesh-anything/)) on scene data — reviewers will reject it; don't claim "we beat LiDAR" — we claim "accuracy *against* LiDAR‑grade GT ([T&T](https://www.tanksandtemples.org/)) at a fraction of the VRAM/time".
* **The trained‑model box** is ticked by Δ2 (and Δ1‑upgrade if it converges) — small, local‑GPU, honest.
* **Prior art to cite and differentiate from:** [Raw‑Obs Artist Mesh](https://arxiv.org/abs/2509.12501) (noisy pc→artist mesh, object‑scale = our idea at wrong scale), [BuildAnyPoint](https://www.researchgate.net/publication/395542253_BuildAnyPoint_3D_Building_Structured_Abstraction_from_Diverse_Point_Clouds) (building abstraction), [MeshAnything V2](https://github.com/buaacyw/MeshAnythingV2)/[QuadGPT](https://proceedings.iclr.cc/paper_files/paper/2026/file/255a6f2248df64fbd37267cf93a25b7c-Paper-Conference.pdf)/[MeshFIM](https://neurips.cc/Downloads/2026) (retopo/low‑poly priors), [VKSR](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8315.pdf) future‑work note (our Δ2).

---

### Pipeline schematic (paste into the report)
```
drone video ──[Solv3R stream, K=16, fp16]──► points + depth + cameras + confidence
                                                   │
                       ┌─────────────────────────┴──────────────────────────┐
                       │  Δ2 tiny learned prior / denoise  (trained, <0.3GB)│
                       └─────────────────────────┬──────────────────────────┘
                                                   ▼
                 Δ6 controller:  tile<50K & ≥6GB ? ──yes──► [NKSR] quality path
                                   │no                          │
                                   ▼                            │
                          [VKSR] chunked + Δ1 conf-weights + Δ3 halo/seam
                                   │                            │
                                   └──────────────┬─────────────┘
                                                  ▼
                                   marching cubes ► raw mesh
                                                  ▼
                          Δ5 QEM retopo to face budget ► Smart UV
                                                  ▼
                  Δ5 best-view texture via [mvs-texturing] using Solv3R cams
                                                  ▼
                          textured LOW-POLY GLB  ──► Blender plugin (UI + bg call)
        (Δ4 streaming tile scheduler + EXIF/GPS geo-tiling wraps the whole loop)
```

**Bottom line for the team:** spine = Route B (Solv3R → [VKSR](https://github.com/mweiherer/vksr) → retopo → texture); contribution = Δ1+Δ2 fixing [VKSR](https://github.com/mweiherer/vksr)'s admitted sparse/noisy gap with a *trained* head, Δ3+Δ4 making it stream at drone scale under a fixed memory budget, Δ5 giving the low‑poly textured output nobody else's feed‑forward pipeline gives, and Δ6 turning 8 GB into a quality switch ([NKSR](https://github.com/nv-tlabs/nksr)) with a 4 GB fallback. Baselines = [ODM](https://github.com/opendronemap/odm) (Route D) + [2DGS](https://surfsplatting.github.io/)/[SuGaR](https://imagine.enpc.fr/~guedona/sugar/) (Route A3) + vanilla [NKSR](https://github.com/nv-tlabs/nksr)/[VKSR](https://github.com/mweiherer/vksr) (Route C). The persuasive artefact is the **sparse/noisy Chamfer curve** and the **VRAM‑budget bar** — both producible in 48h. Start by caching Solv3R outputs and logging the [NKSR](https://github.com/nv-tlabs/nksr)‑on‑4GB‑OOM number tonight; that single figure is why the project exists.

# V3RSEMG — Immediate Action Plan: 4 Finalized Live Methodologies → Textured Mesh @ ≥1 fps / 4 GB

This is the *build-now* doc. Comparison against other models on DTU/T&T/7‑Scenes is **deferred** (your call, after we pick a method). Everything here runs on a **Colab/Kaggle T4 (16 GB)** for development, but each live method carries a **4 GB emulation harness** so the ≥1 fps / 4 GB claim is *measured*, not asserted. The single output we care about right now: **a textured low‑poly mesh + the Solv3R camera set, in the schema `github.com/mars3256/v3r` can load**, produced from a video *or* a live stream.

### Constraints, resolved honestly (read once)
- **4 GB vs T4:** T4 = dev + the *offline pretty* variants. The *live* path (M1/M3‑chunked/M4) is run on T4 **with a hard 4 GB cap** (`torch.cuda.set_per_process_memory_fraction(0.25)` for the torch side + block/atlas caps for the Open3D side) so the notebook *proves* the 1050 Ti/1650 config fits and times out ≥1 fps. The heavy variants (M2 Poisson, M1+`mvs-texturing` MRF, M3‑full) are labelled **offline/T4** and are *expected* to miss 1 fps — the ledger shows exactly by how much, which is itself the explainable result that kills them for the live demo.
- **1 fps arithmetic (the budget we must hit on 4 GB):** 1 fps = **1000 ms/frame**. Solv3R frontend ≈ **51–200 ms** (51 ms is the paper's better‑GPU number; a 1050 Ti at 480p fp16 K=16 realistically 100–200 ms). That leaves **~800–900 ms** for *mesh + texture per frame*. Full‑scene Poisson + global MRF texturing is **minutes**, so it cannot live in that budget → the live texture step **must** be an *incremental streaming best‑view buffer*, not offline `mvs-texturing`. This is the one non‑negotiable design fact; M1/M3/M4 obey it, M2 does not (and the notebook prints that).
- **No 3D ground truth needed for validation:** the explainable per‑step metric that needs *zero* dataset is **held‑out‑view photometric error** — hide every 8th frame, render our textured mesh from Solv3R's pose for that frame, compare to the real frame (PSNR/SSIM/LPIPS). Geometry health uses **self‑consistency** (mesh→image reprojection error + cross‑frame depth consistency). So the notebook is self‑contained on T4 with just 1–2 clips (your drone clip + optionally one public short sequence as a sanity check).
- **Your original instincts, mapped:** "voxelize + smooth in Blender" = **M4** (+ a Blender‑side smooth post‑hook); "pipe points to a pc→3d generator" = **M3** (VKSR) / **M2** (Poisson); "texture‑project each camera in Blender" = the **streaming best‑view buffer** (live) and/or `mvs-texturing` (offline pretty). Nothing is thrown away; each becomes a row in the decision table.

---

## 0. Shared harness (one frontend cache + one step‑ledger, used by all 4 methods)

Every method consumes the **same** Solv3R per‑frame bundle so the comparison is apples‑to‑apples, and every method writes the **same** probe set so the dashboard is uniform. Define these once at the top of the notebook.

```python
# ---- 0.1 the per-frame bundle Solv3R must emit (cache to disk once, reuse 4x) ----
# frame_id, color(H,W,3) uint8, depth(H,W) float32 metres, extrinsic(4,4) cam->world,
# intrinsics(K), per-point/per-pixel confidence c in [0,1]  (Solv3R depth-head conf or
# reprojection-inverse; if Solv3R gives no conf, derive c = 1/(1+reproj_err) — see P1).
BUNDLE = "cache/frames/{fid:05d}.npz"   # np.savez_compressed per frame

# ---- 0.2 the STEP LEDGER: identical probes for every method (this IS "explainable per step") ----
PROBES = ["P1_frontend","P2_mesh","P3_texture","P4_post","P5_system"]
def ledger(method, fid, **kw):          # called at the END of each stage, appends one row
    ROWS.append(dict(method=method, fid=fid, **kw))   # ROWS -> pandas DF -> dashboard cell

# what each probe MUST print/plot (the "what you see" + "how to read it" lives in each method table)
# P1: n_pts, mean_conf, frame_to_frame_pose_drift(cm,deg), depth_vs_reproj_err(px)
# P2: n_verts, dirty_blocks/tiles, solve_ms, watertight%, normal_angle_hist, mesh2img_reproj_px
# P3: texel_coverage%, n_views_used, mean_bestview_score, heldout_PSNR/SSIM/LPIPS, seam_grad
# P4: faces_before/after, decim_hausdorff, file_MB, texture_per_MB
# P5: peak_VRAM_GB, per_stage_ms{fe,mesh,tex,post}, achieved_fps, fps_at_4GB_emulated
```

The **4 GB emulation** wrapper (so T4 *tests* the 1050 Ti/1650 path, not just develops on it):

```python
import torch, os
def cap_4gb():                                   # torch-side hard cap on a 16GB T4
    torch.cuda.set_per_process_memory_fraction(0.25, device=0)   # 4/16
def o3d_block_budget(max_blocks, vox=0.05):      # Open3D-side cap (VoxelBlockGrid has no torch frac)
    # bytes/block ~= (8**3)*(4 float + 1 uint8 color + 1 uint8 weight) ~ 2.3KB; cap total < ~1.2GB
    return max_blocks
def budget_ok(torch_peak_bytes, o3d_blocks, atlas_bytes, cap=4*2**30):
    tot = torch_peak_bytes + o3d_blocks*2300 + atlas_bytes
    assert tot < cap, f"OVER 4GB: {tot/2**30:.2f}"   # this assert firing = a RESULT, not a bug
```

Run each live method **twice** in the notebook: once uncapped on T4 (gets the pretty numbers / fast fps) and once through `cap_4gb()+small config` (gets the *shippable* 4 GB / 1 fps number). Both rows go in the ledger → the dashboard shows the gap. That gap *is* the explainable evidence for "does it survive on a 1050 Ti."

---

## M1 — Streaming TSDF + Incremental Best‑View Texture  *(the 1 fps hero; live)*

**Idea:** never re‑mesh the whole scene. Per frame, push Solv3R's color+depth+pose into a CUDA `VoxelBlockGrid` TSDF, run marching‑cubes **only on dirty blocks**, then update a per‑texel *running best‑view* buffer from the new camera. Texture is the streaming analogue of `mvs-texturing`'s best‑view term **minus** the global graph‑cut (the graph‑cut is what makes offline texturing minutes‑long; dropping it is what buys 1 fps — and the seam‑grad probe P3 shows the cost).

| Step | Operation (real API) | What you SEE (print/plot) | How to read it |
|:--|:--|:--|:--|
| **Pre** | load bundle; conf‑threshold points (`c>τ_c`); build `o3d.t.geometry.Image` for color+depth | P1: n_pts, mean_conf, pose_drift, depth_vs_reproj | if depth_vs_reproj > 2 px the frontend is lying → mesh will be noisy; raise τ_c or shrink K |
| **Mesh** | `VoxelBlockGrid(...).update(vol, color, depth, extrinsic)` then `vol.extract_triangle_mesh()` on dirty blocks only | P2: dirty_blocks, solve_ms, n_verts, watertight% | solve_ms must be < ~300 ms on 4 GB; if it climbs, the knob is `voxel_size`↑ / `max_blocks`↓ |
| **Texture (live MV proj)** | rasterize new visible faces → sample image at projected UV; score = `cos(incedence)·conf·(1/dist)·depth_consist`; write color where score > stored | P3: texel_coverage%, n_views, mean_score, **heldout PSNR/SSIM/LPIPS**, seam_grad | heldout PSNR = the *real* quality number (no GT needed); seam_grad high ⇒ streaming (no MRF) seams visible ⇒ ship offline MRF for the final map |
| **Post** | one‑shot QEM decimate to face budget at scene‑end / tile‑close (`o3d.geometry.TriangleMesh.simplify_quadric_decimation`) | P4: faces before/after, decim_hausdorff, file_MB | decim_hausdorff < 1–2 cm at drone scale = invisible loss; else raise budget |
| **System** | time each stage; run via `cap_4gb()` | P5: peak_VRAM, per_stage_ms, fps, **fps@4GB** | **≥1 fps@4GB AND peak<4GB ⇒ M1 is shippable live.** If fps@4GB<1, the only levers are voxel_size↑, atlas_res↓, K↓ |

**Pick M1 when** you need the live stream / plugin hot‑reload and can tolerate slightly softer seams (fix seams offline later). **Budget line (4 GB):** frontend 150 + TSDF‑update 80 + MC‑dirty 120 + texel‑update 150 + (decim amortised) ≈ **500 ms → ~2 fps**, headroom to 1 fps even on a slow 1050 Ti. ✅

---

## M2 — Confidence‑Weighted Screened Poisson on the K=16 Window  *(offline quality reference; NOT live)*

**Idea:** your "pipe to a pc→3d model" instinct done classically. Collect the sliding K=16 window of points, weight normals by confidence (local PCA on conf‑weighted covariance = the Δ1 hook), run **screened Poisson** for a watertight surface, then `mvs-texturing`'s **full MRF** for clean seams. This is the *pretty* result; it will **miss 1 fps** and the ledger proves it — that's the point of including it (it's the quality ceiling M1 trades against).

| Step | Operation | What you SEE | How to read it |
|:--|:--|:--|:--|
| **Pre** | window points; conf‑weighted normal est (kNN‑PCA, weight = c) | P1 + normal_angle_hist | bimodal normals = conf weighting failed → drop Δ1 here |
| **Mesh** | `o3d.geometry.create_from_point_cloud_poisson(pc, depth=D)` (screened by bounds) | P2: solve_ms, watertight%, n_verts | solve_ms will be **seconds–minutes** ⇒ P5 fps@4GB ≪ 1 ⇒ **label OFFLINE**, do not ship live |
| **Texture** | `mvs-texturing` (graph‑cut best‑view + seam leveling) using Solv3R cams | P3: heldout PSNR (should be **highest** of all methods), seam_grad≈0 | if M2's heldout PSNR ≫ M1's, the MRF seams are worth the offline cost for the *final* map |
| **Post** | QEM to budget | P4 | same as M1 |
| **System** | uncapped T4 only | P5: fps (expect <0.1) | **result:** M2 = quality reference, not a live candidate |

**Pick M2 when** you want the *submission‑grade* textured map and can run it overnight on T4/Kaggle. **Never** the 1 fps demo. Its ledger row is the yardstick that makes M1/M3/M4's quality loss *quantified* (explainable).

---

## M3 — Neural‑Kernel Mesher (VKSR chunked) + Streaming Texture  *(live, the "we trained a model" route)*

**Idea:** replace Poisson/TSDF with the **learned/kernel** mesher so you can claim a trained component. Backbone = [VKSR](https://github.com/mweiherer/vksr) in **fixed‑memory query‑chunk** mode (≈0.95 GB peak per its [ECCV'26 paper](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/8315.pdf)) → fits 4 GB *with* Solv3R loaded. Optional Δ2 = your tiny prior‑mean MLP denoises/offsets points before the solve (VKSR's own stated future work). Texture = same streaming best‑view buffer as M1. (Swap in [NKSR](https://github.com/nv-tlabs/nksr) ~4.4 GB only as the 8 GB *quality* variant — on 4 GB it OOMs with the frontend, and that OOM row is a result.)

| Step | Operation | What you SEE | How to read it |
|:--|:--|:--|:--|
| **Pre** | bundle → (Δ2 MLP offset, optional) → conf‑filter | P1 + ‖Δ2 offset‖ histogram | if Δ2 offsets are large & structured, the prior is doing real denoising (the trained‑model evidence) |
| **Mesh** | `vksr_reconstruct(pts, conf, chunk_size=…)` → SDF → MC  *(bind to repo entrypoint; read its README for arg names — do not guess signatures)* | P2: chunk_size vs VRAM vs solve_ms curve, **seam_CD at chunk borders** | the chunk↔VRAM curve *is* the 4 GB proof; seam_CD spikes ⇒ Δ3 halo blend needed |
| **Texture** | streaming best‑view buffer (identical to M1) | P3: heldout PSNR/SSIM/LPIPS, seam_grad | compare M3 vs M1 heldout PSNR at equal fps → does the kernel mesh texture *better* than TSDF? |
| **Post** | QEM | P4 | same |
| **System** | `cap_4gb()` + chunk loop | P5: peak_VRAM (expect <2.5 GB w/ frontend), fps@4GB | **≥1 fps@4GB ⇒ M3 shippable live AND it's the trained‑model story** |

**Pick M3 when** you want the trained component *and* live performance. It's strictly the best narrative (Δ1+Δ2+Δ3 on top of a 2026 SOTA mesher) at the cost of wiring VKSR's API. **Budget line (4 GB):** frontend 150 + Δ2 30 + VKSR‑chunk 200 + MC 100 + texel 150 ≈ **630 ms → ~1.5 fps**, peak ~2.3 GB. ✅ (NKSR variant = 8 GB offline quality, same OOM‑on‑4GB caveat as M2.)

---

## M4 — Coarse Voxel Occupancy + Surface‑Nets/MC + Direct UV‑bake  *(the fast floor; live, lowest quality)*

**Idea:** your literal "voxelize the points" plan, made honest as the **lower bound**. Voxelize conf‑weighted points into a coarse occupancy grid, `skimage.measure.marching_cubes` the surface, bake each voxel's best‑view colour straight into a UV atlas (no seam optimisation at all). Already low‑poly by construction (voxel res = face budget). This row exists so the team *sees* what they give up by not using M1/M3 — and it's the only method that's trivially 4 GB / >1 fps, so it's the safety net if VKSR wiring slips.

| Step | Operation | What you SEE | How to read it |
|:--|:--|:--|:--|
| **Pre** | conf‑weighted vote into `o3d.geometry.VoxelGrid` / dense occ volume | P1 + occupancy fill% | sparse fill = holes; this is the *visible* weakness |
| **Mesh** | `skimage.measure.marching_cubes(occ, level=0.5)` (or dual‑contouring) | P2: n_verts (=voxel res), solve_ms (tiny) | solve_ms ~tens of ms ⇒ **fastest live path**, but blocky |
| **Texture** | per‑voxel/face direct best‑view colour → UV atlas (single pass, no MRF, no running buffer even) | P3: heldout PSNR (**lowest**), texture aliasing plot | the aliasing/PSNR gap vs M1 = the *price* of voxeling; explainable in one figure |
| **Post** | optional Blender‑side smooth (your original idea) as a *separate* probe | P4 + smooth‑vs‑raw heldout ΔPSNR | if smoothing recovers >1 dB PSNR cheaply, it's a real post‑step worth keeping |
| **System** | `cap_4gb()` | P5: peak (tiny), fps (high) | **floor result:** M4 always hits 1 fps/4 GB; the question is only whether its texture is acceptable |

**Pick M4 when** you need a guaranteed‑shipping live demo with near‑zero integration risk, or as the ablation "minus‑everything" baseline. **Never** the final map quality.

---

## Notebook scaffold (paste‑ready cell order; the hard bits are real API)

```python
# CELL 1  env + imports
# !pip install open3d scikit-image lpips pyrender  ;  # clone vksr/nksr/mvs-texturing per README
import torch, numpy as np, open3d as o3d, skimage.measure as skm, lpips, json, time
from pathlib import Path
ROWS=[]; torch.cuda.set_device(0)

# CELL 2  frontend cache (run Solv3R ONCE over the clip -> BUNDLE npz).  # = your existing repo call
# for fid in frames: save {color,depth,extrinsic,K,conf}  -> P1 probe

# CELL 3  the streaming best-view texture buffer (shared by M1/M3/M4)  <-- the 1-fps texture engine
class StreamTex:
    def __init__(s, n_faces, atlas_hw):                 # atlas = packed UV texel buffer
        s.col=np.zeros((*atlas_hw,3),np.uint8); s.score=np.zeros(atlas_hw,np.float32)
        s.uv=s._pack_uv(n_faces)                        # Smart-UV / xatlas once at mesh build
    def update(s, mesh, cam_img, K, ext, conf_map):     # per frame, O(visible faces)
        vis = s._visible_faces(mesh, ext)               # backface + frustum cull
        uvs = s.uv[vis]; pts = mesh.vertices[vis]@ext[:3,:3].T+ext[:3,3]
        px = (K@pts.T).T; px/=px[:,2:3]                 # project to image
        inc = np.abs(np.einsum('ij,ij->i', mesh.triangle_normals[vis], -(pts/np.linalg.norm(pts,axis=1,keepdims=True))))
        dist= np.linalg.norm(pts,axis=1); c = conf_map[px[:,1].astype(int),px[:,0].astype(int)]
        sc = inc*c/(dist+1e-3)                           # the best-view heuristic (no graph-cut)
        for f,uv,s_ in zip(vis,uvs,sc):                 # write where better (vectorise w/ scatter)
            np.maximum.at(s.score,uv,s_); m=s.score[uv]>=s_; s.col[uv][m]=cam_img[px[f,1],px[f,0]][m]
    def heldout_psnr(s, mesh, tex, cam_gt, img_gt):     # render textured mesh from held-out cam -> PSNR/SSIM/LPIPS
        rend = s._render_o3d_or_pyrender(mesh,tex,cam_gt)   # o3d.t.visualization / pyrender
        return psnr(rend,img_gt), ssim(rend,img_gt), lpips(rend,img_gt)

# CELL 4  M1 live loop  (TSDF + StreamTex)  -> ledger P1..P5, twice (uncapped + cap_4gb)
def M1(frames, vox=0.05, maxb=2000, cap=False):
    if cap: cap_4gb()
    vol=o3d.t.pipelines.integration.VoxelBlockGrid(img_size=(480,640),voxel_size=vox,
        trunc_voxel_multiplier=4.0,block_count=maxb,block_resolution=8,default_weight=0.0,
        max_weight=5.0,depth_cutoff=4.0)                # maxb = the 4GB o3d knob
    tex=None
    for fr in frames:
        t0=time.perf_counter()
        vol.update(o3d.t.geometry.Image(fr.color),o3d.t.geometry.Image(fr.depth),fr.extrinsic)  # mesh stage
        mesh=vol.extract_triangle_mesh(); mesh.compute_triangle_normals()
        if tex is None: tex=StreamTex(len(mesh.triangles),(2048,2048))
        tex.update(mesh,fr.color,fr.K,fr.extrinsic,fr.conf)                                     # texture stage
        ledger("M1",fr.id, solve_ms=..., tex_ms=..., ...)   # fill probes; P5 fps = 1/(time.perf_counter()-t0)
    return tex.col, mesh        # -> write v3r contract (CELL 7)

# CELL 5  M3 live loop = M1 but mesh stage swapped for vksr_reconstruct(chunk) (+ optional d2_mlp)
# CELL 6  M2 offline (poisson+mvs-texturing, uncapped T4) & M4 offline/quick (skimage MC + direct bake)
#         -> same ledger calls; M2's P5 fps row will be <0.1 (the explainable "why not live")

# CELL 7  WRITE THE v3r INTERCHANGE (see contract below) every K frames / on tile-settle (hot-reload)
# CELL 8  DASHBOARD: pandas(ROWS) -> side-by-side plots:
#         (a) fps@4GB vs heldout-PSNR scatter  (b) peak-VRAM bar  (c) per-stage ms stack  (d) seam_grad bar
#         -> the rubric in the next section reads off THIS cell.
```

The two genuinely tricky APIs are pinned real: `VoxelBlockGrid.update/extract_triangle_mesh` (Open3D CUDA TSDF, the 1 fps mesh engine) and `skimage.measure.marching_cubes` (M4). VKSR/NKSR/`mvs-texturing`/Δ2‑MLP are **wrappers you bind to each repo's actual entrypoint** — I deliberately did not fake their signatures; open the README, map the args, and the ledger probes wrap them unchanged.

---

## The `v3r` interchange contract (so the plugin can display it) — `github.com/mars3256/v3r`

The plugin "calls Solv3R in bg, gets the ply, …" per your description, so it already has a loader. **Do not make `v3r` change — conform our writer to whatever `v3r`'s importer reads.** Open its loader, read the expected keys, and emit exactly those. Default schema if `v3r` is flexible (rename fields to match its loader):

```
out/
  manifest.json      { scene_id, frame_range, emitter:"v3rsemg", method:"M1|M3|M4",
                       face_budget, voxel_size, generated_at, live:true }
  mesh.glb           # textured low-poly mesh (GLB embeds the atlas -> single-file hot-reload)
  texture.png        # the UV atlas from StreamTex.col  (also embedded in .glb; kept separate for v3r's sampler)
  cameras.json       # [{fid, extrinsic(4,4 cam->world), K(3x3), width,height}]  = Solv3R poses, for v3r replay/projection
  confidence.json    # [{fid, per_vertex_conf[]}]  # so v3r can shade low-conf regions (Δ1 visual)
  ledger.csv         # the P1..P5 rows  # v3r can show a per-frame quality/latency HUD
```
Emit cadence for the **live** path: rewrite `mesh.glb`+`cameras.json` every **K frames or on dirty‑tile settle** (not every frame — disk churn kills 1 fps); `v3r` hot‑reloads the GLB. For the **offline** path (M2 / M1+MRF) emit once at scene end with the high‑quality atlas. The `heldout_psnr` from P3 is the number `v3r`'s HUD should show as "texture fidelity," and `fps@4GB` from P5 as "live rate" — so the plugin itself displays the explainable result.

---

## Decision rubric — read off the CELL‑8 dashboard, pick the final method

| If the dashboard shows… | Final pick | Why (the explainable evidence) |
|:--|:--|:--|
| M1 `fps@4GB ≥ 1`, peak < 4 GB, heldout PSNR within ~1 dB of M2 | **M1** | live‑capable *and* near‑offline quality; seams fixable offline with MRF |
| M3 `fps@4GB ≥ 1`, peak < 2.5 GB, heldout PSNR ≥ M1, Δ2 offsets structured | **M3** | same live budget **plus** the trained‑model story (Δ1+Δ2+Δ3 on a 2026 mesher) — best narrative at equal fps |
| M1 & M3 both < 1 fps@4GB but M4 ≥ 1 fps | **M4** as live floor + **M2/M3** offline for the map | the ledger *proves* the kernel/TSDF texture can't stream on a 1050 Ti at your voxel res → drop res or accept M4 live |
| M2 heldout PSNR ≫ all, but fps ≪ 1 | keep **M2 offline** as the *submission* texture; ship M1/M3 live | the fps row is the honest "M2 is not a live candidate" result |
| seam_grad(M1) high but heldout PSNR fine | **M1 live + offline MRF pass** for final | streaming seams are cosmetic; the PSNR says geometry+colour are right |

**Default recommendation to start:** build **M1** tonight (lowest integration risk, real Open3D APIs only), get one textured GLB + `cameras.json` + a heldout‑PSNR print + the 4 GB‑emulated fps row. That single artifact *is* the "textured 3D @ ≥1 fps on 4 GB, viewable in `v3r`" proof. Then add **M3** as the trained‑model upgrade (same texture engine, swap the mesh stage) and **M4** as the floor. **M2** last, offline, as the quality yardstick. The comparison‑against‑other‑models phase then reuses this exact ledger harness on DTU/T&T/7‑Scenes — you already have the probes; you only add GT alignment.

---

## Tonight (0–2 h) — get M1 producing a textured mesh in the notebook

1. **Cell 2:** run your existing Solv3R over **one** 60–100‑frame drone clip at 480p fp16 K=16; save the BUNDLE npz (color, depth, extrinsic, K, conf). Print P1 — if `depth_vs_reproj` > 2 px, fix the frontend *before* meshing (explainable gate).
2. **Cell 3:** implement `StreamTex` (the code above is the whole engine; vectorise the per‑face scatter with `np.maximum.at` / a torch `scatter_reduce` for speed).
3. **Cell 4:** run M1 **uncapped on T4** → should be many fps; write `mesh.glb`+`cameras.json`; render held‑out frames → print P3 PSNR/SSIM/LPIPS. *You now have a textured 3D model from video.*
4. **Cell 4 again with `cap_4gb()` + `maxb` tuned down** until `budget_ok` passes at 4 GB → print `fps@4GB`. If ≥1, **M1 is validated for the 1050 Ti/1650** and the `v3r` plugin can hot‑reload the GLB. If <1, the only knobs are `voxel_size`↑ / `maxb`↓ / atlas 1024² — tune and re‑print (that tuning curve is itself a ledger result).
5. **Cell 8:** plot the M1 row. Decide: ship M1 live, or spend tomorrow wiring M3 (VKSR chunk + Δ2) for the trained‑model upgrade at the same live budget.

That sequence turns "we have Solv3R points" into "we have a textured low‑poly mesh streaming at ≥1 fps on 4 GB, displayed in `v3r`, with a per‑step explainable ledger" — and the ledger is exactly what lets you *then* pick the final method and *later* drop the same probes onto the benchmark comparison. Start at step 1; the GLB from step 3 is your proof‑of‑life for the supervisor.
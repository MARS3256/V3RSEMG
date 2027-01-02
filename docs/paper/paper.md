# V3R-Rescue-Mapper: Streaming Drone Video to 3D Reconstruction, People Localization, and Height-Aware Rescue Routing

*Single-column IEEE conference paper draft. Modular LaTeX source lives in `docs/paper/latex/` (`main.tex`, `ieeev3r.sty`, `references.bib`, `Chapters/`, `Figures/`, `Images/`). All equations use standard Markdown LaTeX (`$...$` and `$$...$$`). All published numbers were verified directly from the primary arXiv papers (2 Jan 2027); unmeasured/unreported cells are marked `n/r` or `n/m`.*

---

## Abstract

Disaster response teams need to know where people are located and how to reach them safely. A drone can survey an affected area rapidly, and modern feed-forward reconstruction models can turn monocular video into a 3D scene, yet most published systems stop at a single stage. This paper presents **V3R-Rescue-Mapper**, an open-source, end-to-end pipeline that selects sharp, informative keyframes from drone video or live streams; detects people, animals, vehicles, and boats with an open-vocabulary detector (YOLO-World via ONNX Runtime); reconstructs a 3D map using a swappable looped transformer (**Solv3R** by default, with **Déjà View**, **Memor**, and **Delta3R** selectable through a common output contract); lifts detections into 3D and fuses repeated multi-view sightings into stable targets; and plans a route to a chosen target over a *height-aware surface* constructed directly from per-cell map heights. Because connectivity requires adjacent cell heights to lie within a step threshold ($|h_a - h_b| \le s_{\max}$), walls and cliffs act as hard barriers while ramps remain passable. Critically, a metric-scale gate refuses to emit a route in metres unless a metric frame or trusted scale reference is supplied. The pipeline runs offline on a consumer laptop with an AMD GPU (DirectML) or CPU. Our primary contribution is end-to-end integration plus height-aware routing and honest scale gating rather than a new neural backbone. Alongside the architecture and mathematical formulation, we present protocol-consistent comparative benchmarks compiled directly from primary papers, our own measurements on a video-only sample without ground truth, and a late-2026 workflow cost analysis in USD and BDT.

**Index Terms:** drone, streaming 3D reconstruction, looped transformer, 3D target localization, height-aware path planning, rescue routing, open source.

---

## 1. Introduction

Earthquakes, floods, and slope failures reshape terrain faster than static maps can follow. Ground teams face unstable surfaces, blocked routes, and victims that are hard to see. A drone captures rich geometric and semantic evidence in a single flight, requiring three tightly coupled capabilities: reconstructing a 3D map of what was seen, recognizing and localizing people and objects in that map, and computing a route a responder can trust.

Each piece has advanced in isolation. Feed-forward and streaming reconstruction predict geometry from images without per-scene optimization [15]–[23]. Open-vocabulary detectors find named objects at run time [12], while domain-tuned aerial detectors improve small-person recall [13], [14]. Planning research computes paths over Gaussian splats, occupancy grids, multi-level clouds, and scene graphs [36]–[44]. Yet a recent flood SAR pipeline [13] explicitly notes that its coordinates are pseudo-metric and that detailed path planning would require mesh post-processing—echoing our earlier capstone review observation that UAV navigation work often assumes the drone already knows its position [1].

The contributions of this paper are:

1. An end-to-end seven-stage specification from drone video or live stream to 3D map, rescue targets, and route with typed output contracts and run logging.
2. A height-aware route surface built from per-cell map heights with step rule $|h_a - h_b| \le s_{\max}$, turning walls into barriers and keeping ramps passable [38], [39].
3. A metric-scale safety gate that refuses to emit a metric route unless a metric frame or trusted scale reference exists [20], [25], [26].
4. Protocol-consistent comparative benchmark tables compiled directly from the primary papers (leaving untested cells explicitly blank), our own laptop measurements, and a late-2026 cost comparison in USD and BDT.
5. A categorized glossary and verified reference list free of duplicates or author mismatches.

---

## 2. Related Work and Research Gap

### 2.1 Streaming Video to 3D Reconstruction

Classical structure-from-motion (SfM) such as COLMAP optimizes per scene, yielding high accuracy at high latency. DROID-SLAM [2] iterates dense flow and bundle adjustment jointly at up to 24 GB GPU memory. Multi-paradigm evaluation under fog, dust, and blur shows older sparse SLAM degrades severely while heavy feed-forward models strain embedded boards such as Jetson Nano/Orin [4]. Hybrid methods (SCARF-SLAM [3], MASt3R-Fusion [5], MapAnything [7]) fuse feed-forward geometry with classical tracking or auxiliary sensors (IMU/GNSS/optional pose or depth).

Looped transformers apply a single weight-tied block repeatedly, trading test-time compute for geometric refinement without expanding parameters. Déjà View [16] exposes iteration count $K$ as a compute knob and matches/exceeds billion-parameter models at 117 M parameters. Solv3R [15] introduces an iteration-independent stationary update operator enabling compact KV-cache reuse (2.86 MB/view) and selective joint refinement. Memor [17] scales a 6 B-parameter shared scene memory queried by task-specific decoders offline or online. Delta3R [18] introduces Frame-wise Delta Attention (FDA) maintaining a bounded **11.91 GiB** peak GPU memory from 100 to 10,000 frames. Streaming Gaussian frameworks couple geometry and appearance: PLANING [19] (triangles + Gaussians), MIRAGE [20] (LiDAR–IMU metric anchoring), M3 [21] (dense matching head for GS-SLAM), AquaFlow [22] (underwater adaptation), and GeoVerse [23] (world-consistent novel views). For UAVs, On-the-Fly3R [9] handles up to 5,871 weakly ordered images, while Maikos et al. [11] stream live RTMP drone video into 3DGS [24] within 4–7% of offline quality. High-speed LiDAR flight [8] bounds what camera-only navigation can achieve.

### 2.2 Detection of People and Rescue Objects

YOLO-World [12] enables real-time open-vocabulary detection via RepVL-PAN and region-text contrastive loss (26.2–35.4 AP on LVIS minival at 52.0–74.1 FPS on V100) with clean ONNX export. Closed-vocabulary aerial detectors achieve stronger accuracy on fixed classes: SAFE-Net [14] yields +10.9% mAP@0.5:0.95 over YOLOv8n with 33.8% fewer parameters on 6,122 UAV-SURV flood images; Madhiha et al. [13] fine-tune RF-DETR-Seg-Medium (67.2 mAP@50–95, 51.3 human, 121.4 ms) and YOLO11l-seg (52.1, 21.1 human, 6.4 ms / 156 FPS) on 5,021 merged flood images.

### 2.3 3D Targets, People Reconstruction, and Tracking

Madhiha et al. [13] back-project masks through Depth Anything 3 relative depth to obtain centroids, extents, and distances. Human-centric 3DGS pipelines—ODHSR [27], Human3R [28], TagSplat [29], ShapeGaussian [30], HumanSplatHMR [31], EasyRet3D [32], surveys [33], [34], and CoGS [35]—recover articulated human meshes/scenes but target offline or high-VRAM hardware rather than laptop rescue routing.

### 2.4 Route Planning and Research Gap

Recent planners use safe polytope corridors and Bézier smoothing on 3DGS (Splat-Nav [36]), occupancy + TUDF with 3D A* [37], weighted traversability graphs [38], Z-connected successors [39], hierarchical class-ordered semantic A* (HCOA* [40]), SE(2) navigation meshes [41], RRT [42], risk-averse AVAR next-best-view [43], and DEM slope A* [44]. Four gaps motivate V3R-Rescue-Mapper: (1) scale ambiguity and drift [20], [25], [26]; (2) flat-plane assumptions [38], [39]; (3) fragmented end-to-end SAR workflows [13], [45]–[47]; and (4) incomparable benchmark reporting.

---

## 3. Methodology

### 3.1 Seven-Stage Overview

The pipeline executes seven sequential stages sharing a single leveled map from Stage 5: (1) acquire video/live stream; (2) select sharp, novel keyframes; (3) detect rescue classes (open-vocabulary YOLO-World ONNX); (4) reconstruct 3D geometry via a swappable looped transformer; (5) chain overlapping windows via $\mathrm{Sim}(3)$, level to Z-up, and enforce the metric-scale gate; (6) lift 2D boxes to 3D and fuse multi-view tracks; and (7) construct a height-aware grid and run deterministic A* routing.

### 3.2 Keyframe Selection

Incoming frames are sampled at a target rate (default 1 FPS), filtered by blur variance ($\ge \tau_{\mathrm{blur}}$) and visual novelty ($\ge \tau_{\mathrm{nov}}$). File sources apply lossless backpressure when the queue fills; live sources drop the oldest pending frames and log the drop count. Detection and reconstruction consume the identical keyframe stream.

### 3.3 Reconstruction: Looped Transformer as a Multi-View Solver

The default engine is **Solv3R** [15], whose iteration-independent update operator $\mathcal{U}$ shares weights $W$ across every iteration $k$:

$$\mathbf{S}_{k+1} = \mathcal{U}\!\left(\mathbf{S}_k,\, \{\mathbf{F}_i\};\, W\right) \tag{1}$$

where $\mathbf{S}_k$ is the multi-view state at iteration $k$ and $\mathbf{F}_i$ are the frozen image features of view $i$. Adaptive stopping terminates refinement when:

$$r_k = \frac{\|\mathbf{S}_{k+1} - \mathbf{S}_k\|_2}{\|\mathbf{S}_k\|_2 + \varepsilon} < \gamma \tag{2}$$

with $\gamma = 0.02$, small stabilizer $\varepsilon > 0$, and at most $K_{\max} = 64$ solver calls [15]. Solved views can be cached as a compact KV context (2.86 MB/view). Alternative engines—Déjà View [16], Memor [17], and Delta3R [18]—plug into the same output contract (points, confidence, camera-to-world matrices, optional depth and intrinsics).

### 3.4 Map Chaining, Leveling, and Metric-Scale Gate

Overlapping windows align into the global map via a similarity transform $\mathrm{Sim}(3)$ with scale $s \in \mathbb{R}_{>0}$, rotation $\mathbf{R} \in \mathrm{SO}(3)$, and translation $\mathbf{t} \in \mathbb{R}^3$:

$$\mathbf{p}_{\mathrm{map}} = s\,\mathbf{R}\,\mathbf{p} + \mathbf{t} \tag{3}$$

Fits exceeding $\tau_{\mathrm{rmse}}$ are rejected and counted. The first accepted window sets the origin, followed by Z-up leveling. The map is marked `METRIC` only with a trusted scale reference (pilot altitude, telemetry, or explicit two-point scale); otherwise it remains `RELATIVE` and the planner refuses to emit a metric route.

### 3.5 3D Target Lifting and Multi-View Fusion

For detection box $i$ with confident back-projected 3D point set $P_i \subset \mathbb{R}^3$, prior flood-SAR work [13] computes the mean centroid $\boldsymbol{\gamma}_i$, axis-aligned extent $\boldsymbol{\delta}_i$, and camera-relative distance $\rho_i$:

$$\boldsymbol{\gamma}_i = \frac{1}{|P_i|} \sum_{\mathbf{p} \in P_i} \mathbf{p} \tag{4}$$

$$\boldsymbol{\delta}_i = \max_{\mathbf{p} \in P_i}(\mathbf{p}) - \min_{\mathbf{p} \in P_i}(\mathbf{p}) \tag{5}$$

$$\rho_i = \|\boldsymbol{\gamma}_i\|_2 \tag{6}$$

To reject background bleed and edge outliers in aerial boxes, V3R-Rescue-Mapper uses the component-wise robust **median** position:

$$\boldsymbol{\mu}_i = \operatorname{median}_{\mathbf{p} \in P_i}(\mathbf{p}) \tag{7}$$

with $\rho_i = \|\boldsymbol{\mu}_i\|_2$. Detections across distinct frames merge by class-specific 3D distance (with time-aware logic for moving classes); two same-class detections in the *same* frame are never merged.

### 3.6 Height-Aware Route Planning Surface

Over the leveled map, each grid cell $c$ records point count $|P_c|$, median height $h_c$, vertical spread, minimum, and maximum height. Adjacent 8-connected cells $a$ and $b$ are connected if and only if:

$$|h_a - h_b| \le s_{\max} \tag{8}$$

Larger steps delete the edge, turning walls, rubble faces, and cliffs into hard barriers while keeping ramps connected. A* expands cells in order of:

$$f(n) = g(n) + h(n) \tag{9}$$

where $g(n)$ is the accumulated Euclidean move cost (cardinal $1$, diagonal $\sqrt{2}$, scaled by cell size plus penalties) and $h(n)$ is the admissible straight-line heuristic. Grid construction runs in $\mathcal{O}(|P|)$ plus per-cell quantiles, and A* is strictly deterministic (fixed neighbor order, zero randomness). When no path exists, the planner emits `NO_ROUTE` without falling back to a straight line.

---

## 4. Results

*Published numbers are strictly separated by shared benchmark protocol from the primary papers. Untested cells are marked `n/r` (not reported) or `n/m` (not measured). No values are fabricated.*

### 4.1 End-to-End Systems

| System | Input | 3D Map | Metric Scale | Targets in 3D | Route on 3D | Open Src. | VRAM (rep.) | Reported Accuracy / Speed |
|---|---|---|---|---|---|---|---|---|
| **V3R-Rescue-Mapper (ours)** | Video / stream | Points, mesh, Gaussians | Yes (gated) | Yes (open-vocab.) | Yes (height-aware) | Yes | n/m | 1.23–2.68 s/win mean (1.51–5.34 s p95) on RX 5700 XT; engine 51 ms/2.1 GB (S4) or 95 ms/5.0 GB (L8) on H100 [15] |
| Flood SAR [13] | Single RGB | Labelled cloud, mesh | No (pseudo-metric) | Yes (4 classes) | No (post-proc.) | n/r | n/r | RF-DETR-Med 67.2 mAP@50–95 (51.3 human), 121.4 ms; YOLO11l-seg 52.1 (21.1 human), 6.4 ms (156 FPS) |
| VIO orthomosaic [45] | Video, IMU, GNSS | Orthomosaic, surface | GNSS/IMU | Seg. only | No | n/r | n/r | Partial embedded real-time claimed |
| UAV-cloud IR SAR [46] | IR video | 2D det. (cloud) | n/r | Yes | n/r | n/r | n/r | Cloud-dependent; exact metrics n/r |
| UAV cluster SAR [47] | Multi-UAV video | Detection | n/r | Yes | Cluster flight paths | n/r | n/r | Exact metrics n/r |
| Human3R [28] | Mono video | SMPL-X + scene + poses | Relative | People meshes | No | Yes | ~8 GB | ViT-S/672: 15.6 FPS, WA-MPJPE 129.9 (EMDB-2); ViT-L/896: 5.1–5.4 FPS, WA-MPJPE 112.2 (RTX 4090) |
| On-the-Fly3R [9] | UAV stream | Dense points | Relative | No | No | Yes | 9.9–17.6 GB | Up to 5,871 images; 95.4% cov. (Pi3X), 96.3% (VGGT-Ω) |

*Fix note:* Previous drafts mistakenly paired Human3R's ViT-S/672 speed (15 FPS) with its ViT-L/896 accuracy (WA-MPJPE 112.2). Both model tiers are now reported accurately per [28] Tables 4 and 8.

### 4.2 Offline Multi-View Reconstruction (24 Views: Solv3R Table 1 & Déjà View Table 3)

| Method | Params | TFLOPs | Peak Mem (GiB, A100) | DTU @3/@30 (L2/IR) | ETH3D @3/@30 (L2/IR) | 7-Scenes @3/@30 (L2/IR) | ScanNet++ @3/@30 (L2/IR) | nuScenes @3/@30 (L2/IR) | 5-DS Avg AUC@30 / IR |
|---|---|---|---|---|---|---|---|---|---|
| MASt3R | 689 M | 500.0 | 4.4 | 21.6/81.7 (.011/94.9) | 35.2/57.6 (.340/29.1) | 9.3/70.6 (.076/41.7) | 15.5/43.9 (.251/14.5) | 9.4/62.7 (.360/11.4) | 63.3 / 38.3 |
| MASt3R-SfM | 690 M | 1150.1 | 3.4 | 40.2/91.4 (.009/96.9) | 52.8/85.0 (.095/54.1) | 16.4/80.3 (.051/64.7) | 38.7/85.0 (.042/69.7) | 9.1/70.9 (.311/18.4) | 82.5 / 60.8 |
| VGGT | 1.26 B | 190.0 | 14.7 | 96.5/99.8 (.010/95.8) | 35.4/82.8 (.053/52.6) | 11.1/79.1 (.042/70.8) | 15.1/74.7 (.034/68.4) | 39.2/83.8 (.081/42.3) | 84.0 / 66.0 |
| VGGT-Ω-1B | 1.14 B | 99.8 | 7.9 | 77.4/98.1 (.009/97.2) | 64.1/95.4 (.024/78.6) | 21.3/87.0 (.039/65.3) | 29.9/87.3 (.032/70.6) | 42.4/85.5 (.055/62.3) | 90.7 / 74.8 |
| $\pi^3$ | 959 M | 153.8 | 6.6 | 70.2/97.3 (.009/97.3) | 43.2/84.9 (.034/66.8) | 11.3/81.3 (.032/77.8) | 76.5/97.3 (.014/94.3) | 24.8/82.4 (.078/51.0) | 88.6 / 77.4 |
| MapAnything [7] | 1.23 B | 148.4 | 20.1 | 18.1/88.8 (.014/95.2) | 37.1/73.8 (.227/40.6) | 8.2/74.6 (.044/67.9) | 70.6/96.7 (.019/89.2) | 37.8/82.8 (.089/51.9) | 83.3 / 69.0 |
| DA3-L | 411 M | 71.4 | 7.3 | 79.4/98.4 (.010/97.1) | 42.0/75.6 (.210/49.9) | 11.4/79.7 (.039/69.7) | 7.0/71.8 (.051/47.8) | 10.9/74.6 (.141/27.0) | 79.7 / 58.3 |
| DA3-G | 1.32 B | 178.7 | 13.0 | 86.4/99.1 (.010/97.1) | 63.2/83.2 (.137/64.7) | 15.4/81.3 (.037/71.0) | 24.3/80.1 (.041/57.7) | 39.8/82.3 (.080/42.0) | 84.7 / 66.5 |
| **Déjà View [16]** | **117 M** | 75.9 | 4.9 | 83.3/98.8 (.009/97.1) | 66.0/95.4 (.026/78.3) | 13.9/81.7 (.035/74.2) | 79.5/98.0 (.015/93.3) | 43.4/85.3 (.067/58.5) | 91.8 / 80.3 |
| Solv3R ($K=16$) [15] | **117 M** | 76.5 | n/r | 84.5/99.0 (.010/96.9) | 65.4/94.8 (.029/74.3) | 13.8/81.8 (.035/74.4) | 80.7/98.2 (.016/92.5) | 41.5/85.3 (.059/59.9) | 91.8 / 79.6 |
| **Solv3R ($\gamma=0.02$) [15]** | **117 M** | 91.3 | n/r | 85.5/99.1 (.010/97.0) | 70.4/96.3 (.027/77.9) | 14.2/81.9 (.034/75.8) | 81.2/98.2 (.016/92.6) | 41.5/85.3 (.059/60.4) | **92.2 / 80.7** |

### 4.3 Streaming Reconstruction (Solv3R Tables 3 & 8, H100)

| Method | ms/frame | Mem (GB) | Sintel ATE | TUM-dyn ATE | ScanNet ATE | Sintel AbsRel/$\delta$ | Bonn AbsRel/$\delta$ | KITTI AbsRel/$\delta$ | 7-Scenes Ch./NC | NRGBD Ch./NC |
|---|---|---|---|---|---|---|---|---|---|---|
| DROID-SLAM [2] | 36 | 5.7 | .164 | .065 | .137 | — | — | — | — | — |
| MASt3R-SLAM | 73 | 7.2 | .273 | .102 | .139 | — | — | — | — | — |
| SLAM-Former | 72 | 10.4 | .147 | .040 | .096 | — | — | — | — | — |
| VGGT-Long | 584 | 19.9 | .172 | .187 | .090 | .302/.681 | .068/.957 | .120/.867 | .022/.592 | .009/.765 |
| CUT3R | 52 | 6.1 | .204 | .170 | .843 | .431/.471 | .084/.939 | .130/.866 | .069/.566 | .085/.616 |
| TTT3R | 52 | 6.1 | .200 | .112 | .416 | .406/.487 | .076/.953 | .118/.893 | .026/.582 | .038/.634 |
| Spann3R | 78 | 2.6 | .311 | .147 | .767 | .649/.325 | .091/.930 | .343/.442 | .038/.566 | .046/.615 |
| Point3R | 192 | 3.5 | .388 | .171 | .694 | .478/.452 | .082/.948 | .104/.915 | .034/.578 | .054/.621 |
| LingBot-Map | 119 | 14.3 | .149 | .032 | .089 | .322/.648 | .067/.959 | .070/.955 | .021/.586 | .016/.633 |
| **Solv3R-S4 (our profile)** | **51** | **2.1** | .179 | .017 | .180 | .328/n/r | .065/n/r | .088/n/r | .072/n/r | .045/n/r |
| Solv3R-L4 | 65 | 5.0 | .163 | .017 | .091 | .321/n/r | .064/n/r | .083/n/r | .037/n/r | .024/n/r |
| **Solv3R-L8 [15]** | 95 | 5.0 | .157 | **.015** | **.077** | .322/.668 | **.064**/.956 | .078/.947 | **.018/.591** | .018/.640 |

*Déjà View note:* Under its own non-streaming Sim(3) protocol [16] (Tables 18–19), Déjà View achieves Sintel ATE **0.1191 m**, TUM-dyn ATE **0.0090 m**, and AbsRel/$\delta_{1.25}$ of **0.1983/0.6922** (Sintel), **0.0455/0.9743** (Bonn), and **0.0415/0.9772** (KITTI). Under Solv3R's L8 streaming reuse window [15] (Table 9), Déjà View diverges due to step-conditioned gates.

### 4.4 Extended Long-Horizon Streaming, Hybrid GS-SLAM, and Aerial Mill19

- **Delta3R (SpatialBench Dense, 119 scenes) [18]:** Direct Mode: AUC@30 **0.6626**, $\mathrm{ATE}_{\mathrm{norm}}$ **0.1826**, $\delta_{1.25}$ **0.9110**, AbsRel **0.1298**, F-Score **0.5510**, CD **0.1248**. VO Mode: AUC@30 **0.7227**, $\mathrm{ATE}_{\mathrm{norm}}$ **0.1196**. Peak GPU memory remains constant at **11.91 GiB** from 100 to 10K frames (vs. 25.11 GiB HorizonStream, 27.41 GiB LingBot-Map, 52.54 GiB Abot-Recon).
- **Memor (6 B, TDX 23 datasets & Long-Context up to 2,048 views) [17]:** TDX ATE **0.030**, AUC **79.7**, ray err **0.79°**, $\tau$ **54.6** (vs. Solv3R 0.062 / 71.6, Déjà View 0.068 / 69.6, VGGT-Ω 0.055 / 72.5, COLMAP 0.144 / 64.5); B3 (1,025–2,048 views) ATE **0.111** (vs. Solv3R 0.192, Déjà View 0.206, COLMAP 0.252).
- **PLANING [19]:** ScanNetV2 / ScanNet++ dense Ch-L2 **5.87 / 3.76**, ScanNetV2 PSNR **28.83 dB**, **2.1 min/scene**, ScanNetV2 ATE **0.056 m** (vs. ARTDECO 0.059 m, 2DGS 10.9 min, PGSR 21.3 min).
- **M3 [21]:** ATE RMSE on ScanNet++ **0.065 m** ($-64.3\%$ vs. VGGT-SLAM 2.0's 0.182 m), ScanNetV2 **0.051 m**, Waymo **0.773 m**, KITTI **0.890 m**; ScanNet++ PSNR **28.82 dB** (+2.11 dB over ARTDECO).
- **MIRAGE [20]:** Scene-averaged Global ATE (cm, SE(3)): Oxford Spires **4.53**, M2DGR **2.07**, INS **5.20** (Offline+HBA: **3.09 / 1.86 / 3.51**; COLMAP reference range: Oxford 4.51–7.95, M2DGR 11.56–31.26).
- **Mill19 Aerial (96 images, Solv3R Table 11) [15]:** Rubble AUC@3/@30: **Solv3R 48.9/94.1** vs. Déjà View 39.4/93.0, VGGT-Ω 34.6/91.8, $\pi^3$ 14.9/88.3, VGGT 5.3/82.4, DA3-L 3.8/74.0. Building: **Solv3R 22.5/89.6** vs. VGGT-Ω 14.6/86.4, Déjà View 11.0/87.0.

### 4.5 Detection and Segmentation Systems

| Method | Open Vocab.? | Params | Speed (rep.) | Accuracy (verified primary source) |
|---|---|---|---|---|
| GLIP-T (+Cap4M) [12] | Yes | 232 M | 0.12 FPS (V100) | 26.0 AP (LVIS minival, zero-shot) |
| Grounding DINO-T (+Cap4M) [12] | Yes | 172 M | 1.5 FPS (V100) | 27.4 AP (LVIS minival, zero-shot) |
| YOLO-World-S [12] | Yes | 13 M (77 M) | 74.1 FPS (V100) | 26.2 AP (re-param.) |
| YOLO-World-M [12] | Yes | 29 M (92 M) | 58.1 FPS (V100) | 31.0 AP (re-param.) |
| **YOLO-World-L (+CC3M†) [12]** | Yes | 48 M (110 M) | 52.0 FPS (V100) | **35.4 AP** (35.0 w/o CC3M†) |
| RF-DETR-Seg-Medium [13] | **No (closed)** | 35.7 M | 121.4 ms (8 FPS) | 67.2 mask mAP@50–95 (human 51.3) |
| YOLOv8l-seg [13] | **No (closed)** | 45.9 M | 35.2 ms (28 FPS) | 53.9 mask mAP@50–95 (human 25.3) |
| YOLOv9e-seg [13] | **No (closed)** | 59.7 M | 32.6 ms (31 FPS) | 52.6 mask mAP@50–95 (human 23.9) |
| YOLO11l-seg [13] | **No (closed)** | 27.6 M | 6.4 ms (156 FPS) | 52.1 mask mAP@50–95 (human 21.1) |
| SAFE-Net [14] | **No (closed)** | $-33.8\%$ vs v8n | n/r | +10.9% mAP@0.5:0.95 vs YOLOv8n (6,122 flood images) |

*Fix note:* Earlier drafts mislabelled RF-DETR, YOLO11l-seg, YOLOv8l-seg, and SAFE-Net as open-vocabulary. They are closed-vocabulary models fine-tuned on fixed classes.

### 4.6 Our Laptop Measurements (Relative Units, No Ground Truth)

Hardware: AMD Radeon RX 5700 XT (8 GB, DirectML), AMD Ryzen 5 5600 (6 cores), Windows 11. Engine: **Solv3R-S4**; detector: YOLO-World (ONNX).

| Run ID | Status | Frames | Keyframes | Windows | Detections | Targets | Window Time Mean / p95 (ms) |
|---|---|---|---|---|---|---|---|
| `run_20261227_180219` | finished | 38 | 38 | 6 | 55 | 29 | 1,946 / 4,796 |
| `run_20261227_191031` | stopped | 38 | 38 | 3 | 55 | 24 | 2,531 / 4,700 |
| `run_20261227_194342` | stopped | 38 | 38 | 4 | 55 | 27 | 1,234 / 1,512 |
| `run_20261227_211605` | stopped | 38 | 38 | 4 | 55 | 27 | 2,675 / 5,337 |

**8-frame self-test (`speed_test_results.txt`):** DirectML (RX 5700 XT) load 6,961 ms, 1st win 19,746 ms, 2nd win 15,480 ms; CPU (Ryzen 5 5600) load 6,769 ms, 1st win 18,670 ms, 2nd win 16,696 ms. DirectML prints a CPU fallback warning for `aten::_upsample_bicubic2d_aa.out`, explaining the modest GPU gain. Target counts vary (24–29) across identical 55 detections because only `180219` finished all 6 windows.

### 4.7 Workflow Cost Comparison (USD and BDT at 120 BDT/USD)

The all-in commercial LiDAR stack (Matrice 350 RTK + Zenmuse L2 + D-RTK 3: \$37,609–\$40,843, approx. 4.51–4.90 M BDT, plus DJI Terra Standard \$1,850/yr) costs roughly **$4.8\times$–$6.5\times$** the all-in commercial camera kit (\$5,806–\$8,505, approx. 0.70–1.02 M BDT; earlier drafts stated only the upper-bound $4.8\times$). Our open-source camera workflow uses \$0 software on an AMD/CPU laptop with any camera drone (e.g., DJI Air 3S at \$1,099 / 131,880 BDT).

---

## 5. Discussion, Future Work, and Conclusion

The contribution of V3R-Rescue-Mapper is practical integration, the height-aware grid step rule ($|h_a - h_b| \le s_{\max}$), the metric-scale safety gate, and a verified cross-paper evidence base. Next steps include benchmarking Déjà View, Memor, and Delta3R on shared ground-truth aerial sequences (e.g., 3DAeroRelief [10]), instrumenting peak VRAM, fixing the DirectML bicubic fallback, upgrading to multi-level traversability graphs with corridor smoothing [36]–[38], and adding inertial scale recovery [25], [26].

---

## 6. References

*See `docs/paper/latex/references.bib` for the complete, deduplicated, IEEE-formatted BibTeX database (zero reserved/placeholder entries; author mismatches corrected for DROID-SLAM [2], MASt3R-Fusion [5], Speed3R [6], and ConsCa [26]).*

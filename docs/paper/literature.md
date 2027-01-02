# Literature Reference Tracker (V3R-Rescue-Mapper paper)

This file tracks every reference used in `docs/paper/paper.md`. It is a **continuation** of the previous
capstone lit review (`docs/paper/main.pdf.pdf`, which surveyed airframe/power systems, visual SLAM and
3D reconstruction, and disaster response, with Tables 2.1-2.3). That paper covered the drone platform;
**this paper** focuses on the streaming pipeline: drone video -> 3D reconstruction -> people/targets in
3D -> 3D route. The drone platform and airframe literature from the previous paper are referenced only
for context and are not re-reviewed here.

Each entry gives: full citation, what the work is, key numbers we may quote, the **pipeline stage** it
belongs to (with the paper section), and `[VERIFY]` markers where we did not read the full result table.
No numbers are invented. Unverified values stay blank in `paper.md`.

Sections numbered to match `paper.md` (which was restructured for pipeline novelty). Reference numbers
`[n]` match Section 8 of `paper.md`; append new papers at the end rather than renumbering.

---

## Pipeline stages used in this paper

- **S0 Problem and prior art** - why 2D-only or LiDAR-only pipelines leave gaps (prior lit review).
- **S1 Video / keyframes** - streaming acquisition and frame selection.
- **S2 Detection** - open-vocabulary people/objects detection in 2D.
- **S3 Reconstruction** - 3D geometry from views (feed-forward, streaming, looped, metric).
- **S4 Map + metric scale** - chaining windows, leveling, and the scale problem.
- **S5 3D targets** - lifting detections into 3D, fusing tracks, human-centric reconstruction.
- **S6 Height-aware route** - planning over real geometry, scale gates, refinement.
- **S7 Evaluation and cost** - what to compare, and why not to train large models.

---

## S0 / S1: context from the previous lit review (continuity only)

### [1] Rezwan and Choi (2022). Artificial intelligence approaches for UAV navigation.
IEEE Access, 10:26320-26339, 2022. doi: 10.1109/ACCESS.2022.3157626.
- Survey classifying UAV navigation into search-based (recompute each step: PSO, GA) and
  learning-based (learn once, reuse: RL, deep learning). Does not build or test anything; assumes
  the drone already knows its position.
- Use: **S0** - frames why "position is known" is a hidden assumption our paper removes.

### [2] Teed and Deng (2021). DROID-SLAM.
NeurIPS 2021, pp. 16558-16569. arXiv:2108.10869.
- Learned SLAM for monocular/stereo/RGB-D; updates pose and depth together, iterated. 30 of 32 scenes
  tracked vs 19 of 32 for the next best in the review's table. Needs up to 24 GB GPU memory for long
  runs; never tested on a real flying drone.
- Use: **S3/S4** - accuracy benchmark and a memory ceiling to explain why our pipeline targets
  lighter, feed-forward models.

### [3] Zhang, Tao, Dellaert, and Fallon (2026). SCARF-SLAM.
arXiv:2606.00307, 2026.
- Classical SLAM tracks; feed-forward geometric foundation model maps; scale-optimized submaps.
  Reports +10-20% accuracy, about 2 cm per 10 m indoors and 10 cm per 30 m outdoors.
  Running two systems costs more compute.
- Use: **S4** - the "track with classical SLAM, map with a GFM" alternative and its cost.

### [4] Kumar, Deepak, and Kumar (2026). Robust visual SLAM for UAV navigation in GPS-denied and
degraded environments: a multi-paradigm evaluation and deployment study.
arXiv:2605.03678, 2026.
- Compares ORB-SLAM3, DPVO, DROID-SLAM, DUSt3R, MASt3R under dark/dusty/blur on Jetson Nano and
  Orin. Older ORB-SLAM3 fails badly in fog/low light; DPVO is light enough for a small board;
  MASt3R is most accurate but too heavy. No fixed-wing drone, no fast banking flight.
- Use: **S3/S6** - hardware feasibility and the "fast, real flight" gap.

### [5] Ren, Tan, and Han (2025). MASt3R-Fusion: integrating feed-forward visual model with IMU,
GNSS for high-functionality SLAM.
arXiv:2509.20757, 2025.
- Fuses MASt3R with IMU and GNSS; less drift; works with as little as one satellite. Tested on
  ground vehicles, not drones.
- Use: **S4** - template for fusing our gyro with the camera feed to cut drift.

### [6] Ren, Zhu, Lu, Cai, Yin, Kong, Lin, Chen, and Zhang (2026). Speed3R: sparse feed-forward 3D
reconstruction models.
arXiv:2603.08055, 2026.
- Dual-branch sparse attention, coarse-to-fine; about 12.4x faster on 1000-image sequences, small
  accuracy trade-off, needs tuning.
- Use: **S3** - speed option for full-flight reconstruction (hours to minutes).

### [7] Keetha, Muller, Schonberger, Porzi, Zhang, Fischer, Knapitsch, Zauss, Weber, Antunes, Luiten,
Lopez-Antequera, Rota Bulo, Richardt, Ramanan, Scherer, and Kontschieder (2025). MapAnything: universal
feed-forward metric 3D reconstruction.
arXiv:2509.13414, 2025.
- One model, any input (image plus optional pose or depth); factored depth, pose, and scale output.
  Matches or beats specialist models on 12+ tasks. Large and heavy; untested on sparse/noisy pose.
- Use: **S4** - metric-scale reference and the "feed pose directly, skip pose estimation" option.

### [8] Y. Ren, F. Zhu, G. Lu, Y. Cai, L. Yin, F. Kong, J. Lin, N. Chen, and F. Zhang (2025).
Safety-assured high-speed navigation for MAVs. Science Robotics, 10(98):eado6187, 2025.
- Solid-state LiDAR plus a trajectory planner that adjusts the flight path in real time at 20+ m/s
  through cluttered space. Most power goes to motors; LiDAR adds weight and cost; built for short
  speed bursts, not long-endurance coverage.
- Use: **S6** - what LiDAR can do, to bound how far a camera-only route can be trusted.

These are carried forward from the previous paper; they are not new research for this draft.

---

## S1: video, streaming acquisition, and large-area UAV reconstruction

### [9] Shen, Lou, Yu, Wang, Ji, Wang, and Zhan (2026). On-the-Fly3R: towards robust online 3D
reconstruction with feed-forward 3R models for large-scale UAV scenarios.
arXiv:2609.00923, 2026 (submitted to ICRA 2027).
- Training-free progressive online reconstruction for large UAV imagery: retrieval-guided dynamic
  subset selection for unordered streams, a validation-rejection-retry loop for global consistency,
  and pose-graph optimization with loop closure. Scales feed-forward 3R to 5,000+ images in
  square-kilometer scenes; better accuracy than several streaming SOTA. Exact deltas: `[VERIFY]`.
- Use: **S1** - the closest work to drone/UAV streaming; informs large-area future work.

### [10] 3DAeroRelief: the first 3D benchmark UAV dataset for post-disaster assessment.
Scientific Data, 2026. https://www.nature.com/articles/s41597-026-07341-w
- Builds high-resolution point clouds from UAV footage over hurricane-impacted Florida (Hurricane Ian,
  2022) using SfM + MVS. Provides a disaster-specific 3D benchmark.
- Use: **S7** - evaluation basis for disaster 3D maps; also shows SfM/MVS (offline, accurate) as a
  baseline against feed-forward streaming.

### [11] Large-scale photorealistic outdoor 3D scene reconstruction from UAV imagery using Gaussian
splatting. arXiv:2602.20342, 2026.
- End-to-end pipeline: RTMP live stream, sensor fusion, pose estimation, 3DGS optimization, continuous
  updates, low latency. Reconstruction quality within 4-7% of high-fidelity offline references, with
  much lower end-to-end latency than NeRF. AR/VR integration.
- Use: **S3/S7** - real-time UAV Gaussian reconstruction and the latency/quality trade-off.

---

## S2: detection (2D) of people and objects

### [12] Cheng et al. (2024). YOLO-World: real-time open-vocabulary object detection.
CVPR 2024. arXiv:2401.17270.
- Open-vocabulary YOLO via vision-language pretraining, RepVL-PAN, and region-text contrastive loss.
  Zero-shot LVIS minival (V100): -S 26.2 AP @ 74.1 FPS; -M 31.0 @ 58.1; -L 35.0 @ 52.0; -L + CC-250K
  35.4 @ 52.0; -XL 36.6 (74M params). Fine-tuned is much higher.
- Use: **S2** - our base detector.

### [13] Madhiha, Mazumder, Islam, and Alam (2026). Monocular vision-based flood depth assessment for
autonomous aerial search and rescue: a unified segmentation and depth estimation framework.
arXiv:2612.18392, 11 Dec 2026. (20 pages, 7 figures, 6 tables.)
- Direct end-to-end SAR pipeline from a single RGB image. Depth Anything 3 gives relative depth,
  predicted intrinsics, per-pixel confidence, and a sky mask. Segmentation: RF-DETR-Seg-Medium and
  four YOLO variants fine-tuned on a merged 5,021-image corpus (3,866/434/721), at 432x432, 100 epochs.
  Segmentation results (mAP@50-95): RF-DETR-Medium 67.2 (human 51.3, vehicle 73.5, house 73.8, flood
  78.6); YOLOv8l-seg 53.9 (human 25.3); YOLO11l-seg 52.1 @ 156 FPS / 6.4 ms; YOLOv9e-seg 52.6;
  YOLO26l-seg 52.1. Params: RF-DETR 35.7M, YOLO11l 27.6M, YOLOv9e 59.7M.
  3D: per-instance centroid gamma_i, extent delta_i, camera-relative distance rho_i, and relative height
  from a 95th-percentile ground reference. On a sample scene it localized 34 objects (e.g. human_1 at
  z=1.37 with 6,561 supporting points; house_1 at z=24.45 with 187 points).
  **Key limitation (their own):** depth is relative, so coordinates are "pseudo-metric" and used for
  ordering, not absolute positioning; and they state that "for more detailed path planning in
  post-processing, the final mesh output might be required" - i.e. they do not plan in 3D.
- Use: **S2/S3/S5** - closest pipeline comparison. Our novelty vs. this work: (a) we keep the map in
  a leveled metric frame when a scale reference exists, and refuse to emit a route otherwise; (b) we
  plan the route on the height-aware surface instead of deferring to post-processing; (c) we support
  streaming frames, not only single images.

### [14] SAFE-Net: scale-aware feature enhancement for aerial person detection in flood imagery.
CVPR Workshops 2026 (AERO-HPR). Sivapuram et al.
- YOLOv8n with a Scale-Aware Feature Enhancement module; UAV-Flood Survivor Detection (UAV-SURV)
  dataset of 6,122 annotated aerial images. +10.9% mAP@0.5:0.95 over YOLOv8n with 33.8% fewer params.
- Use: **S2** - evidence that aerial small-person detection is hard and that targeted architectural
  fixes help (a candidate fine-tuning direction).

---

## S3: reconstruction (feed-forward, streaming, looped, metric, Gaussian)

### [15] Kwak, Tagliasacchi, Kagami, Ono, and Yi (2026). Solv3R: 3D looped transformer as a multi-view
solver. arXiv:2611.02857 (v1 2 Nov 2026; v2 24 Nov 2026). Code: github.com/ubc-vision/solv3r.
- Looped transformer whose update operator is iteration-count independent, so solved and new views can
  be updated together or selectively, with solved views cached as key-value context. Default engine in
  our pipeline. Benchmark numbers: `[VERIFY]`.
- Use: **S3** - primary reconstruction method and the loop math in our methodology.

### [16] Burzio, Fischer, Elflein, Zhou, de Lutio, Ren, Huang, Huang, Pollefeys, Leal-Taixe, Gojcic, and
Turki (2026). Deja View: looping transformers for multi-view 3D reconstruction. arXiv:2605.30215
(v1 28 May 2026; v3 1 Dec 2026). NeurIPS 2026 (Oral). Code: github.com/nv-tlabs/dvlt.
- One transformer block applied K times; K is an inference-time compute knob. Matches or beats much
  larger feed-forward baselines on five benchmarks with fewer parameters and comparable/lower compute.
  Numbers: `[VERIFY]`.
- Use: **S3** - selectable alternative engine; supports "looping is a general trick".

### [17] Keetha, Zhang, Schonberger, et al. (2026). Memor: scaling flexible memory decoding for spatial
intelligence. arXiv:2612.38632, 23 Dec 2026. Project: facebookresearch.github.io/memor.
- One scene memory read out by task queries (points, rays, language, noisy tokens); same weights
  offline or online; 6B params; most accurate feed-forward reconstruction offline and online; without
  bundle adjustment matches or beats SfM on up to 2,048 views; only task decoders are trained.
  Explicitly discusses Solv3R as concurrent work. Per-dataset errors: `[VERIFY]`.
- Use: **S3/S4** - cloud/alternate backend; "one memory, many tasks" mirrors our shared map.

### [18] Liu, Wang, Guo, Wang, Cao, Wu, Zhao, Zhang, Peng, Wang, Guo, and Zhang (2026). Delta3R: delta
memory for streaming 3D reconstruction. arXiv:2612.31363, 18 Dec 2026. (Tencent Hunyuan + CASIA.)
- Frame-wise Delta Attention updates a fixed-size recurrent state from all tokens in a frame with
  content-adaptive write strengths, preserving cross-frame causality. Reports about 40% lower module
  peak memory than token-wise KDA, and on SpatialBench Dense (119 scenes, 16 datasets) Direct Mode
  improves AUC@30, depth accuracy, and point-cloud F-score by 2.6, 9.7, and 4.6 points over the
  strongest prior per metric. Claims constant VRAM to 10K frames: `[VERIFY]`.
- Use: **S3** - newest streaming SOTA; candidate for very long streams or tight memory.

### [19] Jiang, Ren, Li, Song, Li, Xu, Lu, Dong, Zhang, Feng, Dai, and Yu (2026). PLANING: a loosely
coupled triangle-Gaussian framework for streaming 3D reconstruction. arXiv:2601.22046 (v3 25 Nov 2026).
NeurIPS 2026. Project: city-super.github.io/PLANING; code: github.com/InternRobotics/PLANING.
- Explicit triangles model geometry, Gaussians model appearance; decoupled updates. Dense mesh
  Chamfer-L2 18.52% better than PGSR; +1.31 dB PSNR over ARTDECO; about 2.1 min per ScanNetV2 scene
  (over 5x faster than offline 2DGS) at optimization-matched quality.
- Use: **S3** - strong streaming baseline; predecessor of MIRAGE.

### [20] Wang, et al. (2026). MIRAGE: metric inference and reliability-aware Gaussian estimation from
feed-forward vision. arXiv:2610.12568, 8 Oct 2026. Project: hiroxzwang.github.io/publications/mirage.
- Fixes PLANING's metric-scale and drift weaknesses by anchoring feed-forward geometry to LiDAR-IMU
  metric motion with reliability-aware online pose correction. Still Gaussian. New long-horizon indoor
  monocular benchmark; beats COLMAP on trajectory. Benchmark: 10 synchronized RGB-LiDAR-IMU sequences,
  71,536 frames, 59.6 min, 1.15 km. COLMAP-relative ATE: `[VERIFY]`.
- Use: **S4** - the reference for how to fix scale and drift when extra sensing exists; motivates our
  metric gate.

### [21] Ren, Li, Jiang, Xu, Lu, Xu, Dong, Pang, Yu, and Dai (2026). M3: dense matching meets multi-view
foundation models for monocular Gaussian Splatting SLAM. arXiv:2603.16844, 17 Mar 2026.
- Matching head on a multi-view foundation model for fine dense correspondences, integrated into
  monocular GS-SLAM, with dynamic-area suppression and cross-inference intrinsic alignment. 64.3% lower
  ATE RMSE than VGGT-SLAM 2.0; +2.11 dB PSNR over ARTDECO on ScanNet++.
- Use: **S4** - pose precision bottleneck for optimization; relevant to route start pose.

### [22] Xu, Ren, Guo, Jiang, Lu, Xu, and Yu (2026). AquaFlow: a monocular Gaussian Splatting SLAM for
underwater streaming reconstruction. arXiv:2608.22906, 24 Aug 2026.
- Monocular 3DGS streaming SLAM for underwater, with a foundation model fine-tuned underwater,
  medium-guided incremental Gaussian init, and a distance-conditioned hybrid representation with a
  physics-based optical model. 62 trajectories; 13.2% lower average localization error and +4.74 dB
  PSNR vs WaterSplat-SLAM.
- Use: **S3/S7** - domain adaptation example; future work.

### [23] Ren, Lu, Xu, Jiang, Huang, Shen, Yu, and Dai (2026). GeoVerse: world-consistent novel view
synthesis in geometric latent space. arXiv:2609.35734 (v2 29 Sep 2026).
- Novel views in a 3D foundation model's geometric latent space, appearance priors from a video
  generator, and a global spatial memory for cross-view consistency. +2.23 dB PSNR on DL3DV and 32.4%
  lower ATE on Mip-NeRF360 vs GLD.
- Use: **S6/S7** - view consistency for the operator view; future work.

### [24] Shen, Lou, Yu, Wang, Ji, Wang, and Zhan (2026). On-the-Fly3R (see [9]) - listed here only to
avoid duplicate numbering; not a separate entry.

### [25] "3D Gaussian Splatting for Real-Time Radiance Field Rendering." Kerbl, Kandazir, and
Kopanas (SIGGRAPH 2023); and "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis."
Mildenhall et al. (ECCV 2020).
- Background representation references for why we keep both point clouds and a Gaussian surface.
  `[VERIFY]` exact page/DOI details before final submission.
- Use: **S3** - representation background.

---

## S4: map chaining, leveling, and metric scale

### [26] "VI3: grounding pretrained 3D foundation models with inertial cues." arXiv:2609.03824, 3 Sep 2026.
- Model-agnostic framework that uses only IMU readings to metric-anchor a pretrained 3D foundation
  model via preintegration. Details/accuracy: `[VERIFY]`.
- Use: **S4** - IMU-only scale recovery as a lighter alternative to MIRAGE's LiDAR+IMU.

### [27] "ConsCa: context-aware scale estimation for long-horizon monocular 3D reconstruction."
arXiv:2612.49943, 31 Dec 2026. Tang, Jia, Jia, Ma, and Zhang (Peking University).
- Context-aware scale estimation to keep a persistent scale reference across windows for long-horizon
  monocular reconstruction. Numbers: `[VERIFY]`.
- Use: **S4** - evidence that scale drift is a family-wide open problem.

### [28] "SCARF-SLAM" is [3] above; no separate entry.

---

## S5: 3D targets, people reconstruction, and tracking

### [29] Zhang, Kaufmann, Xue, Song, and Oswald (2025). ODHSR: online dense 3D reconstruction of humans
and scenes from monocular videos. CVPR 2025. arXiv:2504.13167.
- Unified online camera tracking, human pose estimation, and human-scene reconstruction with 3DGS;
  human deformation module for out-of-distribution poses; occlusion-aware silhouette rendering and
  monocular geometric priors. Superior or on-par on EMDB and NeuMan for tracking, pose, synthesis, and
  runtime. Exact metrics: `[VERIFY]`.
- Use: **S5** - why online human-scene reconstruction is the right model for a moving person in a scene.

### [30] Chen, Chen, Xue, Chen, Xiu, and Pons-Moll (2026). Human3R: everyone everywhere all at once.
ICLR 2026. arXiv:2510.06219. Project: fanegg.github.io/Human3R; code: github.com/fanegg/Human3R.
- Single feed-forward, single-stage model (prompt-tuned CUT3R) reading multi-person SMPL-X bodies,
  dense scene geometry, and camera poses in one pass from casual monocular video. About 15 FPS on an
  RTX 4090 (ViT-S/672) with about 8 GB VRAM; trained on one 48GB GPU for one day. EMDB-1 local mesh:
  PA-MPJPE 48.5, MPJPE 73.9, PVE 86.0 (vs Multi-HMR 50.1/81.6/95.7). EMDB-2 global motion:
  WA-MPJPE 112.2, W-MPJPE 267.9, RTE 2.2 (vs WHAM 135.6/354.8/6.0).
- Use: **S5** - the reference for joint multi-person reconstruction in the world frame; also a
  caution that it is heavy for onboard use and that "one GPU for a day" is a training figure, not an
  inference requirement.

### [31] Zhang, Kaufmann, Xue, Song, and Oswald (2025). ODHSR (see [29]) - no separate entry.

### [32] Guo, et al. (2026). TagSplat: topology-aware Gaussian splatting for dynamic mesh modeling and
tracking. CVPR 2026.
- Topology-consistent Gaussian and mesh sequences with 1-ring regularization and a differentiable mesh
  rasterizer; enables 3D keypoint tracking on the mesh surface. Numbers: `[VERIFY]`.
- Use: **S5** - future work for trackable, topology-stable people meshes.

### [33] Liang, Zhang, Tang, Lin, Huang, Chang, and Xiao (2026). ShapeGaussian: high-fidelity 4D human
reconstruction in monocular videos via vision priors. arXiv:2602.05572, 5 Feb 2026.
- Template-free 4D human reconstruction from casual monocular video using vision priors to handle
  high-deformation motion. Numbers: `[VERIFY]`.
- Use: **S5** - template-free option for unknown people (relevant when identity is not known).

### [34] "HumanSplatHMR: closing the loop between human mesh recovery and Gaussian Splatting avatar."
arXiv:2605.02784, 2026.
- Joint optimization of 3D human pose and a high-fidelity avatar with a Cloth-Aware Mesh-Embedded Loss
  (CAMEL); photometric/depth/segmentation losses backpropagate to pose and global position. Numbers:
  `[VERIFY]`.
- Use: **S5** - pose-refinement idea for future work.

### [35] Yin, et al. (2025). EasyRet3D: uncalibrated multi-view multi-human 3D reconstruction and
tracking. WACV 2025.
- Compositional framework (automatic calibration, adaptive stitching, optimization) with off-the-shelf
  models, no manual calibration or task-specific training, across uncalibrated views in the wild.
  Numbers: `[VERIFY]`.
- Use: **S5** - multi-human handling when calibration is unavailable.

### [36] "A survey of 3D Gaussian splatting-based dynamic human reconstruction." Computational Science
Journal (CAST), 2026. https://doi.org/10.11996/JG.j.2095-302X.2026050954
- Surveys canonical representation, pose-driven deformation, tile-based rasterization, losses, and
  datasets for dynamic human reconstruction. Use: **S5** - survey/context for human reconstruction.
- `[VERIFY]` exact authors/DOI before final submission.

### [37] "A general framework for Gaussian Splatting-based human-centric volumetric videos." Visual
Intelligence (Springer), 2026. https://doi.org/10.1007/s44267-026-00111-7
- End-to-end dynamic Gaussian pipeline from acquisition to viewing, with compression and a
  cross-platform renderer, plus a dataset of over 130 sequences from an 81-camera rig. Numbers:
  `[VERIFY]`.
- Use: **S5/S7** - volumetric/video capture and rendering context; future work.

### [38] "CoGS: compositional dynamic human-object scenes Gaussian splatting from monocular video."
arXiv:2606.28820, 27 Jun 2026.
- Three-branch compositional GS (articulated human, rigid object, static scene) with a six-stage
  optimization; better human-object interaction and in-the-wild rendering on HOSNeRF and NeuMan.
  Numbers: `[VERIFY]`.
- Use: **S5** - human-object separation for scenes with movable objects (e.g. vehicles, debris).

---

## S6: height-aware route planning and safe navigation

### [39] Chen, Shorinwa, Bruno, Swann, Yu, Zeng, Nagami, Dames, and Schwager (2025). Splat-Nav: safe
real-time robot navigation in Gaussian splatting maps. IEEE Trans. Robot., 41:2765-2784, 2025.
arXiv:2403.02751. DOI 10.1109/TRO.2025.3552348.
- Splat-Plan builds a safe polytope corridor from ellipsoid collision tests, then fits a Bezier
  trajectory inside it; Splat-Loc localizes by rendering and feature matching (PnP/RANSAC). Replanning
  >2 Hz, pose about 25 Hz, about an order of magnitude faster than NeRF navigation. 126 hardware
  flights; one collision in 120 in one reported test (per the project digest; `[VERIFY]` exact wording).
- Use: **S6** - corridor + Bezier smoothing reference; safe route refinement.

### [40] Yu, Zhao, and Xu (2026). Planning-oriented 3D scene completion via coupled TUDF-occupancy
representation learning from partial observations. arXiv:2609.36543, 29 Sep 2026.
- Predicts occupancy + TUDF together, runs 3D A* for an initial path, then refines with trajectory
  optimization (smoothness + clearance terms). Numbers: `[VERIFY]`.
- Use: **S6** - two-stage route-then-refine; motivates our refinement discussion.

### [41] Tang, et al. (2026). Path planning on multi-level point cloud with a weighted traversability
graph. IET Cyber-Systems and Robotics, 2026. DOI 10.1049/csy2.70069.
- Weighted traversability graph with modified A* for multi-level point clouds; claims >70% memory
  reduction, about 2x faster surface retrieval, and 100% success in tested multi-level scenes where
  single-height 2.5D fails.
- Use: **S6** - principled upgrade to a traversability graph; motivates v2 3D.

### [42] "Beyond geometry: efficient topologically-grounded navigation in complex 3D environments."
arXiv:2605.17302, 2026.
- Weighted A* with Z-connected successors and a distance-to-obstacle heuristic to avoid floor aliasing
  in multi-storey scenes. Numbers: `[VERIFY]`.
- Use: **S6** - Z-connected neighbour design and the aliasing warning.

### [43] "HCOA*: hierarchical class-ordered A* for navigation in semantic environments."
arXiv:2505.03128, 6 May 2025.
- Hierarchical A* over a 3D scene graph with a total order over semantic classes; about 25% fewer
  expanded nodes and about 16% less compute on uHumans2.
- Use: **S6** - semantic hierarchy future work (ties to TODO-102).

### [44] "SE(2) navigation mesh." arXiv:2607.01454, 1 Jul 2026.
- Traversability via footprint masks, a graph over yaw-specific layers, and A*-String-Pulling-A*
  (ASA); online update from streaming point clouds. Claims >50% more traversable area than classical
  navmeshes, 6.2% shorter geometric paths, and path cost 87% of initial.
- Use: **S6** - heading-aware planning future work.

### [45] "HorizonNav: geometry-guided video diffusion for anticipatory 3D robot navigation." arXiv:2610.13849, 2026.
- RRT in reconstructed 3D space; converts the point cloud to an occupancy map with obstacle inflation;
  suited to irregular/narrow geometry and replanning as the map updates. Numbers: `[VERIFY]`.
- Use: **S6** - gap-handling / connectivity-check option.

### [46] "Active next-best-view optimization for risk-averse path planning." arXiv:2510.06481, 2025.
- Risk-averse planning with average-value-at-risk maps over an online 3DGS radiance field, local A*
  on safe lattice points, and SE(3) Riemannian optimization for next-best-view. Numbers: `[VERIFY]`.
- Use: **S6** - risk-aware safety layer future work.

### [47] "Path planning in 3D terrain environments based on the A* algorithm." 2026 5th International
Conference on Big Data, Information and Computer Network.
- A* on a regular-grid DEM using distance and slope in the evaluation function for 3D terrain.
  Numbers: `[VERIFY]`.
- Use: **S6** - slope cost precedent (our v1.1).

### [48] "Real-time visual-inertial orthomosaic surface generation and segmentation pipeline for
disaster response." 2026. ScienceDirect (S2667393226000451).
- Real-time orthomosaic, surface reconstruction, and semantic segmentation from UAV imagery using
  broadcast GNSS only, with an IMU, a depth network, and a segmentation network; end-to-end from
  capture to tile publishing, with results partially on embedded hardware. Exact numbers: `[VERIFY]`.
- Use: **S1/S4/S6** - closest "real-time disaster pipeline" comparison; we differ by feed-forward
  streaming reconstruction, explicit 3D targets, and a height-aware route with a scale gate.

### [49] "An end-to-end UAV-cloud-AI pipeline for infrared-based real-time person detection in SAR
missions." ISPRS Annals X-2-W2, 2025, pp. 95-2025.
- Five-stage UAV-to-cloud infrared person detection pipeline. Numbers: `[VERIFY]`.
- Use: **S2/S7** - cloud vs. on-device comparison; shows the cloud dependency cost.

### [50] "AI-enhanced UAV clusters for search and rescue in natural disasters." Aerospace, 19(1):31,
2025. DOI 10.3390/a19010031.
- UAV cluster coordination plus AI human detection: area of interest, optimal flight paths, and
  real-time analysis. Numbers: `[VERIFY]`.
- Use: **S0/S7** - multi-UAV context; our work is single-UAV; future work.

---

## How to use this tracker

- Every numeric claim in `paper.md` must map to one entry. If an entry says `[VERIFY]`, the value stays
  blank in `paper.md` until it is read from the source table.
- When a section moves, update the "Use" line; do not delete the entry.
- Add new papers at the end (next free `[n]`) to keep existing references stable.
- The previous paper's references [1]-[8] above are carried forward for continuity; the previous paper's
  Table 2.2 (SLAM) and Table 2.3 (disaster response) remain valid for their own paper.

## Index

| # | Short name | Year | Stage | Used in paper.md |
|---|---|---|---|---|
| 1 | Rezwan & Choi | 2022 | S0 | Intro, gap |
| 2 | DROID-SLAM | 2021 | S3/S4 | Related, method |
| 3 | SCARF-SLAM | 2026 | S4 | Related, method |
| 4 | Kumar et al. | 2026 | S3/S6 | Related, method |
| 5 | MASt3R-Fusion | 2025 | S4 | Method |
| 6 | Speed3R | 2026 | S3 | Method |
| 7 | MapAnything | 2025 | S4 | Method |
| 8 | Ren et al. (Sci Robot) | 2025 | S6 | Related |
| 9 | On-the-Fly3R | 2026 | S1 | Intro, future |
| 10 | 3DAeroRelief | 2026 | S7 | Results |
| 11 | UAV 3DGS pipeline | 2026 | S3/S7 | Results |
| 12 | YOLO-World | 2024 | S2 | Method, results |
| 13 | Flood depth/SAR (Madhiha et al.) | 2026 | S2/S3/S5 | Gap, results |
| 14 | SAFE-Net | 2026 | S2 | Results |
| 15 | Solv3R | 2026 | S3 | Method, results |
| 16 | Deja View | 2026 | S3 | Method, results |
| 17 | Memor | 2026 | S3/S4 | Method, results |
| 18 | Delta3R | 2026 | S3 | Method, results |
| 19 | PLANING | 2026 | S3 | Method, results |
| 20 | MIRAGE | 2026 | S4 | Gap, method, results |
| 21 | M3 | 2026 | S4 | Gap, results |
| 22 | AquaFlow | 2026 | S3/S7 | Future |
| 23 | GeoVerse | 2026 | S6/S7 | Future |
| 24 | (duplicate of [9]) | - | - | - |
| 25 | NeRF / 3DGS | 2020/2023 | S3 | Related |
| 26 | VI3 | 2026 | S4 | Gap, future |
| 27 | ConsCa | 2026 | S4 | Gap, future |
| 28 | (duplicate of [3]) | - | - | - |
| 29 | ODHSR | 2025 | S5 | Method, results |
| 30 | Human3R | 2026 | S5 | Method, results |
| 31 | (duplicate of [29]) | - | - | - |
| 32 | TagSplat | 2026 | S5 | Future |
| 33 | ShapeGaussian | 2026 | S5 | Future |
| 34 | HumanSplatHMR | 2026 | S5 | Future |
| 35 | EasyRet3D | 2025 | S5 | Future |
| 36 | 3DGS dynamic human survey | 2026 | S5 | Related |
| 37 | Human volumetric video framework | 2026 | S5/S7 | Future |
| 38 | CoGS | 2026 | S5 | Future |
| 39 | Splat-Nav | 2025 | S6 | Method, results |
| 40 | TUDF planning | 2026 | S6 | Method, results |
| 41 | Weighted traversability graph | 2026 | S6 | Method, results |
| 42 | Topologically-grounded nav | 2026 | S6 | Method, gap |
| 43 | HCOA* | 2025 | S6 | Future |
| 44 | SE(2) navigation mesh | 2026 | S6 | Future |
| 45 | HorizonNav | 2026 | S6 | Future |
| 46 | Risk-averse NBV | 2025 | S6 | Future |
| 47 | Terrain A* | 2026 | S6 | Method, results |
| 48 | Real-time VIO orthomosaic | 2026 | S1/S4/S6 | Results |
| 49 | UAV-cloud-IR SAR | 2025 | S2/S7 | Results |
| 50 | AI UAV clusters SAR | 2025 | S0/S7 | Results |

---

## Verification log (2 Jan 2027)

Numbers below were read from the source (abstract page or arXiv HTML table) and are used in
paper.md Tables II to VII. Anything still without a value is marked n/r (not reported).

| Ref | Item | Verified value | Source |
|---|---|---|---|
| [15] Solv3R | streaming: time, memory | 95 ms/frame, 5.0 GB | arXiv HTML Table 3 |
| [15] Solv3R | ATE: Sintel, TUM-dyn, ScanNet | 0.157, 0.015, 0.077 | Table 3 |
| [15] Solv3R | Chamfer, NC: 7-Scenes; NRGBD | 0.018 / 0.591; 0.018 / 0.640 | Table 3 |
| [15] Solv3R | 128 views memory vs VGGT | 1.38 GiB vs 13.98 GiB | Section on block-wise solving |
| [15] Solv3R | relocalisation 7-Scenes | 3.58 cm / 0.95 deg, recall 72.8%, 51 ms, cache 2.86 MB/view | Table 2 |
| [15] Solv3R | relocalisation Cambridge | 63.5 cm / 0.74 deg, recall 24.9% | Table 2 |
| [15] Solv3R | params, compute | 117 M, 91.3 TFLOPs | Table 1 |
| [18] Delta3R | memory, benchmark | about 40% lower module peak memory; +2.6 / +9.7 / +4.6 points on SpatialBench Dense (119 scenes, 16 datasets) | Abstract |
| [17] Memor | scale | 6 B params, up to 2,048 views without bundle adjustment | Abstract |
| [19] PLANING | quality, speed | Chamfer-L2 18.52% better than PGSR; +1.31 dB PSNR over ARTDECO; 2.1 min per ScanNetV2 scene; >5x faster than offline 2DGS | Abstract |
| [20] MIRAGE | scope | 10 sequences, 71,536 frames, 59.6 min, 1.15 km; beats COLMAP on trajectory (exact ATE n/r) | Abstract + project page |
| [21] M3 | ScanNet++ | 64.3% lower ATE RMSE than VGGT-SLAM 2.0; +2.11 dB PSNR over ARTDECO | Abstract |
| [30] Human3R | speed, memory | 15 FPS, 8 GB VRAM; one day on one GPU, BEDLAM | Abstract |
| [30] Human3R | EMDB-2 | WA-MPJPE 112.2 vs WHAM 135.6 | Results |
| [9] On-the-Fly3R | scale | 5,000+ images, square-kilometre UAV scenes | Abstract |
| [39] Splat-Nav | rates | re-plan >2 Hz, pose about 25 Hz, 126 hardware flights | Abstract |
| [12] YOLO-World | LVIS minival | 26.2 AP @ 74.1 FPS (S); 31.0 @ 58.1 (M); 35.0 @ 52.0 (L); 36.6 (XL, 74 M) | Paper table |
| [13] Flood SAR | segmentation | RF-DETR-Seg-Medium 67.2 mAP@50-95 (human 51.3), 35.7 M, 121.4 ms; YOLO11l-seg 52.1 (human 21.1), 27.6 M, 6.4 ms; YOLOv8l-seg 53.9 (human 25.3); 5,021-image corpus | Tables 2 and 4 |
| [14] SAFE-Net | gain | +10.9% mAP@0.5:0.95 over YOLOv8n, 33.8% fewer params, 6,122 images | Abstract |

## Our own measurements

- output/results/measured_results.md: run times, counts, engine self-test (GPU vs CPU), hardware.
- 
uns/*/report.md, speed_test_results.txt, utils/run_summary.txt: raw sources.
- Hardware: AMD Radeon RX 5700 XT (DirectML), AMD Ryzen 5 5600.
- Missing on purpose: VRAM peak, ATE, Chamfer (no ground truth for the video-only sample).

## Price sources (for the cost tables)

Prices are dealer or store listings read in late 2026, converted to BDT at 1 USD = 120 BDT.

| Item | USD | Where |
|---|---|---|
| Mavic 3 Enterprise | 3,570 (discontinued, dealer stock 4,599) | flightbrief.news |
| M3E RTK kit | 5,227 | aerocartwright.com cost table |
| M3E all-in (with software) | 5,806 to 8,505 | aerocartwright.com |
| Matrice 350 RTK combo | 11,129 to 14,814 | surveyors.io, globaldronehq.com |
| Zenmuse L2 | 12,430 to 14,500 | rockrobotic.com, globaldronehq.com |
| M350 + L2 (two dealers) | 23,559 | surveyors.io |
| M350 + L2 + D-RTK 3 all-in | 37,609 to 40,843 | aerocartwright.com |
| Matrice 4E | 5,189 | globaldronehq.com |
| Mini 4 Pro | 759 | dronegearhq.com |
| Air 3S | 1,099 | dronegearhq.com |
| EVO Max 4T | 8,000 | dronegearhq.com |
| WingtraOne Gen II | 19,900 to 21,194 | e38surveysolutions.com, mysurveyingdirect.com |
| DJI Terra Standard | 1,850/yr, 5,280 perpetual | store.dji.com (via skyplanr.com) |
| DJI Terra Flagship | 3,700/yr, 10,580 perpetual | store.dji.com (via skyplanr.com) |
| DJI Terra Standard (dealer) | 1,680/yr | dronemapping.ai |
| Pix4Dmatic Analyst | 2,290/yr | pix4d pricing (via dronebundle.com) |
| Agisoft Metashape Pro / Standard | 3,499 / 179 one-time | agisoft.com online store |
| DroneDeploy | 4,188/yr | goodlisticle.com / surveyors.io |
| WebODM | 0 (self-hosted) | goodlisticle.com |

## Still open (not verified)
- [16] Deja View, [22] AquaFlow, [23] GeoVerse, [26] VI3, [27] ConsCa, [32] to [38] human
  reconstruction family: identities and abstracts verified; quantitative values not read (n/r in
  paper tables).
- [41] weighted traversability graph, [43] HCOA*, [44] SE(2) navmesh: values as reported in their
  abstracts only.
- [48] to [50] end-to-end pipelines: existence verified, numeric results not read.

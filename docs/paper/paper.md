# V3R-Rescue-Mapper: Streaming Drone Video to 3D Reconstruction, People Localization, and Height-Aware Rescue Routing

IEEE single-column format text. The paper continues the earlier capstone review of the drone
platform (airframe, power, flight control). This paper covers the pipeline after the video exists:
streaming acquisition, 3D reconstruction, people and object localization, and route planning over
the reconstructed scene. Figures are numbered in order; each figure note states its content and a
drawing prompt.

---

## Abstract

Disaster response teams need to know where people are and how to reach them. A drone can film an area quickly, and modern reconstruction methods can turn the video into a 3D scene, but most systems stop at one stage. This paper describes V3R-Rescue-Mapper, an open source pipeline that runs from end to end: it selects keyframes from drone video, detects people, animals, vehicles and boats with an open-vocabulary detector, reconstructs a 3D map with a looped transformer that keeps refining a shared state as new frames arrive, places each detection into that map, fuses repeated sightings into stable targets, and plans a route to a chosen target on a height-aware surface built from the map geometry. The route uses real heights, so walls block and ramps pass, and the planner refuses to output a route unless the map is metric or a scale reference is supplied. The pipeline runs on a laptop with an AMD GPU or on a CPU and can work offline. Against reported systems, the contribution is integration plus height-aware routing, not a new backbone. The paper gives the design, the mathematics, comparison tables with reported numbers (ATE, memory, speed, VRAM), our own measurements on a video-only sample, and a cost comparison in US dollars and BDT. Cells that are not measured are left blank on purpose.

Index Terms: drone, streaming reconstruction, 3D tracking, rescue routing, height-aware planning,
open source.

---

## 1. Introduction

Earthquakes, floods and slope failures change a landscape faster than static maps can follow. Ground
teams face unstable ground, blocked routes and victims that are hard to see. A drone can observe such
an area quickly, and one flight carries a large amount of useful information. Three capabilities
matter: building a 3D map of what was seen, recognising people and objects in that map, and turning
both into a route a responder can trust.

Each piece has advanced. Feed-forward and streaming reconstruction predict geometry from images
without per-scene optimisation [15] to [23]. Open-vocabulary detectors find named objects at run time
[12], [14]. Planning research computes paths over reconstructed scenes, including Gaussian scenes
[39] to [47]. Yet these pieces are usually separate systems. A recent flood pipeline segments and
localises targets from monocular depth, but states that the coordinates are relative and that
detailed path planning would need post-processing on the mesh [13]. This is the gap this work starts
from. The earlier review made a related point: navigation work often assumes the drone already knows
its position [1].

V3R-Rescue-Mapper connects those pieces. Its scope is a drone or a video of a disaster area, a 3D
map, rescue targets in that map, and a height-aware route to a target. It is not a new foundation
model and it does not train a detector. It uses released models and adds the missing connections: a
route built on the same map that holds the targets, a planning surface that uses real heights, and a
clear failure when metric scale is absent.

The contributions of this paper are:

1. An end-to-end description of the pipeline from video to route, with the data flow and stage map
   made explicit so it can be rebuilt, compared or extended.
2. A height-aware route surface built from per-cell map heights, with an explicit step rule that
   turns walls into barriers and keeps ramps passable, removing the flat-plane assumption common in
   2.5D planners [41], [42].
3. A metric-scale gate: the planner will not emit a route unless a metric frame or trusted scale
   exists, which answers the scale and drift problems documented for feed-forward models [20], [26],
   [27].
4. Comparison tables that separate reported numbers from our numbers, include the critical metrics
   (ATE, memory, VRAM, speed), and leave untested cells blank, plus a cost comparison with real
   prices in USD and BDT.
5. A glossary and a reference tracker that keep the evidence base maintainable.

Section 2 reviews related work and states the gap. Section 3 gives the methodology and figures.
Section 4 gives the comparison results, our measurements and the cost analysis. Section 5 discusses
novelty, limits and sustainability. Section 6 lists future work, Section 7 concludes, and a glossary
precedes the references.

---

## 2. Related Work and Research Gap

### 2.1 Streaming video to 3D

Early reconstruction optimised a scene per input, which is accurate but slow. Feed-forward models
predict geometry in one pass; streaming models update as frames arrive. Looping transformers sit
between: a small learned block is applied repeatedly, so compute can rise at inference time without
adding parameters [15], [16]. Memor shows that one shared memory can serve many tasks and scales with
model and data size [17]. Delta3R targets long streams with a frame-wise delta memory [18]. The
PLANING reconstruction framework couples explicit triangles (plane-like surfaces) with Gaussians for
streaming reconstruction [19], and MIRAGE targets the metric scale and drift that remain [20]. M3
adds a matching head for pose precision in Gaussian Splatting SLAM [21]. AquaFlow and GeoVerse show
the same family can move to other domains and to view synthesis [22], [23]. The high-speed
navigation work of [8] shows what sensor-rich flight can achieve and bounds how far a camera-only
route can be trusted.

For drones, On-the-Fly3R keeps a feed-forward 3R model accurate on large, weakly ordered UAV
streams, scaling to over 5,000 images [9]. A real-time UAV Gaussian splatting pipeline turns live
RTMP video into a scene with low latency and quality within 4 to 7 percent of offline references
[11]. Speed3R targets sparse feed-forward reconstruction at about 12.4 times faster on 1000-image
sequences for a small accuracy cost [6]. These works show that streaming UAV reconstruction is
practical; they do not also place people in a levelled metric map and plan a route.

Representations matter. Neural radiance fields and 3D Gaussian splatting give high-quality views and
now support planning [25], while meshes and point clouds are easier to measure and to plan over. Our
system keeps a point map for measurement and planning and a Gaussian surface for viewing, and can
also produce a mesh.

### 2.2 Detection of people and objects

Open-vocabulary detection lets a user name objects at run time. YOLO-World shows that a YOLO
detector can be open-vocabulary with a vision-language path and reparameterisation, fast enough for
real-time use [12]. SAFE-Net shows that aerial small-person detection is hard and that targeted
feature design helps: +10.9 percent mAP@0.5:0.95 over YOLOv8n with 33.8 percent fewer parameters on
a 6,122-image flood dataset [14]. A flood SAR pipeline fine-tunes RF-DETR-Seg-Medium and YOLO11l-seg
on a merged 5,021-image corpus, with RF-DETR at 67.2 percent mask mAP@50-95 (51.3 percent human) and
YOLO11l at 52.1 percent but 156 FPS [13]. These works define the detection frontier we build on; none
produces a levelled 3D route.

### 2.3 3D targets, people and tracks

Lifting a 2D detection into 3D needs depth and a camera model. The flood pipeline back-projects
pixels through predicted intrinsics and relative depth, then computes a per-instance centroid, extent
and distance [13]. Human reconstruction research goes further. ODHSR reconstructs humans and scenes
online with 3D Gaussians and handles out-of-distribution poses [29]. Human3R reads multi-person
SMPL-X bodies, scene geometry and camera poses in one feed-forward pass at about 15 FPS with about 8
GB VRAM, after one day of training on one GPU [30]. TagSplat, ShapeGaussian, HumanSplatHMR,
EasyRet3D, CoGS and surveys [32] to [38] address topology, template-free reconstruction, pose
refinement, multi-human uncalibrated views, human-object composition and the wider design space.
These works show how to represent people; they are not rescue routing systems and mostly assume
offline or high-end hardware. Template-free and pose-refinement methods [33], [34] matter when the
person is unknown or the pose must be improved; compositional and uncalibrated multi-human methods
[35], [38] matter for scenes with movable objects or without camera calibration; and the surveys
[36], [37] frame the design space.

### 2.4 Route planning over reconstructed scenes

Grid or graph search is cheap and exact but depends on a well-built map. Sampling-based planners
handle irregular geometry but do not guarantee shortest paths [45]. Recent work plans over Gaussian
scenes with a safe corridor and Bezier smoothing [39], uses occupancy plus a truncated unsigned
distance field with 3D A* and clearance-aware refinement [40], and uses weighted traversability
graphs for multi-level clouds [41]. Z-connected successors avoid floor aliasing [42]; hierarchical
semantic A* reduces search cost [43]; SE(2) navigation meshes add heading awareness [44]; terrain A*
adds slope [47]; risk-aware next-best-view planning adds safety constraints [46]. Missing from an
accessible pipeline is a height-aware route surface built from the same map that holds the targets,
with a clear correctness story and no flat-plane assumption.

### 2.5 Research gap

Reconstruction, detection and routing each have strong results, but they are often separate systems,
and several assume a clean scene. The gap is fourfold.

1. Scale and drift. Feed-forward reconstruction often lacks reliable metric scale and accumulates
   drift over long sequences [20], [26], [27]. A route in arbitrary units is not useful to a
   responder.
2. Height assumption. Many planners assume a plane or a single height layer [41], [42]. Disaster
   scenes have cliffs, rubble, ramps and multi-level structure; a flat assumption can route through
   a wall or refuse a passable ramp.
3. End-to-end rescue use. Some pipelines do 3D and detection together for SAR [13], [48], [49], and
   some do navigation over reconstructed maps [39], [45], but an open pipeline that maps, places
   targets and plans a height-aware route on one laptop is uncommon.
4. Honest comparison. Papers often report their own numbers on their own data. A table that
   separates reported values from our values, and names the missing cells, is more useful when
   training or fine-tuning large models is not affordable.

---

## 3. Methodology

The pipeline is a sequence of stages; each consumes the previous output. Numbers in brackets match
the reference tracker.

### 3.1 Overview and stage map

[IMAGE HERE: Figure 1, end-to-end pipeline. Prompt: left-to-right block diagram with seven numbered
stages: (1) video or stream, (2) keyframes, (3) detection, (4) reconstruction, (5) map and metric
frame, (6) 3D targets and fusion, (7) height-aware route planning. A dashed arrow from stage 5 back
to stage 7 labelled replan. Small insets for inputs (camera, optional IMU/GPS) and outputs (map,
targets, route). Flat monochrome, label every box.]

The stages are: (1) acquire video or a live stream; (2) select keyframes; (3) detect rescue objects;
(4) reconstruct 3D geometry; (5) build one map in a levelled frame and establish metric scale; (6)
lift detections into 3D and fuse tracks into targets; (7) build a height-aware planning surface and
plan a route. The map from stage 5 is shared by stages 6 and 7, so changing detection does not force
reconstruction and changing the planner does not force re-detection.

Inputs are video or stream plus optional IMU/GPS and a metric reference (pilot altitude or
telemetry). Outputs are the map, the target list with positions and confidence, and a route with
length and status. Each run logs the engine and its settings so results are reproducible.

### 3.2 Keyframe selection from a stream

[IMAGE HERE: Figure 2, keyframe selection. Prompt: timeline of frames with a sharpness or novelty
curve; keyframes as green ticks, others grey. Below, a queue diagram: incoming frames, buffer, and a
decision box labelled keep keyframe with counters. Flat style.]

A video or stream is read in order. One frame per second, or another chosen interval, is kept when it
is sharp enough and adds new information. For a file source, reading pauses when the queue is full.
For a live source, the oldest pending frames may be dropped when the backlog overflows, and the drop
count is logged. Using the same frames for detection and reconstruction means a target's pixels and
its 3D points come from the same view.

### 3.3 Detection

Each keyframe passes to an open-vocabulary detector with a user word list (person, animal, vehicle,
boat). The detector returns boxes and class scores. Detections whose class maps to a rescue category
are kept. YOLO-World allows the vocabulary to change without retraining [12]; SAFE-Net shows the
value of aerial-specific features [14]; the flood pipeline compares a transformer segmenter with a
fast YOLO [13].

[IMAGE HERE: Figure 3, detection stage. Prompt: left, an aerial frame with coloured boxes around
people, a vehicle and a boat, each labelled with class and confidence. Right, text prompts feeding a
detector icon that produces boxes, with a threshold gate. Flat style.]

Detection is kept separate from reconstruction: the detector works on 2D, the reconstructor on
geometry, and they are joined by lifting in stage 6. Either side can therefore be swapped.

### 3.4 Reconstruction: the looped transformer as a multi-view solver

The reconstruction stage takes keyframes with poses and returns consistent 3D points, confidence and
per-frame cameras. The default engine is Solv3R [15], a looped transformer that learns to continue
solving multi-view geometry from its current state.

Why a loop helps. Most feed-forward models predict everything in one pass, or update a recurrent
state as frames arrive, which makes it hard to add a view or keep improving an old one. Solv3R learns
an update operator that does not depend on how many times it has been applied. New views and
previously refined views can therefore be updated together or selectively, and solved views can be
cached as key-value context instead of recomputed. Deja View applies the same idea with a looped
block whose repetition count K is an inference-time compute knob [16]; Memor uses a shared memory
read out by task queries [17]; Delta3R uses a frame-wise delta memory for streaming [18].

The loop, formalised. Let the state at iteration k be per-view features and a geometry estimate, and
let F_i be the features of view i. One update produces the next state with a shared weight tensor W:

  S_(k+1) = U(S_k, {F_i}; W)                                  (1)

where U is the learned update operator and W is shared across all k. Because U is iteration
independent, the number of iterations is a compute choice, and the solver can stop when the state
stabilises. The stopping criterion used by the paper is:

  stop when || S_(k+1) - S_k || / (||S_k|| + eps) < gamma     (2)

with gamma = 0.02 and a maximum of 64 calls. Cached keys and values (a KV cache) let solved views be
reused without recomputation. The exact internal form of U is given in [15, Section 3].

Outputs and engine swap. The model returns per-frame points, a confidence or mask, and
camera-to-world matrices. With depth and intrinsics available, the pipeline can also build a Gaussian
surface for viewing. The stage is swappable: the pipeline expects a common output contract (points,
confidence, cameras, optionally depth and intrinsics), so Deja View [16], Memor [17] or Delta3R [18]
can be selected without changing downstream stages.

[IMAGE HERE: Figure 4, reconstruction loop and engine swap. Prompt: left, a loop diagram with a box
named shared update operator U and a return arrow labelled same weights every iteration, view icons
entering from above, a state box, and a small KV cache feeding back. Right, a row of four engine
boxes (Solv3R, Deja View, Memor, Delta3R) feeding one map box labelled swappable stage. Flat
monochrome.]

Depth to Gaussians (optional). For each valid pixel, unproject depth with the camera parameters to a
3D point, estimate a normal from neighbouring depth, and place a Gaussian with mean at the point,
scale along the normal and opacity from confidence. This is a rendering representation and does not
change the map used for planning.

### 3.5 Map building, leveling and metric scale

Windows are chained: each new window shares frames with the previous one, so the same pixels give
two estimates. A similarity transform Sim(3), built from rotation R, translation t and one scale s,
aligns the new window to the map:

  p_map = s R p + t                                          (3)

A poor fit is rejected and counted. The first window defines the frame. A leveling step chooses an up
direction and an origin so the map has a stable Z-up frame. Related chaining and fusion methods
appear in [3], [5], [7].

[IMAGE HERE: Figure 5, map chaining and leveling. Prompt: left, overlapping window boxes in sequence
with a curved arrow labelled align new window to map, and one rejected window marked with a cross.
Right, a 3D scene with a ground plane, an axis triad X/Y/Z and a marked origin. Simple diagram.]

Metric scale is a gate, not an assumption. The map is in metres only with a metric reference (pilot
altitude or telemetry); otherwise coordinates are relative. This is the problem MIRAGE [20], ConsCa
[27] and VI3 [26] target. The planner checks for metric scale and reports a clear reason when it is
missing. If a user supplies a trusted scale factor without telemetry, a scale option may be used;
the default is to refuse rather than guess.

### 3.6 3D targets and fusion

[IMAGE HERE: Figure 6, target lifting and fusion. Prompt: left, a frame with a box around a person, a
3D point cloud fragment inside the box, a dot marked median 3D point, and a bracket labelled extent.
Right, three 2D observations of the same object at different times converging on one 3D marker with a
merge icon. Flat style.]

A detection box is lifted into 3D using the reliable points inside that box in the reconstructed
frame. The result is a robust median point plus a size estimated from the box edges. With P_i the
back-projected point set of detection i:

  gamma_i = (1 / |P_i|) * sum(p in P_i) p                    (4)
  delta_i = max(P_i) - min(P_i)                              (5)
  rho_i   = || gamma_i ||_2                                  (6)

where gamma_i is the centroid, delta_i the axis-aligned extent and rho_i the camera-relative
distance [13]. Coordinates share the map scale, so they are used for ordering when no metric
reference exists. Repeated sightings merge into one target with a distance threshold and, for things
that move, a time-aware rule; two same-class boxes in one frame are two objects, so nearby people are
not merged. Each target carries a category, confidence, position, extent and sighting count.

### 3.7 Height-aware route planning surface

This stage makes the route height independent. Instead of fitting a ground plane, the planner builds
a grid over the map and records, per cell, the real heights of the points in it.

Cell statistics. For cell c with point set P_c, the planner keeps a count, a median height h_c, a
spread (a high quantile minus a low quantile) and the minimum and maximum.

Connectivity with height. Neighbours are connected only when the height change is within a step
limit:

  | h_a - h_b | <= s_max                                      (7)

If the difference is larger, the cells are separated by a barrier, such as a wall or a cliff. This
rule is what makes the route height aware: the map's own heights decide, not a fitted plane.

Blocking and cost. A cell is blocked when it has too few points or looks like a standing object (a
high cluster above the local surface). The planner may add a cost penalty near height changes or
sparse coverage so the route prefers robust ground.

Route network search. A* starts at the start cell and stops at the goal cell. A move cost is the
distance between cell centres (times the square root of 2 on diagonals) plus penalties. The heuristic
is admissible, for example straight-line distance. With g(n) the cost from start to cell n, h(n) the
heuristic, and f(n) = g(n) + h(n), A* expands the open cell with the lowest f. The path is rebuilt
from the goal back to the start when the goal is dequeued. Rule (7) defines the graph edges: cells
not connected by (7) cannot share a path. When no path exists the planner reports no route and does
not fall back to a straight line.

[IMAGE HERE: Figure 7, height-aware grid and route. Prompt: left, top-down grid with green walkable
cells, red blocked cells for a wall or rubble, and yellow cells for high uncertainty; a dashed line
shows a cliff edge and a solid curved line shows a route around it. Right, a side view with the route
height profile rising on a ramp and stopping at a wall, and small vertical ticks for grid heights.
Two-panel flat style.]

Why not a plane. A plane fit would turn a wall into a slanted floor and could produce a route through
it. The height-aware grid keeps per-cell heights and refuses large steps, so walls stay barriers and
ramps stay passable within the step limit. This is also the motivation for a full traversability
graph or true 3D A* later [41].

### 3.8 Route output and refinement

The route is a list of points with real heights, a total length and a status (found, or not found
with a reason). It can be drawn on the 2D map and the 3D view. A later refinement could smooth the
polyline while keeping obstacle clearance, as in [39] and [40]; the first version emits the A* path
directly so results are reproducible.

[IMAGE HERE: Figure 8, route output. Prompt: left, a 2D map with a route line from a start marker to
a target marker, distance labels and step ticks. Right, a 3D view with the same route as a thick
line over a point cloud, height encoded by line height, plus a small legend. Flat style.]

### 3.9 Engine and detector swappability

The reconstruction engine is selectable and the detector is swappable because the pipeline uses a
common output contract. Current options are Solv3R (default) [15], Deja View [16], Memor [17] and
Delta3R [18] for reconstruction, and YOLO-World [12] for detection, with SAFE-Net-style aerial
fixes [14] as a future detector. This modularity is why Section 4 can compare engines without
changing the map or the planner.

[IMAGE HERE: Figure 9, plug-in structure. Prompt: layered diagram with input video at the top; a
middle row of reconstruction engine boxes labelled select one feeding a map and targets box; below, a
detector box (select one) and a route planner box feeding an output box (map, targets, route). Show
swap arrows on the engine and detector rows. Flat technical style.]

### 3.10 Complexity, determinism and reproducibility

A* on N cells is exponential in the worst case but practical with an admissible heuristic on open
maps. Grid building is linear in the number of points plus per-cell statistics. The route step is
deterministic for the same map and settings: neighbour order and tie-breaking are fixed and no
randomness is used. Reconstruction may differ across hardware, so engine and settings are logged with
each run.

[IMAGE HERE: Figure 10, complexity and reproducibility. Prompt: left, a qualitative curve of
expanded cells against map size labelled schematic. Right, a flow of same inputs to same route with a
small settings and log box. Flat style.]

---

## 4. Results

This section separates numbers reported by other papers from numbers we measured. We did not re-run
every engine and we did not train or fine-tune models. Cells with no available value are marked n/r
(not reported) or n/m (not measured). The goals are to compare end-to-end systems, to compare engines
and detectors, to compare routing approaches, to report our own measurements, and to compare costs.

### 4.1 End-to-end systems

Table 1 compares systems across the whole workflow: video in, 3D map, rescue targets in the map, and
a route. Only systems that map, detect and localise people or objects are listed.

TABLE I. End-to-end systems with mapping, people or object localisation, and routing.

| System | Input | 3D map | Metric scale | Targets in 3D | Route on 3D | Open source | VRAM (reported) | Accuracy / error (reported) | Speed (reported) |
|---|---|---|---|---|---|---|---|---|---|
| V3R-Rescue-Mapper (this work) | video / stream | points, mesh, Gaussians | yes with metric reference | yes (open vocabulary) | yes, height-aware | yes | n/m | ATE n/a (no ground truth) | 1.2 to 2.7 s per window mean, 1.5 to 5.3 s p95 on sample; 95 ms/frame engine [15] |
| Flood SAR pipeline [13] | RGB frames | labelled cloud, mesh | no (relative, pseudo-metric) | yes (4 classes) | no (post-processing only) | n/r | n/r | RF-DETR-Seg-Medium 67.2 mAP@50-95, human 51.3; YOLO11l-seg 52.1, human 21.1 | RF-DETR 121.4 ms/frame; YOLO11l 6.4 ms/frame (156 FPS) |
| Real-time VIO orthomosaic [48] | video, IMU, GNSS | orthomosaic, surface | GNSS/IMU | segmentation, not 3D targets | no | n/r | n/r | n/r | claims partial embedded |
| UAV-cloud IR SAR [49] | IR video | 2D detections (5 stage) | n/r | yes | n/r | n/r | n/r | n/r | n/r |
| UAV cluster SAR [50] | multi-UAV video | detection | n/r | yes | cluster flight paths | n/r | n/r | n/r | n/r |
| Human3R [30] | monocular video | SMPL-X people + scene + poses | as reported | people meshes | no | yes | 8 GB | WA-MPJPE 112.2 (EMDB-2) | 15 FPS |
| On-the-Fly3R [9] | UAV image stream | points | relative | no | no | yes | n/r | scales to 5,000+ images, square km scenes | training-free |

Read the table as a coverage map. Of the listed systems, only this work combines a 3D map, 3D
targets and a height-aware route in one open pipeline, and it refuses to plan without a metric
frame. Human3R and On-the-Fly3R are background context (people representation and large-area UAV
reconstruction), not end-to-end rescue systems.

### 4.2 Reconstruction engines

Table 2 compares reconstruction engines. Where a metric is not published it is n/r.

TABLE II. Reconstruction engines and reported efficiency and accuracy.

| Engine | Streaming | Parameters | Time | Memory | Camera pose ATE (Sintel / TUM-dyn / ScanNet) | Depth AbsRel (Bonn / KITTI) | Chamfer, NC (7-Scenes / NRGBD) | Notes |
|---|---|---|---|---|---|---|---|---|
| Solv3R [15] | yes | 117 M | 95 ms/frame | 5.0 GB | 0.157 / 0.015 / 0.077 | 0.064 / 0.078 | 0.018, 0.591 / 0.018, 0.640 | 1.38 GiB for 128 views vs 13.98 GiB for VGGT; map cache 2.86 MB/view; reloc 3.58 cm / 0.95 deg at 51 ms, recall 72.8 percent (indoor) and 63.5 cm / 0.74 deg, recall 24.9 percent (outdoor) |
| Deja View [16] | yes (K) | n/r | n/r | n/r | n/r | n/r | n/r | looped block, K as compute knob |
| PLANING [19] | yes | n/r | 2.1 min per ScanNetV2 scene | n/r | n/r | n/r | Chamfer-L2 18.52 percent better than PGSR; PSNR +1.31 dB over ARTDECO | >5x faster than offline 2DGS |
| MIRAGE [20] | yes (LiDAR-IMU) | n/r | n/r | n/r | beats COLMAP on Oxford Spires, M2DGR, INS (values n/r) | n/r | n/r | metric benchmark: 10 seq, 71,536 frames, 59.6 min, 1.15 km |
| Memor [17] | offline and online | 6 B | n/r | n/r | matches or beats SfM on up to 2,048 views without bundle adjustment | n/r | n/r | task decoders; shared memory |
| Delta3R [18] | yes | n/r | n/r | about 40 percent lower module peak memory than token-wise KDA | +2.6 AUC@30 over strongest competitor | +9.7 depth accuracy points | +4.6 point-cloud F-Score points | 119 scenes, 16 datasets (SpatialBench Dense) |
| M3 [21] | SLAM | n/r | n/r | n/r | 64.3 percent lower ATE RMSE than VGGT-SLAM 2.0 | n/r | +2.11 dB PSNR over ARTDECO (ScanNet++) | matching head |

Solv3R is the default because it is integrated, supports incremental use, and fits the pipeline.
This is a fit argument, not a claim of universal best accuracy. Delta3R's reported memory and
long-stream results [18] make it a future candidate for very long streams or tight memory. MIRAGE
[20] is the reference for metric anchoring when extra sensors exist.

### 4.3 Detection systems

TABLE III. Detection and segmentation systems with reported numbers.

| Method | Open vocabulary | Speed | Accuracy (as reported) | Notes |
|---|---|---|---|---|
| YOLO-World-S [12] | yes | 74.1 FPS | 26.2 AP (LVIS minival, V100) | small |
| YOLO-World-M [12] | yes | 58.1 FPS | 31.0 AP | balanced |
| YOLO-World-L [12] | yes | 52.0 FPS | 35.0 AP (35.4 with CC-250K) | more accurate |
| YOLO-World-XL [12] | yes | n/r | 36.6 AP, 74 M | heavy |
| RF-DETR-Seg-Medium [13] | yes (seg) | 121.4 ms (8 FPS) | 67.2 mAP@50-95, human 51.3 | 35.7 M params |
| YOLO11l-seg [13] | yes (seg) | 6.4 ms (156 FPS) | 52.1 mAP@50-95, human 21.1 | 27.6 M params |
| YOLOv8l-seg [13] | yes (seg) | about 28 FPS | 53.9 mAP@50-95, human 25.3 | n/r |
| SAFE-Net [14] | yes (det) | n/r | +10.9 percent mAP@0.5:0.95 over YOLOv8n with 33.8 percent fewer parameters | aerial persons, 6,122 images |
| Grounding DINO / GLIP [14] | yes | slower | n/r | heavier alternatives |

YOLO-World is not claimed as the most accurate detector. It is a practical field choice: fast, with
a changeable vocabulary and ONNX export. Aerial accuracy at altitude must be measured; that is the
open aerial-detector item in the project TODO list.

### 4.4 Route planning approaches

TABLE IV. Route planning approaches and reported numbers.

| Approach | Map assumption | Height aware | Shortest path guarantee | Refinement | Reported numbers | Status |
|---|---|---|---|---|---|---|
| Flat 2.5D A* | plane / single layer | no | yes on grid | no | n/r | baseline |
| Height-aware grid A* (this work) | per-cell heights | yes, rule (7) | yes on grid | optional penalties | n/m | implemented |
| Weighted traversability graph [41] | multi-level cloud | yes | yes on graph | n/r | >70 percent memory reduction, about 2x faster retrieval, 100 percent success in tested multi-level scenes | future |
| 3D A* + clearance smoothing [40] | occupancy + TUDF | yes | initial path then optimise | yes | n/r | future |
| Safe corridor + Bezier [39] | Gaussian map | inherits map | corridor then smooth | yes | >2 Hz replan, about 25 Hz pose, 126 hardware flights | reference |
| Z-connected weighted A* [42] | 3D graph | yes | yes | n/r | n/r | design reference |
| RRT [45] | point cloud / occupancy | depends | no | depends | n/r | gap check option |
| Semantic hierarchy A* [43] | scene graph | depends | yes | n/r | 25 percent fewer expanded nodes, 16 percent less compute (uHumans2) | future |
| SE(2) navigation mesh [44] | yaw-layered graph | yes | yes | string pulling | >50 percent more traversable area, 6.2 percent shorter paths, final cost 87 percent of initial | future |
| Terrain A* with slope [47] | DEM grid | yes (slope) | yes on grid | n/r | n/r | future |

The key property is explicit: a step is allowed only when the height change is within the step limit
(7). That is the difference between a route over a wall and a route around it.

### 4.5 Critical reported metrics on standard datasets

Table V gathers the quoted numbers that matter when choosing an engine or a detector.

TABLE V. Critical reported metrics.

| Method | Dataset | Metric | Value |
|---|---|---|---|
| Solv3R [15] | Sintel | Camera pose ATE | 0.157 |
| Solv3R [15] | TUM-dyn | Camera pose ATE | 0.015 |
| Solv3R [15] | ScanNet | Camera pose ATE | 0.077 |
| Solv3R [15] | 7-Scenes | Chamfer / normal consistency | 0.018 / 0.591 |
| Solv3R [15] | NRGBD | Chamfer / normal consistency | 0.018 / 0.640 |
| Solv3R [15] | 7-Scenes | Relocalisation median error (indoor) | 3.58 cm / 0.95 deg, recall 72.8 percent at 51 ms |
| Solv3R [15] | Cambridge | Relocalisation median error (outdoor) | 63.5 cm / 0.74 deg, recall 24.9 percent |
| Solv3R [15] | 128 views | Peak memory | 1.38 GiB (VGGT 13.98 GiB) |
| Solv3R [15] | streaming | Time / memory per frame | 95 ms / 5.0 GB |
| Delta3R [18] | SpatialBench Dense (119 scenes) | AUC@30, depth, F-Score | +2.6, +9.7, +4.6 percentage points over strongest competitor |
| PLANING [19] | 6 datasets | Chamfer-L2, PSNR | 18.52 percent better than PGSR, +1.31 dB over ARTDECO |
| PLANING [19] | ScanNetV2 | Time per scene | 2.1 min, over 5x faster than offline 2DGS |
| MIRAGE [20] | Oxford Spires, M2DGR, INS | Trajectory accuracy vs COLMAP | beats COLMAP (values n/r in abstract) |
| MIRAGE [20] | new benchmark | Size | 10 sequences, 71,536 frames, 59.6 min, 1.15 km |
| Human3R [30] | EMDB-2 | WA-MPJPE | 112.2 (WHAM 135.6) |
| Human3R [30] | video | Speed / memory | 15 FPS / 8 GB |
| M3 [21] | ScanNet++ | ATE RMSE vs VGGT-SLAM 2.0 | 64.3 percent lower |
| M3 [21] | ScanNet++ | PSNR vs ARTDECO | +2.11 dB |
| YOLO-World-S [12] | LVIS minival | AP / FPS | 26.2 AP / 74.1 FPS |
| YOLO-World-L [12] | LVIS minival | AP / FPS | 35.0 AP / 52.0 FPS |
| RF-DETR-Seg-Medium [13] | merged 5,021 images | mAP@50-95 / latency | 67.2 / 121.4 ms |
| YOLO11l-seg [13] | merged 5,021 images | mAP@50-95 / latency | 52.1 / 6.4 ms |
| SAFE-Net [14] | UAV-SURV, 6,122 images | Gain over YOLOv8n | +10.9 percent mAP@0.5:0.95, 33.8 percent fewer parameters |
| Splat-Nav [39] | hardware flights | Replan / pose rate | >2 Hz / about 25 Hz, 126 flights |
| HCOA* [43] | uHumans2 | Search cost | 25 percent fewer nodes, 16 percent less time |
| SE(2) navmesh [44] | streaming point clouds | Area and path | >50 percent more traversable area, 6.2 percent shorter paths |

### 4.6 Our measurements

Table VI summarises our own runs on an ordinary video with no ground truth (`sample.mp4`, 38
frames). Because there is no ground truth and no metric reference, these runs give time and counts,
not ATE or metric error. The full table is kept in `output/results/measured_results.md`.

Hardware: AMD Radeon RX 5700 XT, DirectML backend; AMD Ryzen 5 5600 (6 cores); Windows 11. Engine:
Solv3R-S4; detector: YOLO-World.

TABLE VI. Our measured runs (video-only sample, relative units).

| Run | Frames | Keyframes | Windows | Detections | Targets | Window time mean / p95 (ms) |
|---|---|---|---|---|---|---|
| 180219 | 38 | 38 | 6 | 55 | 29 | 1946 / 4796 |
| 191031 | 38 | 38 | 3 | 55 | 24 | 2531 / 4700 |
| 194342 | 38 | 38 | 4 | 55 | 27 | 1234 / 1512 |
| 211605 | 38 | 38 | 4 | 55 | 27 | 2675 / 5337 |

TABLE VII. Engine self-test on 8 frames.

| Backend | Load (ms) | First window (ms) | Second window (ms) |
|---|---|---|---|
| Solv3R, DirectML (GPU) | 6961 | 19746 | 15480 |
| Solv3R, CPU | 6769 | 18670 | 16696 |

Measured notes. The window time is the 3D engine time per window. Load time is one-off. Peak GPU
VRAM was not instrumented in these runs and is left blank; the memory figure for Solv3R in Table II
is from the Solv3R paper on its own hardware. ATE, relative error and Chamfer are not reported for
these runs because the sample has no ground truth. The runs are in relative units, which is exactly
why the planner gates on metric scale.

### 4.7 Cost and equipment comparison

Prices are dealer or store listings from late 2026, in US dollars, converted at 1 USD = 120 BDT
(approximate). The drone itself is kept in the table because the comparison is about the whole
workflow; software and processing are shown separately.

TABLE VIII. Equipment and software cost (USD and BDT at 120 BDT/USD).

| Item | USD | BDT (approx.) |
|---|---|---|
| DJI Mavic 3 Enterprise (discontinued, dealer stock) | 3,570 to 4,599 | 428,400 to 551,880 |
| DJI Mavic 3 Enterprise RTK kit (drone, RTK, 3 batteries) | 5,227 | 627,240 |
| DJI Mavic 3 Enterprise kit with software (all-in) | 5,806 to 8,505 | 696,720 to 1,020,600 |
| DJI Matrice 350 RTK combo | 11,129 to 14,814 | 1,335,480 to 1,777,680 |
| DJI Zenmuse L2 LiDAR payload | 12,430 to 14,500 | 1,491,600 to 1,740,000 |
| DJI Matrice 350 + Zenmuse L2 hardware (two dealers) | 23,559 | 2,827,080 |
| LiDAR stack all-in (M350, L2, D-RTK 3, batteries, case, training) | 37,609 to 40,843 | 4,513,080 to 4,901,160 |
| DJI Matrice 4E (replacement for M3E) | 5,189 | 622,680 |
| DJI Mini 4 Pro (budget mapper) | 759 | 91,080 |
| DJI Air 3S (budget mapper) | 1,099 | 131,880 |
| Autel EVO Max 4T with RTK | 8,000 | 960,000 |
| WingtraOne Gen II base kit | 19,900 to 21,194 | 2,388,000 to 2,543,280 |
| DJI Terra Standard (annual / perpetual) | 1,850 / 5,280 | 222,000 / 633,600 |
| DJI Terra Flagship (annual / perpetual) | 3,700 / 10,580 | 444,000 / 1,269,600 |
| DJI Terra Standard (dealer, annual) | 1,680 | 201,600 |
| Pix4Dmatic Analyst (annual) | 2,290 | 274,800 |
| Agisoft Metashape Professional (one-time) | 3,499 | 419,880 |
| Agisoft Metashape Standard (one-time) | 179 | 21,480 |
| DroneDeploy (annual) | 4,188 | 502,560 |
| WebODM (self-hosted) | 0 | 0 |
| This work: software, open source | 0 | 0 |

TABLE IX. Workflow cost for the same task (processing software plus the sensors it needs).

| Workflow | Drone / sensor | Software (year 1) | Typical processing hardware |
|---|---|---|---|
| Commercial LiDAR survey | Matrice 350 RTK + Zenmuse L2 + base, 37,609 to 40,843 USD (4.5 to 4.9 M BDT) | DJI Terra Standard 1,850 USD/yr (222,000 BDT) | Windows PC, NVIDIA card |
| Camera survey, commercial software | Mavic 3 Enterprise 3,570 to 5,227 USD (428,400 to 627,240 BDT) | DJI Terra Standard 1,850 USD/yr or Metashape Pro 3,499 once | Windows PC, NVIDIA card |
| Camera, open source (this work) | any camera drone, e.g. Air 3S 1,099 USD (131,880 BDT) | 0 USD (WebODM or this pipeline) | laptop, AMD or CPU |

Read the tables as structure, not a claim of equal quality. LiDAR may be more accurate in some
conditions and commercial software brings convenience; the open source camera pipeline lowers the
equipment and software barrier and adds a height-aware route. The LiDAR stack is roughly 4.8 times
the cost of the camera stack in one dealer comparison (37,609 to 40,843 USD versus 5,806 to 8,505
USD).

---

## 5. Discussion

### 5.1 Novelty and its limits

The reconstruction models [15] to [23], the detector [12], [14], and the planning primitives [39] to
[47] are existing work. The contribution is the combination and the height-aware surface: the route
is built from the same map that holds the targets, uses real heights, and fails without a metric
frame. That is a practical contribution for a field tool, not a new algorithm. We also add an
honest comparison structure (Tables I to IX) that separates reported from measured values and leaves
untested cells blank.

### 5.2 Why not train or fine-tune a large model

Training or fine-tuning a large reconstruction or grounding model needs substantial GPU time and
money and reduces reproducibility. The goal is a usable pipeline on ordinary hardware, so it uses
released models and treats the engine as swappable. For reference, Solv3R reports one week of
training on eight H100 GPUs, and Human3R reports one day on one 48 GB GPU. This is why several
engine rows are options or references rather than tested here. Fine-tuning remains future work if a
specific failure mode, such as aerial detection at altitude, must be fixed.

### 5.3 Sustainability, cost and social impact

Running on a laptop or a single GPU reduces energy and cost versus a large cluster; open source
software reduces licensing cost; offline use supports low-connectivity settings. The system is
decision support, not an autonomous decision maker: a human should interpret the map and the route.
The height-aware planner reduces the chance of a route through a wall but does not replace scene
understanding. These points connect to disaster response goals: faster location of people, safer
responder routes, and less time in dangerous areas.

---

## 6. Future Work

1. Run the remaining engines (Deja View [16], Memor [17], Delta3R [18]) and fill Table II with
   measured values.
2. Move from the height-aware grid to a traversability graph or true 3D A* [41], [42] for overhangs
   and multi-level structures.
3. Add clearance-aware refinement or a safe corridor [39], [40].
4. Use semantic classes to block by type, and hierarchical semantic A* later [43].
5. Add slope cost [47] and heading-aware planning [44].
6. Explore IMU-only or window-level scale recovery [26], [27], and LiDAR-anchored routing as in
   MIRAGE [20] when sensors exist.
7. Build large-area UAV work on [9] and use disaster 3D benchmarks such as [10] for evaluation.
8. Add a sampling-based connectivity check [45] to separate no route from map too incomplete.
9. Add risk-aware planning [46] as a safety layer.
10. Improve people representation with the human reconstruction work [29], [30], [32] to [38] and
    aerial detection with SAFE-Net-style fixes [14] or fine-tuning, with careful evaluation.
11. Domain adaptation for new sensing regimes as in [22], [23].

---

## 7. Conclusion

This paper described V3R-Rescue-Mapper, an open pipeline that turns drone video into a 3D map,
places rescue targets in that map, and plans a height-aware 3D route to a chosen target.
Reconstruction uses a looped transformer that keeps refining a shared state; routing uses per-cell
heights with an explicit step rule, so walls block and ramps pass; and the planner refuses to emit a
route without a metric frame or trusted scale. The system targets ordinary hardware and offline use.
The comparison tables separate reported values from our own, include the critical metrics (ATE,
memory, VRAM, speed) with their sources, and leave untested cells blank. Next steps are to run the
remaining engines, move to a traversability graph or true 3D search, add clearance-aware refinement,
and validate against disaster 3D benchmarks and commercial workflows.

---

## 8. Glossary

Grouped by purpose. Short forms are defined here and used consistently in the text.

### 8.1 Datasets, benchmarks and evaluation sets
- 3DAeroRelief: a 3D UAV benchmark dataset for post-disaster assessment [10].
- UAV-SURV: a UAV flood survivor detection dataset used by SAFE-Net [14].
- EMDB-1 / EMDB-2: human motion evaluation sets used by Human3R (local mesh / global motion) [30].
- NeuMan / HOSNeRF: human-scene datasets used by ODHSR and CoGS [29], [38].
- ScanNet / ScanNet++: indoor scene datasets used by M3 and related work [21].
- DL3DV / Mip-NeRF360: novel-view synthesis datasets used by GeoVerse [23].
- SpatialBench Dense: a dense reconstruction benchmark suite used by Delta3R [18].
- uHumans2: a navigation environment used by HCOA* [43].
- LVIS minival: a long-tail detection benchmark used for YOLO-World numbers [12].
- Oxford Spires / M2DGR / INS: datasets used in MIRAGE's evaluation [20].
- Sintel / TUM-dyn / 7-Scenes / NRGBD / Bonn / KITTI / Cambridge: standard pose, depth and
  reconstruction evaluation datasets used by Solv3R [15].

### 8.2 Models, methods and systems
- A*: A-star search, a best-first graph search using an admissible heuristic.
- ASA: A*-String-Pulling-A*, a hierarchical path smoothing method [44].
- AVAR: average-value-at-risk, a risk measure used in risk-aware planning [46].
- CUT3R: a 4D online reconstruction model that Human3R builds on [30].
- DROID-SLAM: a learned deep visual SLAM method [2].
- DPVO: a dense visual odometry method evaluated by Kumar et al. [4].
- DUSt3R / MASt3R: feed-forward point-match and registration models used in SLAM comparisons
  [3], [4], [5].
- GLIP / Grounding DINO: open-vocabulary detectors used as heavier alternatives [12].
- GS / 3DGS: 3D Gaussian Splatting, a real-time radiance field representation [25].
- HCOA*: hierarchical class-ordered A* [43].
- Human3R: a unified feed-forward online 4D human-scene reconstruction model [30].
- MAP: the reconstructed world frame in which points and targets live.
- MIRAGE: metric feed-forward reconstruction with LiDAR-IMU anchoring [20].
- ODHSR: online dense 3D human and scene reconstruction from monocular video [29].
- PLANING: a triangle-Gaussian streaming reconstruction framework [19]. It is a reconstruction
  method; the route component in this work is called the route planner, a different thing.
- RF-DETR: a detection transformer segmentation model used in the flood pipeline [13].
- Sim(3): similarity transform: rotation, translation and uniform scale.
- Solv3R: a 3D looped transformer as a multi-view solver [15].
- TUDF: truncated unsigned distance field, used in planning-oriented completion [40].
- YOLO-World: an open-vocabulary YOLO detector [12].
- Z-connected: graph neighbours that connect points at different heights to avoid floor aliasing [42].
- SAM: the segment anything model mentioned as a helper in the flood pipeline [13].

### 8.3 Math functions, algorithms and quantities
- AP / mAP / mAP@50 / mAP@50-95: average precision and mean average precision at an IoU threshold
  or range.
- AUC@30: area under the accuracy curve at a 30 degree threshold [18].
- Chamfer-L2: a symmetric point-set distance used for mesh quality [19].
- Delta Attention: a memory update rule that writes with content-adaptive strength [18].
- F1 / Precision / Recall: classification and segmentation metrics.
- FPS / latency: frames per second and per-image time; FPS = 1000 / latency in ms.
- KV cache: cached keys and values so solved views need not be recomputed [15].
- MPJPE / PA-MPJPE / PVE / WA-MPJPE / W-MPJPE / RTE: human pose and motion error measures used by
  Human3R [30].
- PnP / RANSAC: perspective-n-point pose estimation and robust random sample consensus.
- PSNR / dB: peak signal-to-noise ratio and decibels.
- RMSE / ATE: root mean squared error and absolute trajectory error [21].
- s_max: the maximum allowed height change per step in the route (Eq. 7).
- TSDF: truncated signed distance function, used for fusion and meshing [25].
- gamma / eps: the stopping threshold (0.02) and a small constant (Eq. 2).
- S_k: the solver state at iteration k; U: the shared update operator; W: its weights (Eq. 1).
- R, t, s: rotation, translation and scale of a Sim(3) alignment (Eq. 3).
- gamma_i / delta_i / rho_i: per-instance centroid, extent and distance (Eqs. 4 to 6).
- g(n), h(n), f(n): A* cost so far, admissible heuristic and total estimate (Section 3.7).
- IoU: intersection over union, the overlap measure used by AP and mAP.

### 8.4 Hardware, compute and deployment
- AMD GPU / DirectML: the accelerator and runtime path on Windows.
- CPU-only: inference without a GPU.
- Jetson Nano / Orin: embedded computer classes evaluated in [4].
- RTX 4090 / 48 GB GPU: reference hardware for the reported Human3R figures [30].
- H100: GPU class used for the reported Solv3R training [15].
- V100: the GPU used for the YOLO-World LVIS numbers [12].
- RTMP / WebSocket: streaming transport used by a real-time UAV Gaussian pipeline [11].
- ONNX: a model format for runtime efficiency.
- Cloud vs on-device: where inference runs, relevant to [49] and offline use.
- VRAM: video RAM, GPU memory in GB (reported per method where published).

### 8.5 Application and domain terms
- SAR: search and rescue.
- UAV / drone: unmanned aerial vehicle (platform detail is the earlier paper's focus).
- SfM / MVS: structure-from-motion and multi-view stereo [10].
- Orthomosaic: a stitched, georeferenced image mosaic [48].
- Point cloud / mesh / Gaussian surface: 3D representations kept by the pipeline.
- Triage / priority: ordering targets by risk or proximity [13].
- Loop closure: recognising a previously visited place to correct drift [9].
- Keyframe: a selected frame used for detection or reconstruction (Section 3.2).
- n/r and n/m: not reported in the cited paper and not measured in this work.

---

## 9. References

[1] S. Rezwan and W. Choi, "Artificial intelligence approaches for UAV navigation: Recent advances and future challenges," IEEE Access, vol. 10, pp. 26320-26339, 2022, doi: 10.1109/ACCESS.2022.3157626.

[2] T. D. Teed and J. Deng, "DROID-SLAM: Deep visual SLAM for monocular, stereo, and RGB-D cameras," in Advances in Neural Information Processing Systems (NeurIPS), vol. 34, pp. 16558-16569, 2021, arXiv:2108.10869.

[3] Y. Zhang, Y. Tao, F. Dellaert, and M. Fallon, "SCARF-SLAM: Scale-consistent reconstruction with feed-forward models and classical visual SLAM," 2026, arXiv:2606.00307.

[4] P. Kumar, A. Deepak, and S. Kumar, "Robust visual SLAM for UAV navigation in GPS-denied and degraded environments: A multi-paradigm evaluation and deployment study," 2026, arXiv:2605.03678.

[5] W. Ren, X. Tan, and K. Han, "MASt3R-Fusion: Integrating feed-forward visual model with IMU, GNSS for high-functionality SLAM," 2025, arXiv:2509.20757.

[6] W. Ren, X. Tan, and K. Han, "Speed3R: Sparse feed-forward 3D reconstruction models," 2026, arXiv:2603.08055.

[7] N. Keetha et al., "MapAnything: Universal feed-forward metric 3D reconstruction," 2025, arXiv:2509.13414.

[8] Y. Ren et al., "Safety-assured high-speed navigation for MAVs," Science Robotics, vol. 10, no. 98, art. eado6187, 2025, doi: 10.1126/scirobotics.ado6187.

[9] Z. Shen et al., "On-the-Fly3R: Towards robust online 3D reconstruction with feed-forward 3R models for large-scale UAV scenarios," 2026, arXiv:2609.00923.

[10] "3DAeroRelief: The first 3D benchmark UAV dataset for post-disaster assessment," Scientific Data, 2026. [Online]. Available: https://www.nature.com/articles/s41597-026-07341-w

[11] "Large-scale photorealistic outdoor 3D scene reconstruction from UAV imagery using Gaussian splatting," arXiv:2602.20342, 2026.

[12] T. Cheng et al., "YOLO-World: Real-time open-vocabulary object detection," in Proc. IEEE CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024, arXiv:2401.17270.

[13] Z. A. Madhiha, A. Mazumder, A. Islam, and M. A. Alam, "Monocular vision-based flood depth assessment for autonomous aerial search and rescue: A unified segmentation and depth estimation framework," arXiv:2612.18392, 2026.

[14] "SAFE-Net: Scale-aware feature enhancement for aerial person detection in flood disaster imagery," in Proc. CVPR Workshops (AERO-HPR), 2026.

[15] J.-g. Kwak, A. Tagliasacchi, S. Kagami, Y. Ono, and K. M. Yi, "Solv3R: 3D looped transformer as a multi-view solver," arXiv:2611.02857, 2026.

[16] A. Burzio et al., "Deja View: Looping transformers for multi-view 3D reconstruction," arXiv:2605.30215, 2026.

[17] N. Keetha et al., "Memor: Scaling flexible memory decoding for spatial intelligence," arXiv:2612.38632, 2026.

[18] Y. Liu et al., "Delta3R: Delta memory for streaming 3D reconstruction," arXiv:2612.31363, 2026.

[19] C. Jiang et al., "PLANING: A loosely coupled triangle-Gaussian framework for streaming 3D reconstruction," arXiv:2601.22046, 2026.

[20] X. Wang et al., "MIRAGE: Metric inference and reliability-aware Gaussian estimation from feed-forward vision," arXiv:2610.12568, 2026.

[21] K. Ren et al., "M3: Dense matching meets multi-view foundation models for monocular Gaussian Splatting SLAM," arXiv:2603.16844, 2026.

[22] Y. Xu et al., "AquaFlow: A monocular Gaussian Splatting SLAM for underwater streaming reconstruction," arXiv:2608.22906, 2026.

[23] K. Ren et al., "GeoVerse: World-consistent novel view synthesis in geometric latent space," arXiv:2609.35734, 2026.

[24] (Reserved.)

[25] B. Kerbl, G. Kandazir, and G. Kopanas, "3D Gaussian Splatting for real-time radiance field rendering," in ACM SIGGRAPH Computer Graphics Proceedings, 2023; and B. Mildenhall et al., "NeRF: Representing scenes as neural radiance fields for view synthesis," ECCV, 2020.

[26] "VI3: Grounding pretrained 3D foundation models with inertial cues," arXiv:2609.03824, 2026.

[27] H. Tang, J. Jia, C. Jia, S. Ma, and J. Zhang, "ConsCa: Context-aware scale estimation for long-horizon monocular 3D reconstruction," arXiv:2612.49943, 2026.

[28] (Reserved.)

[29] Z. Zhang, M. Kaufmann, L. Xue, J. Song, and M. R. Oswald, "ODHSR: Online dense 3D reconstruction of humans and scenes from monocular videos," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025, arXiv:2504.13167.

[30] Y. Chen, X. Chen, Y. Xue, A. Chen, Y. Xiu, and G. Pons-Moll, "Human3R: Everyone everywhere all at once," in International Conference on Learning Representations (ICLR), 2026, arXiv:2510.06219.

[31] (Reserved.)

[32] H. Guo et al., "TagSplat: Topology-aware Gaussian splatting for dynamic mesh modeling and tracking," in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026.

[33] Z. Liang et al., "ShapeGaussian: High-fidelity 4D human reconstruction in monocular videos via vision priors," arXiv:2602.05572, 2026.

[34] "HumanSplatHMR: Closing the loop between human mesh recovery and Gaussian Splatting avatar," arXiv:2605.02784, 2026.

[35] C. Yin et al., "EasyRet3D: Uncalibrated multi-view multi-human 3D reconstruction and tracking," in Proc. CVF Workshop on Adversarial Robustness in the Real World (WACV), 2025.

[36] "A survey of 3D Gaussian splatting-based dynamic human reconstruction," Computational Science Journal, 2026. [Online]. Available: https://doi.org/10.11996/JG.j.2095-302X.2026050954

[37] "A general framework for Gaussian Splatting-based human-centric volumetric videos," Visual Intelligence, 2026. [Online]. Available: https://doi.org/10.1007/s44267-026-00111-7

[38] "CoGS: Compositional dynamic human-object scenes Gaussian splatting from monocular video," arXiv:2606.28820, 2026.

[39] T. Chen et al., "Splat-Nav: Safe real-time robot navigation in Gaussian splatting maps," IEEE Transactions on Robotics, vol. 41, pp. 2765-2784, 2025, doi: 10.1109/TRO.2025.3552348, arXiv:2403.02751.

[40] T. Yu, P. Zhao, and C. Xu, "Planning-oriented 3D scene completion via coupled TUDF-occupancy representation learning from partial observations," arXiv:2609.36543, 2026.

[41] "Path planning on multi-level point cloud with a weighted traversability graph," IET Cyber-Systems and Robotics, 2026, doi: 10.1049/csy2.70069.

[42] "Beyond geometry: Efficient topologically-grounded navigation in complex 3D environments," arXiv:2605.17302, 2026.

[43] "HCOA*: Hierarchical class-ordered A* for navigation in semantic environments," arXiv:2505.03128, 2025.

[44] "SE(2) navigation mesh," arXiv:2607.01454, 2026.

[45] "HorizonNav: Geometry-guided video diffusion for anticipatory 3D robot navigation," arXiv:2610.13849, 2026.

[46] "Active next-best-view optimization for risk-averse path planning," arXiv:2510.06481, 2025.

[47] "Path planning in 3D terrain environments based on the A* algorithm," in Proc. International Conference on Big Data, Information and Computer Network, 2026.

[48] "Real-time visual-inertial orthomosaic surface generation and segmentation pipeline for disaster response," 2026. [Online]. Available: https://sciencedirect.com/science/article/pii/S2667393226000451

[49] "An end-to-end UAV-cloud-AI pipeline for infrared-based real-time person detection in SAR missions," in ISPRS Annals, vol. X-2/W2, 2025, pp. 95-2025.

[50] "AI-enhanced UAV clusters for search and rescue in natural disasters," Aerospace, vol. 19, no. 1, art. 31, 2025, doi: 10.3390/a19010031.

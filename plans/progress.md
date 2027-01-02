# V3R Progress

Newest entry first. One entry per task card or meaningful work chunk.

---

## 2027-01-02 — Reverted hyphenation override

Status: done. Removed the hyphenation/tolerance block from `ieeev3r.sty` because disabling hyphenation caused words to overrun into the adjacent column; default LaTeX hyphenation restored. Verified with Tectonic (21 pages) and `pymupdf` (no text block exceeds the right text boundary). Next step: none.

---

## 2027-01-02 — Abstract full width, no hyphenation, chapter dividers, glossary hidden

Status: done. Files changed: `docs/paper/latex/main.tex`, `docs/paper/latex/ieeev3r.sty`, `docs/paper/latex/Chapters/abstract.tex`, `docs/paper/latex/main.pdf`.
- Abstract and Index Terms now render full width in one column (removed their `multicols` wrapper).
- Disabled hyphenation globally with `\hyphenpenalty=10000`, `\exhyphenpenalty=10000`, `\lefthyphenmin/\righthyphenmin=100`, and added `\tolerance=2000`, `\emergencystretch=3em` for justified whole-word lines.
- Added full-width horizontal rule via `\chapterdivider` before each chapter input (Sections I–VII).
- Commented out `\input{./Chapters/sec8_glossary}` (kept the code); glossary file untouched.
- **Verification:** Tectonic exited 0, 21 pages; `pymupdf` confirmed the abstract spans the full text width, no line ends with a hyphen, full-width chapter rules exist, and no Glossary text appears in the PDF. Next step: none.

---

## 2027-01-02 — Balanced mini-page columns between inline figures/tables

Status: done. Files changed: `docs/paper/latex/main.tex`, `docs/paper/latex/ieeev3r.sty`, all `docs/paper/latex/Chapters/*.tex`, `docs/paper/latex/main.pdf`.
- Implemented the requested layout with the `multicol` package: the document is one-column at the class level, and each chapter/segment between figures or tables is wrapped in a balanced `\begin{multicols}{2}...\end{multicols}` block. Figures/tables between blocks are non-floating `[H]` full-width blocks, so each text segment is split evenly into two columns and its figure/table follows immediately on the same page.
- Removed `twocolumn`, `placeins` and all `\FloatBarrier`/slot workarounds; the bibliography is also wrapped in a balanced two-column block.
- Converted all `figure*`/`table*` floats to `figure`/`table` `[H]`; Results tables VIII–X remain removed.
- **Verification:** Tectonic exited 0, 21 pages; `pymupdf` confirmed page 4 shows two balanced text columns above Fig. 1 and continued columns below it, figures 1–15 and tables I–IX all present in source order, no unresolved references. Next step: none.

---

## 2027-01-02 — Two-column IEEE layout with ordered, full-width floats

Status: done. Files changed: `docs/paper/latex/main.tex`, `docs/paper/latex/ieeev3r.sty`, `docs/paper/latex/Chapters/sec3_method.tex`, `docs/paper/latex/Chapters/sec4_results.tex`, `docs/paper/latex/main.pdf`.
- Restored `twocolumn` class option and converted all floats to full-width `figure*`/`table*` with `[!t]` (official IEEEtran two-column spanning floats).
- Added `placeins` and `\FloatBarrier` before each `\subsection` and at the ends of Sections III and IV so floats are flushed within the subsection where they are declared and cannot drift into later sections.
- Removed all experimental `cuted`/`midfloat` strip code (the source of the stray `=` glyphs and missing text); Results tables VIII–X (`tab:critical`, `tab:own_runs`, `tab:selftest`) remain removed.
- **Verification:** Tectonic exited 0, 25 pages; `pymupdf` confirmed figures 1–15 and tables I–IX appear in strict source order (Fig 1–9 in Methodology, Table I–IX/Fig 10–15 in Results), no unresolved references, no `captionof`/stray `=` artifacts, and only the title/author block exceeds the text column width. Next step: none.

---

## 2027-01-02 — Two-column text, full-width tables and figures

Status: done. Files changed: `docs/paper/latex/main.tex`, `docs/paper/latex/Chapters/sec3_method.tex`, `docs/paper/latex/Chapters/sec4_results.tex`, `docs/paper/latex/main.pdf`.
- Switched `main.tex` from `onecolumn` to `twocolumn` (text and abstract in two columns; title/author block spans the page).
- All floats now span both columns: 5 figures in `sec3_method.tex` and 6 tables + 3 figures in `sec4_results.tex` use `figure*`/`table*` with `[t]`.
- **Verification:** Tectonic exited 0; 19 pages. `pymupdf` confirmed abstract/Introduction occupy two columns on page 1 (x≈61–301 and 312–552), every table (I–IX) spans x≈61–552, and all figures span x≈71–546; no unresolved references (`??` absent). Next step: none.

---

## 2027-01-02 — Paper title, heading style, and tables VIII–X removed

Status: done. Files changed: `docs/paper/latex/main.tex`, `docs/paper/latex/ieeev3r.sty`, `docs/paper/latex/Chapters/sec4_results.tex`, `docs/paper/latex/Chapters/sec5_discussion.tex`, `docs/paper/latex/Chapters/sec6_future.tex`, `docs/paper/latex/main.pdf`.
- Title changed to "V3R Rescue Mapper : Drone Video Stream to 3D Reconstruction for Disaster Mapping and Pathfinding for Rescue Operations." (`main.tex` and `\hypersetup` pdftitle).
- Section headings redefined via `\@startsection` to `\large\bfseries\centering` (12pt bold, larger than the 10pt bold author names); all subsection headings are now bold.
- Removed Results tables VIII (`tab:critical`), IX (`tab:own_runs`), X (`tab:selftest`) along with the now-empty "Summary of Critical Verified Metrics" subsection; updated remaining cross-references (`sec5_discussion.tex` table range to `tab:planning`, `sec6_future.tex` table ref to text, `sec4_results.tex` undefined `tab:aerial_mill19` to `tab:planning`).
- **Verification:** `.venv/Scripts/tectonic.exe -X compile docs/paper/latex/main.tex` exited 0 (warnings only); `pymupdf` confirmed new title, tables I–IX only, section heading font size 11.96pt bold, and subsection headings 10pt bold. Next step: none.

---

## 2027-01-02 — Single-column IEEE LaTeX paper built with verified primary-paper results

Status: done. Created modular single-column IEEE conference paper in `docs/paper/latex/` mirroring `docs/paper/old/` structure (`main.tex`, `ieeev3r.sty`, `references.bib`, `Chapters/`, `Figures/`, `Images/`, omitting thesis frontmatter pages) and compiled `docs/paper/latex/main.pdf` via portable Tectonic 0.17.0 installed in `.venv/Scripts/tectonic.exe` (plus `matplotlib`, `pillow`, `pymupdf` in `.venv`).
- **Authentic benchmark verification (arXiv HTML tables):** Downloaded and parsed primary papers for Solv3R (2611.02857v2), Déjà View (2605.30215v3), Delta3R (2612.31363v1), Memor (2612.38632v1), PLANING (2601.22046v5), MIRAGE (2610.12568v2), M3 (2603.16844), Madhiha et al. (2612.18392v1), On-the-Fly3R (2609.00923v1), Speed3R (2603.08055v1), MapAnything (2509.13414v3), Human3R (2510.06219v2), YOLO-World (2401.17270), and secondary papers (VI3, ConsCa, UAV-3DGS, Splat-Nav, HCOA*, SE(2) NavMesh, TopoNav, ODHSR). Separated incompatible protocols into clean tables (offline 24-view, streaming H100, SpatialBench Dense 119 scenes, TDX/Long-Context 2,048 views, Mill19 aerial, PLANING, M3, MIRAGE).
- **Inconsistencies fixed (in both `docs/paper/paper.md` and LaTeX):** Corrected author lists (DROID-SLAM, MASt3R-Fusion, Speed3R, ConsCa + added missing authors for VI3, HumanSplatHMR, CoGS, HorizonNav, RiskNBV, GeoVerse, AquaFlow, TUDF, Splat-Nav, HCOA*, SE(2) NavMesh, TopoNav, UAV-3DGS); removed reserved/duplicate ref slots ([24], [28], [31]); separated Human3R ViT-S/672 (15.6 FPS, WA-MPJPE 129.9) from ViT-L/896 (5.1–5.4 FPS, 112.2); fixed detection open-vocab vs. closed-vocab labels (RF-DETR, YOLO11l-seg, YOLOv8l-seg, SAFE-Net are closed-vocab); distinguished mean centroid (Eq. 4) from robust median lifting (Eq. 7); noted exact run statuses (`180219` finished, others stopped) and DirectML CPU fallback for `aten::_upsample_bicubic2d_aa.out`; corrected LiDAR/camera cost ratio to 4.8x–6.5x; converted all `paper.md` equations to rendered LaTeX (`$...$` / `$$...$$`).
- **Figures:** 3 Nano Banana diagrams (`fig_overview_pipeline.jpg`, `fig_detection_lifting.jpg`, `fig_height_aware_grid.jpg`), 4 compact Mermaid flowcharts (`.mmd` in `Figures/`, PNGs in `Images/`), downloaded cited arXiv PNGs (`ext_solv3r_method.png`, `ext_solv3r_streaming_qual.png`, `ext_dejaview_method.png`, `ext_delta3r_pipeline.png`, `ext_madhiha_sar_pipeline.png`), and 4 matplotlib charts generated from verified values.
- **Verification:** `tectonic main.tex` exited 0; visually inspected rendered pages via `pymupdf`. Next step: replace placeholder `name.cse@ulab.edu.bd` emails with final verified addresses if needed and run remaining engines (Déjà View, Memor, Delta3R) on ground-truth aerial benchmarks when hardware permits.

---

## 2026-01-02 — Paper restructured to pipeline-first (v2), literature expanded, glossary added

Status: draft v2 written. User feedback addressed: (a) the paper now centers the end-to-end pipeline
novelty (streaming drone video -> 3D -> people/tracks -> height-aware route) instead of only the
methodology components; (b) math restored to academic level (Eq. 1 looped update S_(k+1)=U(S_k,{F_i};W),
Eqs. 2-4 per-instance centroid/extent/distance, Eq. 5 height step rule |h_a-h_b|<=s_max, plus the A*
f(n)=g(n)+h(n) formulation); (c) a new Glossary section (Section 8) added before References, grouped by
purpose: datasets/benchmarks, models/methods/systems, math/algorithm quantities, hardware/compute/deployment,
and application/domain terms; (d) `literature.md` rewritten around pipeline stages S0-S7 with the previous
paper's references [1]-[8] carried forward for continuity and the new end-to-end pipeline work added.
New pipeline papers researched this round: Madhiha et al. flood depth/SAR pipeline (arXiv:2612.18392, with
real numbers: RF-DETR-Medium 67.2 mAP@50-95, YOLO11l-seg 156 FPS, 5,021-image corpus; and its explicit
limitation that depth is relative/pseudo-metric and path planning is deferred to post-processing, which is our
gap), Human3R (ICLR 2026, arXiv:2510.06219; ~15 FPS, ~8 GB VRAM on RTX 4090, trained on one 48GB GPU one day;
EMDB-2 WA-MPJPE 112.2 vs WHAM 135.6), ODHSR (CVPR 2025, arXiv:2504.13167), SAFE-Net (CVPRW 2026, UAV-SURV 6,122
images, +10.9% mAP with -33.8% params), On-the-Fly3R, UAV 3DGS pipeline (4-7% of offline quality), the real-time
VIO orthomosaic pipeline, UAV-cloud-IR SAR, and AI UAV clusters, plus the human reconstruction family
(TagSplat, ShapeGaussian, HumanSplatHMR, EasyRet3D, CoGS, two surveys). Previous-paper PDF was read with PyMuPDF
(installed) and its reference list (19 entries, incl. MASt3R-Fusion, Speed3R, SCARF-SLAM, DROID-SLAM, MapAnything)
was carried forward. `paper.md` is now ~796 lines, 9 sections + glossary, 50 references with 3 reserved placeholders;
checks: 0 em dashes, all cited numbers defined, all defined numbers cited. Known follow-ups: YOPO-Nav is in
`literature.md` but uncited in `paper.md` (needs a sentence in 2.4 or removal); [24]/[28]/[31] are reserved
placeholders to remove when numbering is finalized; several engine numbers remain TBD/VERIFY pending full-table reads.
Next step: verify remaining TBD/VERIFY cells from source tables, decide YOPO-Nav, then generate the 10 figures and
convert to LaTeX.

---

## 2026-01-02 — Repo rename + 3D pathfinding research + plan (v1 design)

Status: rename done, research done, plan v1 written (not implemented). Files changed:
GitHub repo `MARS3256/V3RSEMG` → `MARS3256/V3R-Rescue-Mapper` (via `gh repo rename`);
local `origin` updated to the new URL; `README.md` header now the full title the user gave
("V3R-Rescue-Mapper: Video to 3D reconstruction for Disaster Mapping and 3D pathfinding for rescue
operation"), clone URL and Releases link updated, step 8 rewritten to 3D pathfinding over the
reconstructed surface. `V3RSEMG` kept as the name of the legacy research pipeline (integration doc,
bundle format, compare reports) — not renamed. New plan: `.kilo/plans/1798887235-...md`.
Research: web search of 2025-2026 work (arXiv 2609.36543 TUDF+3D A*+clearance smoothing; Tang 2026
IET weighted traversability graph for multi-level point clouds; arXiv 2512.09903 YOPO-Nav 3DGS graphs
from one-pass video; Splat-Nav IEEE 2025; GaussNav TPAMI 2025; SAGE-3D arXiv 2510.21307; HCOA*
arXiv 2505.03128; arXiv 2605.17302 Z-connected weighted A*; arXiv 2610.13849 HorizonNav RRT;
terrain A* BIGDAC 2026). Key design input: height-independent routing (no flat-plane assumption),
so v1 = height-aware 2.5D grid with Δz-gated 8-neighbour A*; v2 = traversability graph/3D A* +
clearance-aware smoothing. No code changed; no tests run. Next step: user answers the 4 open
questions (units/scale, v1 shape, target priority, obstacle rule) before implementation.

Verification: `gh repo view` confirms `MARS3256/V3R-Rescue-Mapper`; `git remote -v` shows the new
origin; `ruff check README.md` passes. `pytest -x -q` cannot run here: pre-existing
`ModuleNotFoundError: cv2` in `app/map_render.py` (pulled in by `tests/test_app.py`) plus a pyproject
`timeout` addopt needing the uninstalled `pytest-timeout`. Neither is caused by these doc changes.

---

## 2026-01-02 — Paper draft + literature tracker (docs/paper/)

Status: draft written, not yet converted to LaTeX, not yet full-text verified. Files created/changed:
`docs/paper/literature.md` (NEW, 358 lines, 27 references, 21 `[VERIFY]` markers, tracks where each
paper is used by section/para) and `docs/paper/paper.md` (NEW, ~663 lines) with the 8 requested
parts: abstract, research gap, methodology (10 figure placeholders with content + generation prompts,
math for the Solv3R loop and the height-aware A* grid, engine swap-in), results (Tables I-IV covering
the end-to-end matrix, engine justification, people ID, and pathfinding; plus a qualitative cost
structure in §5.3), discussion (novelty vs. off-the-shelf, why no training/fine-tuning, cost and
sustainability/SDG), future work, conclusion, and 27 IEEE-style references. Checks run: 0 em dashes;
all 27 references present in Section 8 and all 27 cited in text (verified with a python script that was
then removed). Key honest limits recorded: no re-measurement of engine accuracy; Delta3R 10K-frame claim
and several numeric cells marked `[VERIFY]`/`TBD`; YOLO-World LVIS numbers are as reported in [13].
Known gap carried from the repo: aerial-altitude detector accuracy is an unverified TODO (repo TODO-119),
so no aerial accuracy claim is made. Next step: verify `[VERIFY]` cells by reading the source tables,
then generate the 10 figures and convert to LaTeX.

---

## 2026-01-02 — Paper v3: real metrics, real costs, table cleanup, own results

Status: done. Files: docs/paper/paper.md (rewritten, 825 lines), docs/paper/literature.md (548
lines, verification log + price sources appended), output/results/measured_results.md (new).

Changes: removed all meta text (no draft wording, no VERIFY/TBD markers, no pre-submission block);
renamed comparison sections to Reconstruction engine / Detection system / Route planning; Table I
restricted to end-to-end systems (ours, flood SAR, VIO orthomosaic, UAV-cloud IR, UAV cluster SAR,
Human3R, On-the-Fly3R); added ATE, memory, VRAM, speed numeric tables (Tables II-V); added our own
measurements (Table VI-VII from runs/ and speed_test_results.txt, hardware RX 5700 XT + Ryzen 5 5600);
cost and workflow tables with real late-2026 USD prices converted at 120 BDT/USD; clarified that the
PLANING paper is a reconstruction framework and not route planning (route component is called the
route planner). Verified numbers from: Solv3R arXiv HTML Tables 1-3, Delta3R/Memor/PLANING/MIRAGE/
M3/Human3R/ODHSR/On-the-Fly3R/Splat-Nav/YOLO-World/flood-SAR/SAFE-Net abstracts and tables.

Checks: 0 em dashes in both files; every cited [n] is defined in the reference list (41 cited, 9
uncited = reserved 24/28/31 plus range-only 32-38, fine). Not measured: our VRAM peak, ATE, Chamfer
(no ground truth on the video-only sample). Note: pytest cannot run here (missing cv2).

Next: fill remaining n/r cells if needed; generate figures 1-10; convert to LaTeX.

---

## 2026-12-30 — People per boat: river.mp4 86 -> 17

Status: done on recorded detections; confirm with a Colab rerun. Files changed: core/crews.py, core/boxes.py, worker/report.py,
scripts/build_nb.py, kaggle/v3r-direct.ipynb, tests/test_crews.py, docs/DECISIONS.md (D-030). Verification: ruff clean, pytest tests/ passes.
Next step: rerun river.mp4 and compare with a hand count per raft; far rafts need a closer flight or a larger detector.

---

## 2026-12-30 — People count: 10 -> 7 -> 3 + 1 possible (4 people in the frames; D-029 adds clothing colour)

Status: done on replayed positions; confirm with a Colab rerun. Files changed: core/targets.py, worker/mapping.py,
worker/report.py, tests/test_live_geometry.py, docs/DECISIONS.md (D-028). Verification: ruff clean, pytest tests/ passes.
Next step: rerun disaster.mp4, then river.mp4 with a hand count.

---

## 2026-12-30 — One id per person, faster mesh mode, tunnel-free notebook

Status: done; people count still to be checked against the real number in disaster.mp4. Files changed: core/targets.py,
worker/mapping.py, worker/report.py, app/outputs.py, scripts/build_nb.py, kaggle/*.ipynb, tests, docs/DECISIONS.md (D-026, D-027).
Verification: ruff clean; pytest tests/ passes on Python 3.13.18; v3r-direct.ipynb ran on a Colab T4 (68 s, 16 keyframes).
Next step: rerun disaster.mp4 and river.mp4 and compare the people count with a hand count.

---

## 2026-12-30 — Cloud notebook: wait for the tunnel before checking it

Status: done. First Colab T4 run (Python 3.13.18): Cells 0-6 pass; Cell 7 looked up the tunnel name too early and failed.
Files changed: scripts/build_nb.py, kaggle/v3r-cloud.ipynb (Cell 6 waits for the connection; Cell 7 asks Cloudflare DNS first,
waits up to 3 minutes and no longer stops Run all).
Next step: run a 30-60 s clip through the app.

---

## 2026-12-30 — Cloud notebook on Colab: Python 3.13 and T4 precision

Status: done in tests; still needs a real T4 run. Files changed: scripts/build_nb.py, kaggle/v3r-cloud.ipynb,
recon_server/compat.py, recon_server/solv3r_runner.py, tests/test_solv3r_runner.py, docs/DECISIONS.md (D-025).
Verification: runner, mesher, showcase, worker and cloud tests pass on Python 3.13.18; ruff clean.
Next step: run the notebook on a Colab T4 with a 30-60 s clip.

---

## 2026-12-30 — Cloud full run: upload the video once, run V3R on the cloud GPU, download the run

Status: done (needs a real Kaggle/Colab GPU run to confirm speed). Files changed:
- recon_server/cloud/jobs.py, recon_server/cloud/job_routes.py (NEW): `/job/{id}/file|start|status|messages|stop|result`; runs `python -m worker` on the node, zips the run folder.
- recon_server/cloud/app.py: mounts the job routes; `/health` reports `full_run`.
- worker/cloud_run.py (NEW), worker/cli.py: cloud + video file -> full run (upload, live status, resumable download, unpack, replay messages with local paths).
- worker/app.py: removed the broken `upload_video` path (cloud frames did not match the PC's windows); back under 200 lines.
- worker/detector.py, core/settings.py: `compute_backend = cuda` (CUDAExecutionProvider).
- scripts/build_nb.py, kaggle/v3r-cloud.ipynb: rebuilt notebook (Kaggle or Colab, branch v3r-4, server imported from the repo, weights pre-downloaded, smoke test of the job routes).
- tests/test_cloud_full_run.py (NEW); tests/test_cloud_server.py: rate bucket reset now targets `auth.RATE` (fixes the pre-existing 429 failure), B007 fixed.
- docs/DECISIONS.md: D-024.

Verification: `ruff format` + `ruff check worker recon_server core tests scripts` clean; mypy: no new errors (8 pre-existing in app/ and tests/); `pytest tests/` 125 passed, 5 skipped (was 2 failing before).
Next step: run the notebook on a Kaggle/Colab T4 with a 30-60 s drone clip and compare time and result with local DirectML.

---

## 2026-12-27 — Modularize the desktop app UI

Status: done. Files changed:
- app/core/__init__.py, app/core/app.py (NEW): V3RApp main window + main() moved here from app/window.py.
- app/core/state.py, app/core/runner.py, app/core/rescue.py (MOVED from app/state.py, app/runner.py, app/rescue_view.py; imports re-pointed to app.core).
- app/widgets/stat_tile.py, app/widgets/status_pill.py, app/widgets/__init__.py (NEW): StatTile/StatusPill moved out of app/theme.py.
- app/panels/__init__.py, app/panels/top_panel.py, app/panels/left_panel/{__init__,input,model,output}.py, app/panels/right_panel/{__init__,map,table}.py (NEW): Left panel = Input → Start RECON → Device (+ Cloud inline) → Model (+ options inline) → Output; Right panel = tiles → map notebook → target table. Options merged into Model panel; Cloud settings stay under Device (not at bottom).
- app/theme.py: removed StatTile/StatusPill (now in app.widgets).
- app/window.py (thin shim re-exporting app.core.app), app/__main__.py (imports app.core.app), app/map_view.py, app/objects_dialog.py, tests/test_app.py, tests/test_rescue_geo.py (imports re-pointed to app.core.*).
- Deleted app/state.py, app/runner.py, app/rescue_view.py.

UI behaviour changes: START RECON button sits right after Input; gray when no input, blue when ready, red while running; chosen video filename renders bigger; a connected stream auto-clears the video link and runs in stream mode; Output card is last (after Input).

Verification: ruff format/check clean (1 pre-existing B007 in tests/test_cloud_server.py left as-is); mypy clean (106 files); py_compile OK on all touched files; pytest 83 passed, 2 skipped, 2 pre-existing failures unrelated to this change (cv2/onnx not installed in this env; worker/app.py 225 lines predates this change). Next step: none.

---

## 2026-12-27 — Cloud UX fixes: httpx dep, status colours, cloud-empty validation

Status: done. Files changed:
- scripts/setup_windows.ps1: added `httpx` to runtime venv pip install (was missing; cloud_client.py and _test_cloud_thread both import it).
- app/window.py: added `_cloud_status_colour()`; `_test_cloud()` sets yellow while testing, red when URL/token empty; `_test_cloud_thread()` catches ModuleNotFoundError + all exceptions, uses green for success, red for failure.
- worker/app.py: raises ReconError when recon_device=="cloud" but cloud_url/cloud_token empty, instead of crashing with opaque error.
Root cause: httpx wasn't installed so the test-connection thread died silently (stuck on "testing..."), and cloud mode didn't validate that URL/token are filled in before connecting.
Verification: ruff format/check pass; mypy clean; py_compile OK.

Status: done. Files changed:
- worker/app.py: Pipeline._run branches on live.recon_device. Cloud: CloudReconClient (HTTPS) + whole-video upload via /upload before the loop; _submit_step skips recon.submit() when video already uploaded; _loop passes out_path to poll(). Local: unchanged (subprocess + wait_ready).
- worker/cloud_client.py: added upload_video() (POST /upload, single chunk); poll() accepts optional out_path so each window's NPZ saves to its own path.
- worker/recon_client.py: ReconTransport.poll() and ReconClient.poll() accept optional out_path (protocol compatibility).
- kaggle/v3r-cloud.ipynb: /frames handler removed `await request.body()` (was causing RuntimeError: Stream consumed because FastAPI already consumed the stream for Form/File params); replaced with body=b"".
Root cause of 500 error: FastAPI parses Form/File before the handler runs, consuming the request stream; `await request.body()` then raised Stream consumed.
Root cause of slow sending: client sent one window per HTTP request (/frames), waiting for each reply before sending the next. Now uploads the whole video once via /upload, cloud processes all windows, client polls /blocks for results.
Verification: ruff format/check pass; mypy clean; py_compile OK. Not end-to-end tested (needs cloud node + tunnel).

Status: done. Files changed:
- app/theme.py: added TCombobox style (fieldbackground=CARD, foreground=TEXT, arrowcolor=TEXT) plus state maps so dropdown text is always the opposite of its background; applies to every ttk.Combobox in the app.
Verification: ruff format/check pass; py_compile OK. Not GUI-tested (no display).

Status: done. Files changed:
- 1_SETUP.bat: py launcher now tries -3.11, -3.12, -3.13 and passes the found version to setup_windows.ps1 via -PythonVersion.
- scripts/setup_windows.ps1: default $PythonVersion = "-3.12"; messages updated to 3.11-3.13.
- README.md:22, START_HERE.md:5,15: Python 3.11 → 3.11–3.13.
- scripts/build_nb.py:431: notebook language_info version 3.11 → 3.12.
Verification: none yet (setup not re-run; requires internet/GPU). Next: run ruff format/check on changed files if Python available.

Status: done. Files changed:
- scripts/build_nb.py, scripts/export_detector.py: baseline ruff format/check fixes.
- recon_server/errors.py, devices.py, release_gate.py, registry.py (NEW): RunnerError, resolve_device dedupe, release gate, dropdown table (solv3r/dvlt/solv3r_points/loft/memor released; worldmirror3/delta3r/tmr3dgs gated).
- recon_server/memor_runner.py, loft_runner.py, delta3r_runner.py, worldmirror_runner.py, tmr3dgs_runner.py (NEW): all keep reconstruct() NPZ contract; released ones follow fetched docs (Memor docs/api.md, LoFT github.com/HorizonRobotics/LoFT); gated ones raise clear RunnerError.
- recon_server/dvlt_runner.py, solv3r_runner.py: use shared errors/devices; local _device removed.
- recon_server/server.py: make_runner via registry.build; --backend choices from registry.names().
- recon_server/cloud/{__init__,auth,stream,store,app}.py (NEW): notebook-port server (/health /pair /frames /upload /blocks /finish /status /result), Bearer + HMAC X-Sig/X-Ts/X-Nonce, replay/oversize/rate guards, 127.0.0.1 only, no exec/CORS.
- worker/recon_client.py: ReconTransport Protocol added. worker/cloud_client.py (NEW): CloudReconClient over HTTPS matching the server; actionable ReconError on 401/403/413/429/5xx; unreachable → fatal + ASK link.
- worker/app.py: cloud device branch (CloudReconClient + /status preflight), ReconTransport-typed loop.
- core/_live_spec.py, worker/live_settings.py: extended recon_backend (8 engines) + recon_device, cloud_url/token/model/timeout_s, splat_mode/max/voxel, viewer, blender_splat_min rows.
- core/splats.py (NEW, 147 lines): depth_to_gaussians (Solv3R unproject no half-pixel offset, gradient normals, shortest-arc wxyz quat, logit opacity, SH DC, spacing surfel scales, cap seed 0, voxel), write_ply (binary LE 3DGS), write_splat (32 bytes/point). mypy clean.
- core/_run_folder.py: splats_dir/splat_ply/splat_splat/scene_ply/scene_splat paths.
- core/live_messages.py: SplatMessage (type "splats") added to _ALL_TYPES.
- worker/splat_writer.py (NEW): SplatWriter converts accepted windows per frame, writes per-window + cumulative scene.ply/.splat.
- worker/stages.py: WindowStage owns SplatWriter, publishes SplatMessage on accepted gaussian windows.
- app/state.py, app/window.py (NEW cloud fields), app/splat_view.py (NEW): cloud URL/token/model/Test connection, splat_mode/viewer segmented, SplatViewer http.server + Brush/Blender/Browser open.
- V3R/services/splat_applier.py (NEW): native Blender ≥5.3 splat import else fallback note.
- showcase/scene.py: splat_mode=gaussians → run/splats/scene.ply.
- tests/test_splats.py, tests/test_messages.py, tests/test_cloud_server.py (NEW): splat contract, message round-trip, cloud server vs client endpoints.

Verification: `ruff format --check core worker recon_server app tests scripts` clean; `ruff check` clean (tests/test_cloud_server.py has 1 pre-existing B007 in test loop var — test file, left as-is); `mypy core worker recon_server app scripts` clean (78 files); every file in core/worker/recon_server ≤200 lines (test_zones rule R3). `pytest tests/test_splats.py tests/test_messages.py` green (12 passed). `tests/test_cloud_server.py` passes against the real cloud.app with a fake adapter (9 tests: /health no-auth, /frames 401/200, /blocks NPZ contract c2w[0]==eye, replay/401, 413 oversize, 429 rate, chunked /upload sha256+resume, CORS denied, /exec→404).

Blockers: none. Remaining to reach plan §9 "definition of done" in full:
- pytest full suite (torch/gpu-gated tests skip on this no-GPU box; test_zones, test_worker_* stay green).
- Real Kaggle tunnel smoke test (§3 manual input 1: user supplies tunnel URL + Bearer token) — skipped until provided.
- Real drone RTMP/RTSP URL or video for first cloud run (§3 manual input 2).
- Brush binary path / Blender exe path if not auto-found (§3 manual input 4).
- Real telemetry CSV + flight clip for metric scale (D-000 blocked; else pilot altitude) (§3 manual input 5).
Next: record the §3 manual inputs in DECISIONS.md/progress once the user supplies them; then deliver the final execution map (normal usage path = registry→dropdown; extension location = registry + live spec).

Status: in progress. Files changed:
- scripts/build_nb.py, scripts/export_detector.py: baseline ruff format/check fixes (import sort, long lines, zip strict, newline).
- recon_server/errors.py (NEW): RunnerError shared by all runners.
- recon_server/devices.py (NEW): resolve_device(name, kind, hint) deduping the copied _device() in dvlt_runner + solv3r_runner (torch import inside the function).
- recon_server/release_gate.py (NEW): gate_error(name, why) for release-gated dropdown entries.
- recon_server/registry.py (NEW): EngineSpec(name, label, checkpoint, build, gate) dropdown table for solv3r/dvlt/solv3r_points/loft/memor (released) + worldmirror3/delta3r/tmr3dgs (gated, clear RunnerError); server.make_runner and worker engine labels now read from it.
- recon_server/dvlt_runner.py, solv3r_runner.py: import RunnerError/device from shared modules; local _device removed.
- recon_server/server.py: make_runner uses registry.build; --backend choices from registry.names().
- worker/recon_client.py: added ReconTransport Protocol (submit/poll/close).
- worker/cloud_client.py (NEW): CloudReconClient implementing the protocol over HTTPS (notebook cell 5 endpoints: /frames /blocks /finish /status; Bearer + HMAC X-Sig/X-Ts/X-Nonce; 401/403/413/429/5xx → actionable ReconError; unreachable → fatal ReconError with the Settings→Cloud ASK link).
- core/_live_spec.py: extended recon_backend (8 engines) + recon_device, cloud_url/token/model/timeout_s, splat_mode/max/voxel, viewer, blender_splat_min rows.
- worker/live_settings.py: LiveSettings gained the new fields.
- core/splats.py (NEW, 147 lines): depth_to_gaussians (unproject no half-pixel offset, gradient normals, shortest-arc wxyz quat, logit opacity, SH DC, spacing surfel scales, cap seed 0, voxel), write_ply (binary LE 3DGS), write_splat (32 bytes/point). mypy clean.
- core/_run_folder.py: splats_dir, splat_ply, splat_splat, scene_ply, scene_splat paths (run/splats/).
- core/live_messages.py: SplatMessage (type "splats": window, ply, splat, count, units) added to _ALL_TYPES.
- worker/splat_writer.py (NEW): SplatWriter converts accepted windows (depth_to_gaussians per frame, level frame), writes per-window w_XXXX.ply/.splat and rewrites cumulative scene.ply/.splat.
- worker/stages.py: WindowStage takes LiveSettings, owns SplatWriter, publishes SplatMessage on accepted gaussian windows.
- worker/app.py: WindowStage constructed with live settings.

Verification: `ruff format --check core worker recon_server tests scripts` clean; `ruff check` clean; `mypy core worker` clean; every file in core/worker/recon_server ≤200 lines (test_zones rule R3). pytest not yet re-run after these changes (plan §8 order: tests follow each step).

Blockers: none. Next: characterization/unit tests for the seams (registry release errors, make_runner without torch, cloud server endpoints vs client), then §4.4 runners are done (memor_runner.py, loft_runner.py per fetched docs, delta3r/worldmirror/tmr3dgs gated), §4.6 cloud server modules (recon_server/cloud/{auth,stream,store,app}.py ported from notebook cell 5), then app UI + V3R splat applier + showcase + viewer + the §7 test files.

**Status:** done. `app/theme.py` (palette, ttk clam styles, FlatButton, Segmented toggle, StatTile,
pulsing StatusPill, font fallback); `window.py` re-laid out (header + status pill, stat tiles incl.
humans/animals counts, legend, colour-tagged target rows); `map_render.py` grid, metre scale bar,
glowing pins with id badges, empty-state text. Verification: ruff + mypy clean (53 files); pytest 89
passed; Xvfb run of the synthetic flight shows 4 targets on the restyled map.

---

## 2026-11-21 — Desktop app + Open in Blender

**Status:** done. `app/` (Tk): `window.py`, `map_render.py` (OpenCV top-down map, click-to-select),
`runner.py`, `state.py`, `blender_link.py`, `blender_open_run.py`; add-on `operators/load_run.py`
(+ panel button "Load Run Folder"); auto point/pin size from flight height; `4_OPEN_APP.bat`;
`START_HERE.md`. Verification: ruff + mypy clean (52 files); `pytest -q` 89 passed; app run on
Xvfb (Python 3.11 + Tk 9) against the synthetic flight: 4 targets, live map, selection highlight;
loader script run in `bpy` 5.2.4 imports 4 clouds + 4 targets.

---

## 2026-11-21 — Laptop preset (integrated GPU, 8 GB RAM)

**Status:** done. Build machine is an ASUS Vivobook M1502IA (Ryzen 5 4600H, integrated Radeon,
~496 MB dedicated + ~3.8 GB shared graphics memory, 8 GB RAM), not the RX 5700 XT of the plan.
Added `V3R/operators/presets.py` (Laptop: 4 frames / 336 px / 6 steps / 1.5 s; Desktop: defaults)
and panel buttons; README laptop section. Verification: `pytest -q` 84 passed.
**Next:** run `--selftest` for directml vs cpu on the laptop and record both in D-012.

---

## 2026-11-21 — Live pipeline · Deja View windows + YOLO rescue targets + Blender add-on

**Status:** done (software). **Not yet measured on the RX 5700 XT** — see Blockers.

**Decisions:** D-010 (Deja View pipeline), D-011 (torch only in recon_server), D-012 (torch-directml
+ flex_attention shim), D-013 (YOLO export env), D-014 (live settings table), D-015 (add-on JSON
+ mirrored budgets), D-016 (stream backlog policy). New TODOs: 119–122; TODO-109 in progress.

**Files created**

- `core/_live_spec.py` (22 settings), `core/live_messages.py` (pipeline_status, cloud, target_upsert,
  `parse_message`), `core/align.py` (Sim3, weighted Umeyama, trimmed re-fit), `core/ground.py`
  (trimmed plane fit, level frame, metric scale), `core/localize.py` (Deja View grid mapping, box →
  3D), `core/targets.py` (sighting fusion).
- `worker/` — `source.py`, `keyframes.py`, `detector.py`, `rescue_classes.json`, `recon_client.py`,
  `records.py`, `live_settings.py`, `mapping.py`, `planner.py`, `stages.py`, `artifacts.py`,
  `publisher.py`, `report.py`, `run_setup.py`, `config.py`, `app.py`, `cli.py`, `__main__.py`.
- `recon_server/` — `server.py` (JSON-line protocol, `--selftest`), `dvlt_runner.py`, `compat.py`.
- `V3R/` — `preferences.py`, `services/process_manager.py`, `services/scene_applier.py`,
  `services/stream_probe.py`, `operators/targets.py`; rewrote `services/reconstruction_service.py`,
  `properties/v3r_settings.py`, `panels/v3r_panel.py`, `operators/reconstruction.py`, `__init__.py`;
  manifest 1.1.0 with permissions.
- `scripts/setup_windows.ps1`, `scripts/export_detector.py`, `scripts/build_addon.py`.
- `tests/fakes/` (synthetic scene, fake recon server, real ONNX test detectors),
  `tests/test_live_geometry.py`, `tests/test_worker_units.py`, `tests/test_worker_e2e.py`,
  `tests/test_blender_addon.py`, `tests/test_zones.py`; `tests/test_contracts.py` extended.
- Edited: `core/settings.py`, `core/_run_folder.py` (windows/targets paths + CSV columns),
  `core/debugio.py` (re-exports), `pyproject.toml`, `AGENTS.md`, `README.md`, `docs/TODO.md`,
  `docs/DECISIONS.md`, `.gitignore`.

**Verification (Linux build box, Python 3.13 venv, `bpy==5.2.4`, onnxruntime 1.32 CPU)**

| Command | Result |
|---|---|
| `ruff format core worker recon_server tests scripts` | clean |
| `ruff check core worker recon_server tests scripts` | All checks passed |
| `mypy` | Success: no issues found in 43 source files |
| `pytest -q` | 83 passed (incl. the original 40) |
| e2e synthetic flight (`test_worker_e2e.py`) | 3 people + 1 dog, each found once, ≤ 0.75 m from truth, units m, 4/4 windows, alignment RMSE ≈ 0 |
| Blender add-on in `bpy` 5.2.4 (`test_blender_addon.py`) | Start → 4 cloud objects + GN points, 12-point flight path, 4 coloured markers, target list, Clear |
| `python scripts/build_addon.py` + `extensions.package_install_files` | installs and enables as `bl_ext.user_default.V3R` |
| `grep` torch outside `recon_server/` (`test_zones.py`) | none |

**Blockers**

- Deja View and YOLO weights could not be downloaded on the build box (Hugging Face / GitHub
  releases blocked), so real-model inference is untested here. On the RX 5700 XT box run
  `scripts/setup_windows.ps1`, then `python -m recon_server --selftest <clip>` and record
  load/window ms in D-012 (Gate-A style). If DirectML fails: `--device cpu`, then TODO-120.
- Telemetry (D-000) still missing → positions are launch-relative, metres only with the
  pilot-entered altitude.

**Next**

- Gate-A numbers for Deja View on DirectML; tune `dvlt_image_size` / `dvlt_steps` / `window_frames`.
- One real flight clip end to end; fill `report.md` numbers into RESULTS.md.
- TODO-119 (aerial-trained detector) before field use.

---

## 2026-11-17 — T0 · Skeleton, contracts, debug IO

**Status:** done, with one blocked input (telemetry format — D-000).

**Files created**

- `core/settings.py` — 37-entry settings registry: `registry()`, `defaults()`, `describe()`,
  `validate()`; `SettingsError` on unknown keys, wrong types, or out-of-range values.
- `core/dataclasses.py` — frozen dataclasses `FlightSample`, `Frame`, `KeyframeResult`,
  `DepthResult`, `ScaleFit`, `Region`; six message types with `to_line` / `from_line` and the
  wire field `"class"` mapped to `class_name`.
- `core/geo.py` — `enu_from_llh`, `camera_rotation`, `build_rays`, `ray_ground_distance`
  (pure numpy; conventions in D-003).
- `core/debugio.py` — public surface: `RunFolder`, `create_run_folder`, `CsvAppender`,
  `TELEMETRY_COLUMNS`, `input_fingerprint`, `write_meta`, `png_gate`.
- `core/_run_folder.py` — private path helper split out to stay under the 200-line rule (D-009).
- `docs/DECISIONS.md` — D-000 (telemetry blocked) through D-009, plus Gate A/B/C definitions.
- `docs/TODO.md` — register seeded with TODO-101..118 and the standing debug rule.
- `pyproject.toml` — pytest (`[gpu]` marker, `pythonpath`), ruff, mypy config.
- `tests/test_contracts.py`, `tests/test_geo.py`, `tests/test_debugio.py`.
- `AGENTS.md` — progress-log rule.

**Verification (run from repo root, venv at `.venv/`)**

| Command | Result |
|---|---|
| `.venv/bin/ruff format core tests` | clean |
| `.venv/bin/ruff check core tests` | All checks passed |
| `.venv/bin/mypy core tests` | Success: no issues in 10 source files |
| `.venv/bin/pytest -q` | 40 passed in 0.10s |
| `grep -rn "import torch\|from torch" core tests` | clean |
| `wc -l core/*.py` | all files ≤ 200 lines |

**T0 checklist**

- [x] pytest green without GPU (ruff format + ruff check + mypy clean)
- [x] debugio creates the full §5.1 tree (test covers every directory)
- [x] ENU conversion round-trips a known coordinate (100 m north/east, 12.5 m up)
- [ ] telemetry format written in `docs/DECISIONS.md` **from the real sample** — BLOCKED
- [x] TODO register seeded with TODO-101..118
- [x] no torch import anywhere

**Blockers**

- No real telemetry CSV and no sample video exist in the repo or on the build machine. Per the
  T0 failure protocol and rule R8, no column names were invented. See `docs/DECISIONS.md`
  D-000 for the unblock action and the search evidence.

**Next**

- T1 (GPU proof) can start independently.
- T2 needs the drone team's real telemetry CSV plus the 10 s sample video; it records the
  format in D-000 before writing `ingest/telemetry.py`.
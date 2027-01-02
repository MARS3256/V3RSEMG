# AGENTS.md — V3R agent rules

V3R is a Blender 5.2 add-on (GPL-3.0-or-later) that turns live drone video into a 3D map
(Deja View multi-view reconstruction) with YOLO rescue targets (humans, animals, trees,
vehicles, boats) placed in it. The telemetry + height-map pipeline of the v2 plan remains the
documented alternative (D-010). Read `plans/architecture/V3R_System_Design_and_1_Week_Plan_v2.md`
for the design and `plans/architecture/V3R_Coding_Agent_Prompts.md` for the task cards.

Always search internet if something is broken. No guesswork. Pull the latest updated docs all
the time.

## Root folder structure (KEEP CLEAN)

Allowed top-level entries only:

```
AGENTS.md
.gitignore
.kilo/            (Kilo config - do not touch)
requirements.txt
data/             (input data only; samples live in data/samples/)
kaggle/           (all Kaggle kernels + metadata; no other code here)
logs/             (run logs only)
notebooks/        (Jupyter/Colab notebooks only)
output/           (ALL generated output; subfolders: out/, compare/, tsdf*, results/)
plan/             (planning docs only)
report/           (report + figures only)
src/              (package source: v3rsemg/ + entrypoint scripts)
utils/            (one-time / throwaway helper scripts only)
.venv/            (gitignored venv)
```

## Strict rules

1. **No new top-level folders.** Never create a folder directly under the repo root. If a new kind of file is needed, place it inside an existing allowed subfolder (or add it to AGENTS.md first).
2. **All generated output goes under `output/`.** Never write results, logs, meshes, frames, caches, or comparison data to `out/`, `out_compare/`, `out_tsdf*`, `results/`, or the root. Use `output/out`, `output/compare`, `output/tsdf*`, `output/results`.
3. **Kaggle stuff lives only in `kaggle/`.** Kernels, metadata json, push/collect helpers go in `kaggle/`. Do not create `kaggle_tsdf/` or any sibling `kaggle_*` folder.
4. **One-time / throwaway code goes in `utils/`.** Scripts like `check_urls.py`, `make_colab_nb.py`, `make_tsdf_notebook.py` belong in `utils/`, never at the root.
5. **Sample data goes in `data/samples/`.** Logs go in `logs/`.
6. **No `__pycache__`, `*.pyc`, `.cosmos.cache`, or `*.log` at root.** These are gitignored; clean them up after running code.
7. **Update path references.** `Config.out_dir` is `output/out`. Kaggle helpers write to `output/out` / `output/compare`. `collect.py` archives to `output/results`. `report/figures.py` reads from `output/`.
8. **Before creating any folder/file**, ask: does it fit one of the allowed subfolders above? If not, stop and update AGENTS.md first.

## Progress log (required)

Maintain `plans/progress.md` for every task card or meaningful work chunk.

1. **Append one entry** to `plans/progress.md`, newest entry at the top.
2. Each entry records: date, task id, status (`in progress` / `blocked` / `done`), files
   changed, the exact verification commands and their result, blockers, and the next step.
3. **Update it before you finish** the task, not in a separate summary message. If a task is
   blocked, the entry says what is missing and who/what unblocks it.
4. Keep entries factual and short. Do not put secrets, tokens, or large file dumps in them.
5. If the task changes a decision or threshold, add the entry to `docs/DECISIONS.md` first and
   link it from the progress entry.

## Where things live

- `docs/DECISIONS.md` — append-only decision log; every deviation from a task card goes here.
- `docs/TODO.md` — the unfinished-feature register (`TODO-1xx`), never faked in code.
- `plans/progress.md` — the chronological work log described above.

## Non-negotiables

- No `import torch` / `from torch` outside `recon_server/` (D-011). Detection is ONNX Runtime only;
  Deja View runs in the separate `recon_server` process. `tests/test_zones.py` enforces this.
- `core/`, `worker/` and `recon_server/` never import `bpy`; only `V3R/` (the add-on) touches Blender.
- Never invent missing input data. If the telemetry sample or video is absent, stop and record
  the blocker; do not fabricate column names or values.
- Run `ruff format`, `ruff check`, `mypy`, and `pytest` before calling a task done
  (`ruff format core worker recon_server tests`).
- **Every test run has a 60-second wall cap.** Any test that needs longer must fail fast (or skip)
  instead of hanging; a suite run must never block on one test. Set `pytest -x --timeout=60` or
  an equivalent per-test deadline, and treat a timeout as a failure to fix, not a retry.
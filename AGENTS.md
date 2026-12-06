# V3RSEMG - Project Rules & Folder Structure

Always search internet if something is broken. No guesswork. Pull the latest updated docs all the time.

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

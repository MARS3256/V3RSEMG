"""Generate a self-contained Colab notebook embedding the whole v3rsemg package."""
from __future__ import annotations

import glob
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "notebooks", "V3RSEMG_colab.ipynb")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


def writefile(path: str, content: str) -> dict:
    src = f"%%writefile {path}\n" + content
    if not src.endswith("\n"):
        src += "\n"
    return code(src)


def main() -> None:
    pkg_files = sorted(glob.glob(os.path.join(SRC, "v3rsemg", "**", "*.py"), recursive=True))
    cells = [
        md("# V3RSEMG — Colab (self-contained)\n\n"
           "Run all cells top-to-bottom. Upload `sample.mp4` when prompted (or set FRAMES).\n"
           "Unrestricted T4 (no 4 GB cap) for testing. Paste any error back.\n"),
        code("!pip install -q open3d scikit-image lpips trimesh point_cloud_utils faiss-cpu\n"
             "!pip install -q --ignore-requires-python git+https://github.com/ubc-vision/solv3r.git\n"
             "!git clone --depth 1 https://github.com/mweiherer/vksr.git /content/vksr\n"
             "!mkdir -p /content/v3rsemg/methods\n"
             "import sys\n"
             "sys.path.insert(0, '/content/vksr')\n"),
    ]
    for f in pkg_files:
        rel = os.path.relpath(f, SRC).replace("\\", "/")
        with open(f, encoding="utf-8") as fh:
            cells.append(writefile(rel, fh.read()))
    cells += [
        code("import sys\n"
             "sys.path.insert(0, '/content')\n"
             "import os\n"
             "FRAMES = os.environ.get('FRAMES', '')\n"
             "if not FRAMES:\n"
             "    if not os.path.isfile('/content/sample.mp4'):\n"
             "        from google.colab import files\n"
             "        up = files.upload()\n"
             "        for name in up:\n"
             "            os.rename(name, '/content/sample.mp4')\n"
             "    FRAMES = '/content/sample.mp4'\n"
             "print('frames =', FRAMES)\n"),
        code("from v3rsemg.config import Config\n"
             "from v3rsemg.pipeline import run_all\n"
             "cfg = Config(preset='t4')\n"
             "cfg.out_dir = '/content/out'\n"
             "cfg.cache_dir = '/content/cache/frames'\n"
             "methods = tuple(m for m in os.environ.get('METHODS', 'M4,M1,M3,M2').split(',') if m)\n"
             "print(cfg.summary(), methods)\n"
             "results, df = run_all(cfg, FRAMES, methods=methods, device='cuda', do_cap=False)\n"
             "df.to_csv('/content/ledger.csv', index=False)\n"
             "print(df.to_string())\n"),
        code("import pandas as pd\n"
             "print(pd.read_csv('/content/out/summary.csv').to_string())\n"
             "print(open('/content/out/results.json').read())\n"),
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.11"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
    print("wrote", OUT, "cells:", len(cells))


if __name__ == "__main__":
    main()
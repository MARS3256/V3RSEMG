"""Write the v3r interchange: a textured low-poly GLB + the Solv3R camera set,
conforming to the existing v3r bundle loader (and a legacy recon.npz for it).

out/
  manifest.json   {scene_id, emitter, method, face_budget, voxel_size, preset, live, ...}
  mesh.glb        textured low-poly mesh (atlas embedded -> single-file hot-reload)
  texture.png     the UV atlas (also embedded in the GLB; kept for v3r's sampler)
  cameras.json    [{fid, extrinsic(4,4 cam->world), K(3x3), width, height}]
  confidence.json [{fid, per_vertex_conf[]}]
  ledger.csv      the P1..P5 rows (v3r HUD)
  recon.npz       legacy: c2w, c2w_exit, K, depth, depth_conf (current v3r loader)
"""
from __future__ import annotations

import datetime
import json
import os

import numpy as np


def _write_glb(mesh, path: str) -> None:
    import open3d as o3d

    o3d.io.write_triangle_mesh(path, mesh, write_ascii=False, compressed=True)


def write_v3r(out_dir: str, *, method: str, cfg, mesh=None, texture=None,
              cameras=None, confidence=None, ledger_rows=None, legacy_npz=None,
              manifest_extra=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    manifest = dict(
        scene_id=os.path.basename(os.path.abspath(out_dir)),
        emitter="v3rsemg",
        method=method,
        face_budget=int(cfg.face_budget),
        voxel_size=float(cfg.voxel_size),
        preset=cfg.preset,
        cap_4gb=bool(cfg.cap_4gb),
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        live=method in ("M1", "M3", "M4"),
    )
    if manifest_extra:
        manifest.update(manifest_extra)

    if mesh is not None:
        _write_glb(mesh, os.path.join(out_dir, "mesh.glb"))
    if texture is not None:
        from PIL import Image

        Image.fromarray(np.asarray(texture, np.uint8)).save(os.path.join(out_dir, "texture.png"))
    if cameras is not None:
        with open(os.path.join(out_dir, "cameras.json"), "w") as fh:
            json.dump(cameras, fh)
    if confidence is not None:
        with open(os.path.join(out_dir, "confidence.json"), "w") as fh:
            json.dump(confidence, fh)
    if ledger_rows is not None:
        import pandas as pd

        pd.DataFrame(ledger_rows).to_csv(os.path.join(out_dir, "ledger.csv"), index=False)
    if legacy_npz is not None:
        np.savez_compressed(os.path.join(out_dir, "recon.npz"), **legacy_npz)

    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest
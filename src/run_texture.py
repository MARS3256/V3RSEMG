"""Full-resolution texture projection CLI (the final pipeline step).

Takes an existing low-poly mesh + the ORIGINAL full-resolution frames + the Solv3R
camera set, projects the full-res images onto the mesh, and writes a textured GLB.

Usage (from repo root, inside venv):
  python src/run_texture.py --mesh out/out/M4/mesh.glb \
      --frames out/frames --cameras out/out/M4/cameras.json \
      --out out/out/M4_fullres [--depth out/out/M4/depth.npy] [--angle 80]

--frames may be a directory of PNGs (00000.png, ...) or a video file.
--cameras is the cameras.json written by the pipeline (reduced-res K, cam->world).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v3rsemg.texture_project import emit_fullres  # noqa: E402


def _load_frames(frames: str) -> list[str]:
    if os.path.isdir(frames):
        return sorted(glob.glob(os.path.join(frames, "*.png")) +
                      glob.glob(os.path.join(frames, "*.jpg")))
    return [frames]


def _load_mesh(path: str):
    """Load a mesh via open3d, falling back to trimesh for newer GLBs."""
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(path)
    if len(m.triangles) == 0:
        import trimesh

        t = trimesh.load(path, force="mesh")
        m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(t.vertices, np.float64)),
            o3d.utility.Vector3iVector(np.asarray(t.faces, np.int64)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--angle", type=float, default=80.0)
    ap.add_argument("--depth-tol", type=float, default=0.10)
    a = ap.parse_args()

    import open3d as o3d

    mesh = _load_mesh(a.mesh)
    cams = json.load(open(a.cameras))
    paths = _load_frames(a.frames)
    n = min(len(paths), len(cams))
    paths, cams = paths[:n], cams[:n]
    bundle = [dict(fid=c.get("fid", i), extrinsic=c["extrinsic"], K=c["K"])
              for i, c in enumerate(cams)]
    info = emit_fullres(a.out, mesh, paths, bundle, method="fullres",
                        max_angle_deg=a.angle, depth_tol=a.depth_tol)
    print(f"[texture] {info}", flush=True)
    print(f"[texture] -> {a.out}/mesh.glb", flush=True)


if __name__ == "__main__":
    main()
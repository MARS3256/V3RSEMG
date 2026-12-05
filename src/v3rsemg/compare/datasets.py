"""Self-contained dataset loaders (official benchmarks) -> shared frame schema.

frames = [{fid,color(H,W,3)uint8,depth(h,w)f32,c2w(4,4),K(3,3)}]
gt = {c2w_gt, depth_gt, points_gt(N,3), mesh_gt, name}

Datasets (easy + explainable, matching Solv3R tables):
  7scenes  - pose + depth GT (ATE, reloc, AbsRel/delta1, point-cloud Chamfer)
  dtu      - mesh GT (Chamfer/F1) + official alignment
  tnt      - laser mesh GT (outdoor / drone proxy)
If a download/parse fails the cell raises -> the runner records it and tries another.
"""
from __future__ import annotations

import glob
import os
import tarfile
import zipfile

import numpy as np

DATA_DIR = os.environ.get("V3R_DATA", "/kaggle/working/data")


def _get(url: str, dst: str) -> str:
    import urllib.request

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    print(f"[data] download {url} -> {dst}", flush=True)
    urllib.request.urlretrieve(url, dst)
    return dst


def _unzip(src: str, dst: str) -> str:
    os.makedirs(dst, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        for m in z.namelist():
            if m.endswith("Thumbs.db") or "__MACOSX" in m:
                continue
            try:
                z.extract(m, dst)
            except Exception as e:
                print(f"[data] skip {m}: {e}", flush=True)
    return dst


def _untar(src: str, dst: str) -> str:
    os.makedirs(dst, exist_ok=True)
    with tarfile.open(src) as t:
        t.extractall(dst)
    return dst


# ------------------------------------------------------------------ 7-Scenes
SEVEN_K = np.array([[585.0, 0, 320.0], [0, 585.0, 240.0], [0, 0, 1.0]])
SEVEN_URL = "https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/{scene}.zip"


def load_7scenes(scene: str = "chess", max_frames: int = 48):
    # 1) attached Kaggle dataset (fast internal network, no Microsoft download)
    for cand in glob.glob(f"/kaggle/input/**/{scene}", recursive=True):
        if os.path.isdir(cand) and glob.glob(os.path.join(cand, "seq-*")):
            return _load_7scenes_dir(cand, scene, max_frames)
    # 2) download from Microsoft
    root = os.path.join(DATA_DIR, "7scenes")
    z = _get(SEVEN_URL.format(scene=scene), os.path.join(root, f"{scene}.zip"))
    _unzip(z, root)
    os.remove(z)  # free disk (Kaggle 20 GB cap)
    sdir = os.path.join(root, scene)
    for seqz in glob.glob(os.path.join(sdir, "seq-*.zip")):  # nested sequence zips
        _unzip(seqz, sdir)
        os.remove(seqz)
    return _load_7scenes_dir(sdir, scene, max_frames)


def _load_7scenes_dir(sdir: str, scene: str, max_frames: int):
    from PIL import Image

    frames, gt_c2w = [], []
    for seq in sorted(glob.glob(os.path.join(sdir, "seq-*"))):
        if not os.path.isdir(seq):
            continue
        for p in sorted(glob.glob(os.path.join(seq, "*.color.png")))[:max_frames]:
            if len(frames) >= max_frames:   # cap TOTAL frames (not per-sequence)
                break
            fid = len(frames)
            color = _read_png(p)
            depth = np.asarray(Image.open(p.replace(".color.png", ".depth.png"))).astype(np.float32) / 1000.0
            depth[depth > 65.0] = 0.0  # 7-Scenes invalid = 65535 mm
            c2w = np.loadtxt(p.replace(".color.png", ".pose.txt")).reshape(4, 4)
            frames.append(dict(fid=fid, color=color, depth=depth, c2w=c2w, K=SEVEN_K.copy()))
            gt_c2w.append(c2w)
        if len(frames) >= max_frames:
            break
    gt = dict(c2w_gt=np.stack(gt_c2w), depth_gt=np.stack([f["depth"] for f in frames]),
              points_gt=_gt_points(frames, stride=4), mesh_gt=None, name=f"7scenes-{scene}")
    return frames, gt


def _gt_points(frames, stride: int = 4):
    """Unproject GT depth+poses -> world point cloud (for Chamfer/NC/F1)."""
    chunks = []
    for f in frames:
        d, K, E = f["depth"], f["K"], f["c2w"]
        H, W = d.shape
        ys, xs = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
        z = d[ys, xs]
        ok = np.isfinite(z) & (z > 0)
        if not ok.any():
            continue
        x = (xs[ok] + 0.5 - K[0, 2]) / K[0, 0] * z[ok]
        y = (ys[ok] + 0.5 - K[1, 2]) / K[1, 1] * z[ok]
        pc = np.stack([x, y, z[ok]], -1)
        chunks.append(pc @ E[:3, :3].T + E[:3, 3])
    return np.concatenate(chunks) if chunks else None


# ------------------------------------------------------------------ DTU
DTU_BASE = "https://roboimagedata2.compute.dtu.dk/data/MVS"


def load_dtu(scan: str = "24", max_frames: int = 48):
    root = os.path.join(DATA_DIR, "dtu")
    sp = os.path.join(root, "SampleSet.zip")
    _get(f"{DTU_BASE}/SampleSet.zip", sp)
    _unzip(sp, root)
    mvs = os.path.join(root, "MVS Data")
    pts = _load_ply(os.path.join(mvs, "Points", "stl", f"stl{scan}_total.ply"))
    imgs = sorted(glob.glob(os.path.join(mvs, "image", "*.png")))[:max_frames]
    frames = []
    for i, p in enumerate(imgs):
        color = _read_png(p)
        H, W = color.shape[:2]
        K = np.array([[float(W) / 2, 0, W / 2], [0, float(H) / 2, H / 2], [0, 0, 1]])
        frames.append(dict(fid=i, color=color, depth=None, c2w=np.eye(4), K=K))
    gt = dict(c2w_gt=None, depth_gt=None, points_gt=pts, mesh_gt=None, name=f"dtu-scan{scan}")
    return frames, gt


# ------------------------------------------------------------------ Tanks & Temples
TNT_URL = "https://storage.googleapis.com/tanks-and-temples/{scene}.tar.gz"


def load_tnt(scene: str = "Truck", max_frames: int = 48):
    root = os.path.join(DATA_DIR, "tnt")
    t = _get(TNT_URL.format(scene=scene.lower()), os.path.join(root, f"{scene}.tar.gz"))
    _untar(t, root)
    base = os.path.join(root, scene)
    imgs = sorted(glob.glob(os.path.join(base, "images", "*.jpg")))[:max_frames]
    frames = []
    for i, p in enumerate(imgs):
        color = _read_png(p)
        H, W = color.shape[:2]
        K = np.array([[float(W) / 2, 0, W / 2], [0, float(H) / 2, H / 2], [0, 0, 1]])
        frames.append(dict(fid=i, color=color, depth=None, c2w=np.eye(4), K=K))
    gt_pts = None
    for cand in (os.path.join(base, f"{scene}_gt.ply"), os.path.join(base, "point_cloud.ply")):
        if os.path.isfile(cand):
            gt_pts = _load_ply(cand)
            break
    gt = dict(c2w_gt=None, depth_gt=None, points_gt=gt_pts, mesh_gt=None, name=f"tnt-{scene}")
    return frames, gt


# ------------------------------------------------------------------ helpers
def _read_png(path: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _load_ply(path: str):
    import open3d as o3d

    return np.asarray(o3d.io.read_point_cloud(path).points)


def load_usegeo(strip: str = "1", max_frames: int = 48):
    root = os.path.join(DATA_DIR, "usegeo")
    shares = {"1": "1gJRLdQ71", "2": "c4LlTkVjT", "3": "r4o1tdCNv"}
    token = shares.get(str(strip), "1gJRLdQ71")
    url = f"https://eostore.itc.utwente.nl:5001/sharing/{token}/download"
    zp = os.path.join(root, f"strip{strip}.zip")
    os.makedirs(root, exist_ok=True)
    if not os.path.exists(zp):
        import ssl
        import urllib.request

        print(f"[data] download UseGeo strip {strip} -> {zp}", flush=True)
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(urllib.request.Request(url), timeout=120, context=ctx) as r, open(zp, "wb") as f:
            f.write(r.read())
    _unzip(zp, root)
    base = os.path.join(root, f"strip{strip}")
    if not os.path.isdir(base):
        base = root
    imgs = sorted(glob.glob(os.path.join(base, "**", "*.jpg"), recursive=True))[:max_frames]
    frames = []
    for i, p in enumerate(imgs):
        color = _read_png(p)
        H, W = color.shape[:2]
        K = np.array([[W / 2.0, 0, W / 2.0], [0, H / 2.0, H / 2.0], [0, 0, 1]])
        frames.append(dict(fid=i, color=color, depth=None, c2w=np.eye(4), K=K))
    pts = None
    for cand in glob.glob(os.path.join(base, "**", "*.ply"), recursive=True):
        pts = _load_ply(cand)
        break
    gt = dict(c2w_gt=None, depth_gt=None, points_gt=pts, mesh_gt=None, name=f"usegeo-strip{strip}")
    return frames, gt


def load_uavff3d(*a, **k):
    raise NotImplementedError("UAVFF3D is on Baidu Netdisk (code 1234) - manual download; use UseGeo")


def get(name: str, scene: str, max_frames: int = 48):
    if name == "7scenes":
        return load_7scenes(scene, max_frames)
    if name == "dtu":
        return load_dtu(scene, max_frames)
    if name == "tnt":
        return load_tnt(scene, max_frames)
    if name == "usegeo":
        return load_usegeo(scene, max_frames)
    if name == "uavff3d":
        return load_uavff3d(scene, max_frames)
    raise ValueError(f"unknown dataset {name}")
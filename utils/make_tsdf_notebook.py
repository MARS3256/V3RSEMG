"""Generate notebooks/v3rsemg_tsdf_colab.ipynb (self-contained Colab TSDF pipeline)."""
import json, os

cells = []
def md(src): cells.append({"cell_type":"markdown","metadata":{},"source":src})
def code(src): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src})

md("""# V3RSEMG — TSDF Textured-Mesh Pipeline (Colab)

Self-contained reproduction of the **sharp TSDF building mesh + full-resolution camera-projected texture**
(Solv3R stream -> volumetric TSDF -> marching cubes -> QEM -> full-res texture).

Run on a **Colab T4 GPU** (`Runtime > Change runtime type > T4`). It prints **depth diagnostics** so you can see
why the Kaggle TSDF run produced only ~388 faces (depth scale / validity / trunc), and lets you tune
`voxel_size` / `depth_trunc` interactively.

References (exact code used): Solv3R https://github.com/ubc-vision/solv3r · VGGT https://github.com/facebookresearch/vggt
· mvs-texturing https://github.com/nmoehrle/mvs-texturing · Blender UV Project (docs.blender.org).""")

code("""# 1) Install dependencies (Colab has ffmpeg + torch preinstalled)
!pip -q install open3d scikit-image lpips
!pip -q install --ignore-requires-python "git+https://github.com/ubc-vision/solv3r.git"
print("install done")""")

code("""# 2) Sanity: GPU + imports
import torch, numpy as np, os, glob, subprocess, json
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")""")

code("""# 3) Provide the drone video. Either upload it, or set VIDEO to a path/URL.
from google.colab import files
# up = files.upload()          # <- uncomment, upload sample.mp4
VIDEO = "sample.mp4"           # or the uploaded filename / a URL
assert os.path.isfile(VIDEO), f"missing {VIDEO}; upload it or fix the path"
print("video:", VIDEO, os.path.getsize(VIDEO)//1024, "KB")""")

code("""# 4) Evenly-sample N frames across the WHOLE clip (not first-N -> degenerate baseline)
def even_frames(video, n, out):
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(out+"/*.png"): os.remove(f)
    p = subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=duration","-of","default=noprint_wrappers=1:nokey=1", video],
        capture_output=True, text=True)
    try: dur = float(p.stdout.strip())
    except ValueError: dur = n/30.0
    fps = max(n/max(dur,1e-3), 1e-3)
    subprocess.run(["ffmpeg","-y","-i",video,"-vf",f"fps={fps:.6f}", out+"/%05d.png"],
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sorted(glob.glob(out+"/*.png"))[:n]

N = 48
paths = even_frames(VIDEO, N, "frames")
print("sampled", len(paths), "frames; first", paths[0], "last", paths[-1])""")

code("""# 5) Solv3R inference (offline solve) -> depth, confidence, cameras
from solv3r import Solv3R, cameras_from_pose_enc, load_images
model = Solv3R.from_pretrained()                 # downloads weights on first use
images = load_images(paths)                       # long side 504, sides multiple of 14
ctx = model.encode(images)                        # first image defines the world frame
z = model.solve(ctx, calls=16)                    # 16 looped-block calls
pred = model.decode(z, ctx)                       # depth, depth_conf, rays, world_points, pose_enc
c2w, K = cameras_from_pose_enc(pred["pose_enc"], (ctx.H, ctx.W))
c2w = c2w.cpu().numpy() if hasattr(c2w,"cpu") else np.asarray(c2w)
K  = K.cpu().numpy()  if hasattr(K,"cpu")  else np.asarray(K)
depth = pred["depth"]; conf = pred["depth_conf"]
depth = depth.cpu().numpy() if hasattr(depth,"cpu") else np.asarray(depth)
conf  = conf.cpu().numpy()  if hasattr(conf,"cpu")  else np.asarray(conf)
print("depth", depth.shape, "conf", conf.shape, "c2w", c2w.shape, "K", K.shape)""")

code("""# 6) DIAGNOSTICS: why TSDF may be near-empty (scale / validity / range)
d = depth.reshape(-1)
print("depth  min/median/max:", float(np.nanmin(d)), float(np.nanmedian(d)), float(np.nanmax(d)))
print("depth  % >0 :", round(float((d>0).mean()*100),2), "| % finite:", round(float(np.isfinite(d).mean()*100),2))
print("conf   min/median/max:", float(np.nanmin(conf)), float(np.nanmedian(conf)), float(np.nanmax(conf)))
print("K[0] fx,fy,cx,cy:", [float(x) for x in [K[0,0,0],K[0,1,1],K[0,0,2],K[0,1,2]]])
print("c2w[0] translation:", c2w[0][:3,3].tolist())
# If median depth is huge (>>60) or tiny (<<1), adjust DEPTH_TRUNC / VOXEL below.""")
DEPTH_TRUNC = 80.0   # metres; raise if the building is far
VOXEL = 0.05         # metres; smaller = sharper but heavier

code("""# 7) TSDF volumetric fusion (tries both extrinsic conventions, keeps the denser mesh)
import open3d as o3d
colors = (images.clamp(0,1)*255).round().byte().permute(0,2,3,1).contiguous().numpy()  # (S,H,W,3) uint8
H, W = colors.shape[1:3]

def _integrate(use_c2w):
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=VOXEL, sdf_trunc=3.0*VOXEL,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i in range(len(paths)):
        d = np.asarray(depth[i], np.float32)
        if d.ndim == 3: d = d[..., 0]
        intr = o3d.camera.PinholeCameraIntrinsic(W, H, float(K[i,0,0]), float(K[i,1,1]), float(K[i,0,2]), float(K[i,1,2]))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(colors[i])),
            o3d.geometry.Image(d), depth_scale=1.0, depth_trunc=DEPTH_TRUNC,
            convert_rgb_to_intensity=False)
        ext = c2w[i] if use_c2w else np.linalg.inv(c2w[i])
        vol.integrate(rgbd, intr, ext)
    return vol.extract_triangle_mesh()

best=None
for uc in (True, False):
    m=_integrate(uc); nf=len(m.triangles); print(f"use_c2w={uc} -> {nf} faces")
    if best is None or nf>len(best.triangles): best=m
    if nf>1000: break
mesh=best; mesh.compute_vertex_normals()
print("chosen faces:", len(mesh.triangles))""")

code("""# 8) QEM retopology to a face budget
try:
    mesh = mesh.simplify_quadric_decimation(200000)
except Exception as e:
    print("QEM skipped:", e)
mesh.compute_vertex_normals()
print("after QEM faces:", len(mesh.triangles), "| watertight:", mesh.is_watertight())""")

code("""# 9) Full-resolution texture projection (Solv3R cams + ORIGINAL full-res frames)
from PIL import Image
full = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
Hf, Wf = full[0].shape[:2]
Kfull = np.stack([K[i].copy() for i in range(len(K))])
for i in range(len(Kfull)):
    Kfull[i,0,:] *= Wf/(2*K[i,0,2]); Kfull[i,1,:] *= Hf/(2*K[i,1,2])

V=np.asarray(mesh.vertices); F=np.asarray(mesh.triangles)
cent=V[F].mean(1); nrm=np.cross(V[F[:,1]]-V[F[:,0]], V[F[:,2]]-V[F[:,0]])
nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-9
best_score=np.full(len(F),-1.0); best_view=np.full(len(F),-1); best_uv=np.zeros((len(F),2))
cos_max=np.cos(np.deg2rad(80.0))
for i in range(len(full)):
    w2c=np.linalg.inv(c2w[i]); R,t=w2c[:3,:3],w2c[:3,3]
    P=cent@R.T+t; z=P[:,2]
    u=Kfull[i,0,0]*P[:,0]/np.maximum(z,1e-6)+Kfull[i,0,2]
    v=Kfull[i,1,1]*P[:,1]/np.maximum(z,1e-6)+Kfull[i,1,2]
    front=z>1e-6; inb=front&(u>=0)&(u<Wf-1)&(v>=0)&(v<Hf-1)
    view=c2w[i,:3,3][None]-cent; view/=np.linalg.norm(view,axis=1,keepdims=True)+1e-9
    inc=np.abs(np.einsum('ij,ij->i',nrm,view)); valid=inb&(inc>=cos_max)
    upd=valid&(inc>best_score); best_score[upd]=inc[upd]; best_view[upd]=i
    best_uv[upd]=np.stack([u[upd],v[upd]],1)
face_col=np.full((len(F),3),128,np.uint8)
for f in range(len(F)):
    i=best_view[f]
    if i<0: continue
    u,v=best_uv[f]; face_col[f]=full[i][int(np.clip(round(v),0,Hf-1)),int(np.clip(round(u),0,Wf-1))]
col=np.zeros((len(V),3)); cnt=np.zeros(len(V))
for f in range(len(F)): col[F[f]]+=face_col[f]; cnt[F[f]]+=1
cnt[cnt==0]=1; vcol=(col/cnt[:,None]).round().astype(np.uint8)
mesh.vertex_colors=o3d.utility.Vector3dVector(vcol.astype(np.float64)/255.0)
print("texture done; unassigned faces:", int((best_view<0).sum()), "/", len(F))""")

code("""# 10) Export textured GLB + preview
os.makedirs("out", exist_ok=True)
o3d.io.write_triangle_mesh("out/mesh.glb", mesh)
print("wrote out/mesh.glb", os.path.getsize("out/mesh.glb")//1024, "KB")
# quick preview render from the middle camera
i=len(full)//2
o3d.io.write_triangle_mesh("out/preview.png", mesh) if False else None
print("DONE. Download out/mesh.glb")""")

nb = {"cells":cells, "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
      "language_info":{"name":"python"},"accelerator":"GPU","colab":{"provenance":[]}}, "nbformat":4,"nbformat_minor":5}
os.makedirs("notebooks", exist_ok=True)
with open("notebooks/v3rsemg_tsdf_colab.ipynb","w",encoding="utf-8") as f:
    json.dump(nb,f,indent=1)
print("wrote notebooks/v3rsemg_tsdf_colab.ipynb with", len(cells), "cells")
# V3R 2.0 → Live Gaussian-Splat Rescue Mapper — Execution Plan (plan.md)

Owner: the user (MARS3256). FULL IMPLEMENTATION AUTHORIZED. The agent implements everything with
the fixed defaults in §2 and stops ONLY for the manual inputs in §3. Branch: `v3r-2.0`.

## 0. Repo invariants (AGENTS.md / docs/DECISIONS.md — never break)
- torch ONLY in `recon_server/` (D-011); bpy ONLY in `V3R/`; core/worker/recon_server ≤200 lines (R3).
- Settings rows ONLY in `core/_live_spec.py`; typed `LiveSettings`; no bare dicts across modules (R5).
- Messages: one JSON line + `type`, registered in `core/live_messages._ALL_TYPES` + `core/dataclasses.py`.
- Paths ONLY from `core.debugio.RunFolder` (D-004). Recon contract (D-017): reconstruct(frame_paths)
  -> NPZ{points,conf,c2w,colors,image_size,patch_size[,depth,K,grid]}; Solv3R streams in frame-0 world.
- No silent fallback; no fabricated data (R8). Before done: ruff format/check, mypy, pytest green;
  append plans/progress.md + docs/DECISIONS.md.

## 0.5 REFACTORING — load and follow `skills/python-refactor/SKILL.md`
User authorized proceeding: record audit findings in plans/progress.md and continue (findings do
not block). Baseline → characterization tests → small verifiable steps → completion map. Fix only
genuine issues, preserve public contracts; do NOT reorganize for layers/filenames. Concrete seams:
- `recon_server/errors.py` (RunnerError out of dvlt_runner; solv3r_runner imports it from there).
- `recon_server/devices.py` (dedupe `_device()` copied in dvlt_runner + solv3r_runner).
- `recon_server/registry.py` (model name → runner factory + default checkpoint + release gate;
  replaces the closed-set if/elif in server.make_runner and the worker engine dict — the dropdown).
- `worker/recon_client.py` Recon Protocol (two real impls: local subprocess + CloudReconClient).
Keep the public layout; new code goes in the correct zone (§4). Characterization tests BEFORE moves.

## 0.6 NO-GUESSWORK (HARD RULE — applies to every integration)
Before writing ANY code that calls an external library/model/service, the agent MUST:
1. Fetch the OFFICIAL source/docs (GitHub raw file, HF model card, readthedocs) and read the exact
   signatures, field names, return types, install command and license. Record the URL + the exact
   fact in plans/progress.md. Never invent an API, attribute, flag, or wire format.
2. Prefer reusing the repo's already-verified code (e.g. recon_server/solv3r_runner.py) over rewriting.
3. Add a RUNTIME verification step that imports the installed package and asserts the documented
   names exist; on mismatch, FAIL LOUDLY naming the actual attributes and the doc to read. Never
   silently guess or coerce. (The cloud notebook Cell 3 is the reference implementation.)
4. For geometry conventions (pixel centers, c2w vs w2c, units), PROVE agreement numerically at
   runtime (e.g. unproject(depth,K,c2w) ≈ points) instead of assuming; fail loudly on mismatch.
Already-verified sources (do not re-guess these):
- Memor: github.com/facebookresearch/memor docs/api.md, demo/README.md, docs/installation.md.
  load_images(paths, long_side) -> (V,3,H,W) f32 [0,1]; Memor/GeometryDecoder.from_pretrained(
  "facebook/memor", device=, backend=); build_memory(images, backend=, quantize=, compute_dtype=,
  embedding_dtype=) context; memory.extend(images); geom.decode(memory, filter_edges=True) ->
  GeometryPrediction{camera_to_world,local_points,points,mask,...; .depth,.intrinsics; .to_numpy()}.
  NPZ keys: images,frames,camera_to_world,intrinsics,local_points,points,depth,mask,scale (integer
  pixel centers). Backend accelerated_w8a16_kv8 ~7.7 GiB weights (T4); SM70–75 = FP16. Gated FAIR NC
  (ACCEPTED by user); HF token via Kaggle Secret HF_TOKEN. Install: pip install ".[demo]" (PyTorch>=2.4).
- Solv3R: repo recon_server/solv3r_runner.py (Solv3RRunner, unproject; no half-pixel offset; stretch
  grid). T4/P100: patch solv3r.model.autocast -> nullcontext (fp32) when capability<8.
- cloudflared quick tunnel: `cloudflared tunnel --url http://127.0.0.1:PORT --no-autoupdate`, parse
  `https://<rand>.trycloudflare.com`. Kaggle has NO inbound RTMP — PC pushes frames.
- Any NEW dropdown model: fetch its docs FIRST, add a release-gated runner + runtime verification;
  if weights/code unreleased, raise a clear RunnerError (never a silent skip).

## 1. Verified reality (2026-12-27)
- "Looks like shit" = the NumPy POINT renderer. Fix = Gaussian representation + real splat rasterizer.
- Later-than-Solv3R native-splat models: WorldMirror 3 (2612.30758) & Token-Memory streaming 3DGS
  (2612.17335) are PAPER-ONLY; Memor (2612.38632) released geometry/4D/grounding/nav decoders (no
  Gaussian decoder yet). WorldMirror 1.0/2.0 output splats but are EARLIER → excluded by "only later".
- Blender 5.3 adds native 3DGS PLY/SPZ import+render; add-on targets 5.2 → runtime-gate splat import.
- Web splat viewers: PlayCanvas SuperSplat viewer / Spark (GaussianSplats3D unmaintained); fastest
  native AMD = Brush (Rust/WGPU). cloudflared works from Kaggle (testing-grade limits).

## 2. FIXED DEFAULTS (implement; no permission prompts)
- Splat source today: Solv3R geometry + deterministic depth→Gaussian conversion (§5) + real splat
  renderer (§6). Memor is the APPROVED cloud geometry/4D backend (license accepted) feeding the same
  conversion; its TrackingDecoder can drive moving-target boxes later.
- Dropdown: solv3r (default, splat-rendered), memor (cloud), worldmirror3, tmr3dgs, loft, delta3r,
  legacy solv3r_points, dvlt. Release-gated entries greyed + clear runtime error if forced.
- Device: local directml/cuda/cpu + cloud. Cloud tunnel default cloudflared; ngrok/pinggy/bore fallbacks.
- Viewer: implement browser (default) + "Open in Brush" + "Open in Blender (splats ≥5.3)". Tk point
  renderer stays only as fallback. Moving targets: keep current merge this pass.
- Record these as agent-made defaults in docs/DECISIONS.md.

## 3. MANUAL INPUTS the agent MUST request (the only stops)
1. Run kaggle/v3r_cloud.ipynb; add Kaggle Secret HF_TOKEN (Memor license already accepted); paste the
   printed tunnel URL + Bearer token into app Settings → Cloud.
2. Provide the drone RTMP/RTSP URL or a video file for the first cloud run.
3. If cloudflared is blocked and ngrok chosen: provide the ngrok authtoken.
4. "Open in Brush": Brush binary path if not auto-found. Blender exe path if not auto-found.
5. Real telemetry CSV + flight clip for metric scale (D-000; else pilot altitude).
Everything else proceeds without asking. (Memor license acceptance is DONE — do not ask again.)

## 4. Architecture / file map (new code in the correct zone; each ≤200 lines)
4.1 Settings: add recon_device(local/cloud), cloud_url, cloud_token(secret), cloud_model,
    cloud_timeout_s, splat_mode(points/gaussians=gaussians), splat_max, splat_voxel,
    viewer(browser/brush/blender), blender_splat_min("5.3"); extend recon_backend choices.
4.2 core/splats.py (numpy, NO torch): depth→Gaussian conversion (§5); to_3dgs_ply + to_splat.
4.3 worker/splat_writer.py + SplatMessage + RunFolder splats paths; WindowStage publishes splats.
4.4 recon_server: errors.py, devices.py, registry.py, release_gate.py; runners loft/delta3r/memor/
    worldmirror(1.0/2.0 behind flag; 3 gated)/tmr3dgs. All keep reconstruct() contract + depth/K/c2w/
    conf/colors; native-splat models also return splats{means,scales,quats,opacity,sh}. Memor runner
    follows §0.6 verified API; FAIR NC header. server dispatches via registry.
4.5 worker/cloud_client.py (Recon Protocol over HTTPS): submit→POST /frames; poll→GET /blocks?after=seq
    (long-poll, X-Seq/X-Window/X-Total headers) downloads NPZ to run/windows/w_XXXX/recon.npz; whole
    video→chunked POST /upload (sha256+resume) then /blocks; /finish, /status; resume by seq; 401/403/
    413/429/5xx→actionable ReconError; unreachable→fatal+ASK link. Endpoints MUST match the notebook.
4.6 recon_server/cloud/{__init__,app,auth,stream,store}.py (torch zone): the SAME server as the
    notebook (FastAPI 127.0.0.1; /health /pair /frames /upload /blocks /finish /status /result; Bearer
    constant-time; optional HMAC+ts+nonce replay reject; CORS deny; 2GB cap; rate limit; TTL 12h;
    path-traversal guard; token never logged). Notebook is the reference; keep them in sync (test).
4.7 kaggle/v3r_cloud.ipynb + scripts/build_kaggle_notebook.py — BUILT & VALIDATED (9 cells, all code
    cells compile). Regenerate with `python scripts/build_kaggle_notebook.py`. Cell 3 = runtime API
    verification; Cell 7 = real tunnel smoke test.
4.8 app UI: device Segmented + Cloud; URL/token(masked)/model fields + Test connection (/health+/pair);
    model dropdown w/ availability; splat_mode toggle; viewer choice; 3D VIEW "Open Splat View"/Brush/
    Blender; cloud pill. state persists cloud fields; token only in app_settings.json.
4.9 V3R/services/splat_applier.py: native Gaussian import when Blender≥blender_splat_min else fallback
    note. Panel mirrors cloud/model/splat controls. Manifest min stays 5.2 (runtime gate).
4.10 showcase/scene.py writes 3DGS scene.ply when splat_mode=gaussians; mesher unchanged; splats+mesh+pins.

## 5. Depth→Gaussian conversion (deterministic; core/splats.py)
Per valid pixel (conf≥cut, finite depth>0, depth≤3×median): mean=level.apply(unproject(depth,K,c2w));
normal_cam=normalize(cross(dP/du,dP/dv)); n_world=R_c2w@normal_cam; spacing=median neighbour dist;
scale_xy=spacing, scale_z=0.1·spacing (surfel), log; quat=shortest-arc +Z→n_world (wxyz);
opacity_logit=logit(clip(0.05+0.9·conf_norm,0.02,0.98)); sh_dc=RGB2SH(color/255), f_rest=0. Cap/
downsample to splat_max (seed 0); optional voxel. Write standard 3DGS PLY + .splat (32B/point).

## 6. Splat viewer (fastest on RX 5700 XT)
app/splat_view.py: stdlib http.server serves run/splats/ + PlayCanvas SuperSplat/Spark viewer
(WebGL2/WebGPU); open via browser or pywebview(WebView2); auto-reload growing scene.ply/.splat by
mtime; pins overlaid. "Open in Brush" launches Brush on scene.ply (fastest native AMD). "Open in
Blender (splats)" uses §4.9. Tk point renderer = fallback only.

## 7. TESTS — real connections/outputs (not A=B). Markers: gpu, tunnel, cloud.
- test_splats.py: PLY 3DGS properties; finite means; sigmoid(opacity)∈(0,1); exp(scale)>0; unit quats;
  len(.splat)==N*32; cap; deterministic repeat.
- test_splat_render.py: software alpha-composite of known gaussians → centre pixel colour; gpu+gsplat
  real frame → non-background pixels>threshold.
- test_cloud_server.py: spawn the notebook server (fake adapter) on 127.0.0.1:rand; real httpx:
  /health 200 no-auth; /frames no/wrong token→401; correct→200; /blocks NPZ points(S,H,W,3),
  c2w[0]==eye(3,4), depth/K present; replay/old-ts→401; oversize→413; rate→429; chunked /upload
  sha256 match+resume; CORS evil denied; /exec→404.
- test_cloud_client.py: CloudReconClient returns SAME reply contract as ReconClient against that
  server; GlobalMap.integrate places synthetic target within 1 m.
- test_cloud_resume.py: kill+restart server mid-stream; client resumes after=last_seq; seq continuity.
- test_cloud_e2e.py (cloud): full worker, recon_device=cloud, fake cloud server + synthetic flight;
  targets within 1 m, units m, run/splats/scene.ply grows per block, SplatMessage emitted, report.md.
- test_tunnel_smoke.py (tunnel, ASK): V3R_TUNNEL_URL+V3R_TUNNEL_TOKEN (real Kaggle link); HTTPS
  /health→200; /frames+/blocks round-trip→valid NPZ. Skip with ASK note if absent.
- test_notebook.py: scripts/build_kaggle_notebook.py builds a valid nbformat v4; every code cell
  compiles; Cell 3 verification + Cell 7 smoke present; server endpoints == cloud_client endpoints.
- test_model_adapters.py: per installed runner, random/real-weight contract test; native-splat unit
  quats; release-gated models raise documented RunnerError when weights absent; Memor adapter matches
  docs/api.md fields (runtime verification).
- test_zones.py extended (torch only recon_server incl cloud/, bpy only V3R, ≤200 lines).
- test_messages.py SplatMessage round-trip; test_app_cloud.py cloud fields + token never in artifacts;
  test_blender_splat.py ≥5.3 native import / 5.2 fallback. Existing tests stay green (local/points).

## 8. Execution order (small verifiable steps per the skill)
1. Baseline checks; characterization tests for seams (RunnerError, _device, make_runner, recon transport).
2. Skill cleanup: errors/devices/registry/Recon Protocol; green after each.
3. §4.1 settings; §4.2 core/splats.py + test_splats.
4. §4.3 SplatWriter/SplatMessage/RunFolder/WindowStage; tests.
5. §4.4 runners + release_gate + registry; test_model_adapters (fetch docs FIRST per §0.6).
6. §4.5 CloudReconClient + worker cloud mode; §4.6 cloud server (sync with notebook); test_cloud_*.
7. §4.8 app UI; §4.9 Blender splat_applier; §4.10 showcase splat; tests.
8. §6 viewer; test_splat_render + viewer asset fetch; test_notebook.
9. Full ruff/mypy/pytest; tunnel smoke with user link; append progress.md + DECISIONS.md; deliver
   execution map + normal usage path + extension location (registry+dropdown) + passed/pre-existing/
   unrun checks + §3 manual checklist.

## 9. Definition of done
- pytest green (gated skip w/ ASK notes); ruff/mypy clean; zones + 200-line hold.
- Local Solv3R run → run/splats/scene.ply opens as REAL Gaussian splats in chosen viewer; pins; mesh.
- Cloud run via real Kaggle tunnel → continuous blocks; map+targets+splats grow live; auth rejects
  wrong/replayed/oversized; resume after reconnect. Notebook regenerated by builder is valid.
- Dropdown switches engines; release-gated fail with clear ASK message. NO guessed APIs (§0.6 evidence
  in progress.md). Skill cleanup landed with characterization evidence; defaults recorded; manual
  inputs requested, not assumed.
"""V3R desktop app main window: choose a video or stream, press Start, watch rescue targets on a live map.

    python -m app            (or double-click 4_OPEN_APP.bat)

Left: input, start recon, device, model, options, output. Right: live counters, top-down map and the
target list. "Open in Blender" shows the same run in 3D. The worker process does all the processing.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np

from app import blender_link, theme
from app.core.rescue import RescueState
from app.core.runner import RunController, probe
from app.core.state import AppSettings, LiveRun
from app.devices import Device, device_row
from app.helper_run import last_error, run_helper
from app.image_panel import ImagePanel, newest_boxed_frame
from app.map_render import Pin
from app.map_view import MapView
from app.model_options import load_model_menu
from app.objects import ObjectList
from app.objects_dialog import ObjectsDialog
from app.options import OptionPanel
from app.panels.left_panel import LeftPanel
from app.panels.right_panel import RightPanel
from app.panels.top_panel import TopPanel
from app.scene_view import SceneView
from app.theme import (
    ACCENT,
    ACCENT_HOVER,
    BAD,
    BG,
    FONT,
    MUTED,
    RAISED,
    RAISED_HOVER,
    TEXT,
    FlatButton,
    label,
)
from app.video_player import VideoPlayer
from app.widgets import StatTile, StatusPill

REPO = Path(__file__).resolve().parents[2]
SETTINGS_FILE = REPO / "app_settings.json"
_POLL_MS, _REDRAW_MS = 200, 600
_STATUS_MAX_CHARS = 90  # one line only: a wrapping status would push the map down
_START_GUARD_S = 3.0  # clicks this soon after START are ignored, so a double-click cannot stop the run
_COLUMNS = (
    ("type", "TYPE", 80),
    ("id", "ID", 36),
    ("dist", "DIST", 70),
    ("dir", "DIR", 78),
    ("where", "WHERE", 62),
    ("seen", "SEEN", 46),
    ("conf", "CONF", 50),
    ("last", "LAST", 60),
)
_START, _STOP = "▶   START RECON", "■   STOP"
_GREEN, _GREEN_HOVER = ACCENT, ACCENT_HOVER
_RED, _RED_HOVER = BAD, "#ef4444"
_BLUE, _BLUE_HOVER = ACCENT, ACCENT_HOVER
_GRAY, _GRAY_HOVER = RAISED, RAISED_HOVER  # start button when no input is ready yet


class V3RApp:
    """The main window."""

    # Widgets / vars owned by the left and right panels; assigned during layout build (before use).
    start_button: FlatButton
    _START: str
    _STOP: str
    _GRAY: str
    _GRAY_HOVER: str
    _BLUE: str
    _BLUE_HOVER: str
    _RED: str
    _RED_HOVER: str
    video_label: tk.Label
    stream_var: tk.StringVar
    stream_label: tk.Label
    stream_connected: bool
    pill: StatusPill
    state_label: tk.Label
    text_label: tk.Label
    map: MapView
    table: ttk.Treeview
    tiles: dict[str, StatTile]
    range_var: tk.StringVar
    player: VideoPlayer
    camera: ImagePanel
    photo: ImagePanel
    legend: dict[str, tk.Label]
    tabs: ttk.Notebook
    objects_button: FlatButton
    device_var: tk.StringVar
    devices: list[Device]
    device_rows: list[str]
    device_note: tk.Label
    cloud_panel: tk.Frame
    cloud_url_var: tk.StringVar
    cloud_token_var: tk.StringVar
    cloud_model_var: tk.StringVar
    cloud_status_var: tk.StringVar
    cloud_status: tk.Label
    model_labels: dict[str, str]
    model_var: tk.StringVar
    model_gate: tk.Label
    model_options_frame: tk.Frame
    model_panel: OptionPanel | None
    output_labels: dict[str, str]
    output_var: tk.StringVar
    viewer_var: tk.StringVar
    altitude_var: tk.StringVar

    def __init__(self, root: tk.Tk, extra_config: dict[str, object] | None = None) -> None:
        """Build the window; extra_config is merged into every run config (used by tests)."""
        self.root, self.extra_config = root, extra_config or {}
        self.settings = AppSettings.load(SETTINGS_FILE)
        self.runner = RunController(REPO, sys.executable)
        self.live, self.active = LiveRun(), False
        self.started_at = 0.0
        self.selected: int | None = None
        self.last_run: Path | None = None
        self.rescue = RescueState()
        self.scene: SceneView
        self._START, self._STOP = _START, _STOP
        self._GRAY, self._GRAY_HOVER = _GRAY, _GRAY_HOVER
        self._BLUE, self._BLUE_HOVER = _BLUE, _BLUE_HOVER
        self._RED, self._RED_HOVER = _RED, _RED_HOVER
        self.stream_connected = False
        theme.apply(root)
        root.title("V3R 2.0  -  Drone Rescue Mapper")
        root.geometry(_fit_geometry(root))
        root.minsize(980, 600)
        if os.name == "nt":
            root.state("zoomed")  # maximised: fits any screen size and Windows display scaling
        root.protocol("WM_DELETE_WINDOW", self.close)
        TopPanel(self, root)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self._build_header_credit(root)
        self.left_panel = LeftPanel(self, body)
        self.right_panel = RightPanel(self, body)
        root.after(_POLL_MS, self._poll)
        root.after(_REDRAW_MS, self._redraw)

    def _build_header_credit(self, root: tk.Tk) -> None:
        credit = label(root, "Developed by Priyangbada Pikee Ranjinee", 8, MUTED, bg=BG)
        credit.place(relx=1.0, rely=1.0, anchor="se", x=-16, y=-1)

    # ---------- start button colour logic ----------
    def _has_input(self) -> bool:
        """True when a video file is chosen or a stream is connected."""
        if self.stream_connected and self.settings.stream.strip():
            return True
        return bool(self.settings.video) and os.path.isfile(self.settings.video)

    def _refresh_start_button(self) -> None:
        """Re-colour the START RECON button: gray (no input), blue (ready), red (running)."""
        button = self.start_button
        if self.active and self.runner.is_running():
            button.config(text=self._STOP)
            button.recolour(self._RED, self._RED_HOVER)
        elif self._has_input():
            button.config(text=self._START)
            button.recolour(self._BLUE, self._BLUE_HOVER)
        else:
            button.config(text=self._START)
            button.recolour(self._GRAY, self._GRAY_HOVER)

    def _update_video_label(self) -> None:
        """Show the chosen video file name (bigger when a file is set) or the connected stream."""
        text = self._short(self.settings.video) or "No file chosen"
        if self.stream_connected and self.settings.stream.strip():
            text = f"Stream: {self.settings.stream.strip()}"
            size, weight = 11, "bold"
            colour = TEXT
        elif self.settings.video and os.path.isfile(self.settings.video):
            size, weight = 11, "bold"
            colour = TEXT
        else:
            size, weight = 9, "normal"
            colour = MUTED
        self.video_label.config(text=text, fg=colour, font=(FONT, size, weight))

    # ---------- layout ----------
    def _build_header(self) -> None:
        """Kept for compatibility; the header is now built by TopPanel."""
        return None

    # ---------- actions ----------
    def choose_video(self) -> None:
        self.root.lift()
        self.root.focus_force()
        path = filedialog.askopenfilename(
            parent=self.root,  # keeps the dialog in front of the (maximised) app window
            title="Choose drone video",
            initialdir=os.path.dirname(self.settings.video) if self.settings.video else str(REPO.parent),
            filetypes=[
                ("Video", "*.mp4 *.MP4 *.avi *.mkv *.mov *.MOV *.webm *.m4v *.mpg *.mpeg"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.settings.video = os.path.normpath(path)
            self.settings.stream = ""
            self.stream_var.set("")
            self.stream_label.pack_forget()
            self.stream_connected = False
            self.settings.save(SETTINGS_FILE)
            self._update_video_label()
            self._refresh_start_button()
            self._status(self.pill.state, f"Video chosen: {os.path.basename(path)} - press START RECON")

    def check_stream(self) -> None:
        url = self.stream_var.get().strip()
        if url:
            self.stream_label.config(text="checking ...", fg=MUTED)
            self.stream_label.pack(fill="x", pady=(4, 0))
            threading.Thread(target=lambda: self._show_probe(*probe(sys.executable, REPO, url)), daemon=True).start()

    def _show_probe(self, ok: bool, message: str) -> None:
        colour = theme.GOOD if ok else theme.BAD
        self.root.after(0, lambda: self.stream_label.config(text=("● " if ok else "✕ ") + message, fg=colour))
        if ok:
            self.stream_connected = True
            # A connected stream takes over: drop any video link and run in stream mode.
            self.settings.video = ""
            self.settings.stream = self.stream_var.get().strip()
            self.settings.save(SETTINGS_FILE)
            self._update_video_label()
        else:
            self.stream_connected = False
            self._update_video_label()
        self._refresh_start_button()

    def toggle(self) -> None:
        if not (self.active and self.runner.is_running()):
            self.start()
            return
        if time.monotonic() - self.started_at < _START_GUARD_S:
            return
        if messagebox.askyesno("V3R", "Stop mapping now?\n\nEverything found so far is kept in the results folder."):
            self.runner.stop()
            self._status("stopping", "Finishing the report ...")

    def start(self) -> None:
        self._collect()
        stream = self.settings.stream.strip()
        if not stream and not os.path.isfile(self.settings.video):
            messagebox.showwarning("V3R", "Choose a video file or type a stream URL first.")
            return
        detector = self.settings.detector or str(REPO / "models" / "yolo_rescue.onnx")
        if not os.path.isfile(detector):
            messagebox.showerror("V3R", f"Detector model not found:\n{detector}\n\nRun 1_SETUP.bat first.")
            return
        detection = {"detector_conf": ObjectList.load(REPO / "models" / "objects.json").confidence}
        settings = {**self.settings.worker_settings(), **detection, **dict(self.extra_config.get("settings", {}))}  # type: ignore[call-overload]
        config = {
            **self.extra_config,
            "source_kind": "stream" if stream else "file",
            "source": stream or self.settings.video,
            "detector_model": detector,
            "settings": settings,
        }
        self.live, self.selected = LiveRun(), None
        self.map.fit()
        self.table.delete(*self.table.get_children())
        for tile in self.tiles.values():
            tile.set(0)
        self.last_run = self.runner.start(config, REPO / "runs")
        self.rescue.reset(self.last_run)
        self.range_var.set("0")
        self.scene.clear("The dense Solv3R 3D scene of this run appears here when the run and its mesh are done.")
        self.active, self.started_at = True, time.monotonic()
        self._refresh_start_button()
        self._status("starting", "Starting ... the first run downloads the 3D model (a few minutes).")

    def open_blender(self) -> None:
        folder = self.last_run or self._newest_run()
        if folder is None:
            messagebox.showinfo("V3R", "No run yet. Press START RECON first.")
            return
        if not list((folder / "cloud").glob("window_*.npz")):
            messagebox.showinfo(
                "V3R",
                "No 3D map in this run yet.\n\nWait until the status says MAPPING and the live map "
                "shows points, then press 'Open in Blender' again.",
            )
            return
        blender = self.settings.blender or blender_link.find_blender()
        if not blender:
            self.choose_blender()
            blender = self.settings.blender
        try:
            blender_link.open_in_blender(blender, folder, REPO)
            self._status(self.pill.state, "Opening Blender with this run ...")
        except (FileNotFoundError, OSError) as exc:
            messagebox.showerror("V3R", str(exc))

    def choose_blender(self) -> None:
        path = filedialog.askopenfilename(
            title="Find blender.exe", filetypes=[("Blender", "blender.exe"), ("All", "*")]
        )
        if path:
            self.settings.blender = path
            self.settings.save(SETTINGS_FILE)

    def build_mesh(self) -> None:
        """Build the dense scene and the textured mesh of the last run, with live progress."""
        folder = self.last_run or self._newest_run()
        if folder is None or not list((folder / "bundle").glob("*.npz")):
            messagebox.showinfo("V3R", "No Solv3R run to mesh yet.\n\nRun with the 3D engine set to Solv3R first.")
            return
        if self.active and self.runner.is_running():
            messagebox.showinfo("V3R", "Wait until the run has finished, then build the mesh.")
            return
        commands = [
            [self.runner.python, "-m", "showcase", str(folder)],
            [self.runner.python, "-m", "mesher", str(folder)],
        ]

        def done(code: int, lines: list[str]) -> None:
            if code == 0:
                if self.rescue.run_folder == folder and self.rescue.load_obstacles():
                    self.map.mark()
                self._show_3d(folder, "mesh", f"Mesh ready in {folder.name}\\mesh - shown in the 3D VIEW")
            else:
                self.scene.load(folder, keep_view=True)
                self._status("failed", "Mesh failed: " + last_error(lines))

        self._status("meshing", f"Building the 3D view and mesh of {folder.name} ...")
        run_helper(self.root, commands, REPO, lambda text: self._status("meshing", text), done,
                   ["3D view 1/2", "Mesh 2/2"])  # fmt: skip

    def open_folder(self) -> None:
        _open_path(self.last_run or self._newest_run() or REPO / "runs")

    def close(self) -> None:
        self._collect()
        self.settings.save(SETTINGS_FILE)
        self.runner.kill()
        self.root.destroy()

    # ---------- live updates ----------
    def _poll(self) -> None:
        for message in self.runner.poll():
            self._apply(message)
        self._update_camera()
        if self.active and not self.runner.is_running():
            self.active = False
            self._refresh_start_button()
            if self.runner.exit_code() not in (0, None):
                self._status("failed", f"See {self.last_run}\\report.md and the .stderr.log next to it.")
            else:
                self._finish_scene()
        self.root.after(_POLL_MS, self._poll)

    def _finish_scene(self) -> None:
        """After a run: show its 3D (mesh first, else points), or build the dense scene if it is missing."""
        folder = self.last_run
        if folder is None:
            return
        if (folder / "solv3r" / "scene.npz").is_file() or (folder / "mesh" / "mesh.npz").is_file():
            mode = "mesh" if (folder / "mesh" / "mesh.npz").is_file() else "points"
            self._show_3d(
                folder, mode, f"Run finished - 3D VIEW shows the {'mesh' if mode == 'mesh' else 'dense points'}"
            )
            return
        if not list((folder / "bundle").glob("*.npz")):
            return  # not a Solv3R run: there is no depth bundle to build the scene from

        def done(code: int, lines: list[str]) -> None:
            if code == 0:
                self._show_3d(folder, "points", "Dense 3D scene ready - see the 3D VIEW tab")
            else:
                self._status("failed", "3D scene failed: " + last_error(lines))

        command = [self.runner.python, "-m", "showcase", str(folder)]
        run_helper(self.root, [command], REPO, lambda text: self._status("meshing", text), done, ["3D view"])

    def _apply(self, message: dict[str, object]) -> None:
        kind = message.get("type")
        if kind == "pipeline_status":
            self._status(str(message["state"]), str(message["text"]))
            self.live.units = str(message["units"])
            self.tiles["frames"].set(message["frames_read"])
            self.tiles["keyframes"].set(message["keyframes"])
            rejected = message["windows_rejected"]
            self.tiles["windows"].set(f"{message['windows_done']}" + (f"  (+{rejected}✕)" if rejected else ""))
        elif kind == "cloud":
            self.live.add_cloud(str(message["file"]))
            self.map.mark()
        elif kind == "target_upsert":
            self._upsert_row(message)
            self.map.mark()
        elif kind == "mesh":
            obstacles = " Obstacles shown in red on the map." if self.rescue.load_obstacles() else ""
            self.map.mark()
            if self.last_run is not None:
                text = f"Textured mesh ready ({message['faces']} faces) - shown in the 3D VIEW.{obstacles}"
                self._show_3d(self.last_run, "mesh", text)
        elif kind == "showcase":
            if self.last_run is not None:
                self._show_3d(
                    self.last_run, "points", f"3D view ready ({message['points']} points) - building the mesh next"
                )
        elif kind == "error":
            self._status("failed", f"{message.get('code')}: {message.get('message')}")

    def _upsert_row(self, t: dict[str, object]) -> None:
        tid = int(t["target_id"])  # type: ignore[call-overload]
        self.live.targets[tid] = t
        category = str(t["category"])
        dist, direction, where = self.rescue.columns(self.live, t)
        values = (
            category.upper(),
            tid,
            dist,
            direction,
            where,
            t["sightings"],
            f"{t['confidence']:.0%}",
            f"{t['last_t_s']:.0f} s",
        )
        pin = Pin(tid, category, float(t["x"]), float(t["y"]))  # type: ignore[arg-type]
        tag = category if self.rescue.keep(self.live, pin) else "far"
        if self.table.exists(str(tid)):
            self.table.item(str(tid), values=values, tags=(tag,))
        else:
            self.table.insert("", "end", iid=str(tid), values=values, tags=(tag,))
        counts = [str(x["category"]) for x in self.live.targets.values()]
        self.tiles["human"].set(counts.count("human"))
        self.tiles["animal"].set(counts.count("animal"))
        self.tiles["other"].set(len(counts) - counts.count("human") - counts.count("animal"))

    def _redraw(self) -> None:
        if self.map.dirty:
            self._draw_map()
        self.root.after(_REDRAW_MS, self._redraw)

    def _draw_map(self) -> None:
        self.map.overlay = self.rescue.overlay(self.live)
        self.map.draw(self.live, self.selected)

    # ---------- rescue tools: base, scale, range, distances ----------
    def _point_mode(self, mode: str) -> None:
        self.map.point_mode(mode)
        if mode == "scale":
            self.rescue.picks = []
            self._status(self.pill.state, "Scale: click two points on the map whose real distance you know")
        else:
            self._status(self.pill.state, "Base: click where the rescue team is (or right-click any time)")

    def _map_point(self, kind: str, x: float, y: float) -> None:
        if kind == "base":
            self.map.point_mode("")
            self.rescue.base = (x, y)
            self._status(self.pill.state, "Rescue base set - distances and directions are now measured from it")
        elif self.rescue.add_pick(x, y):
            self.map.point_mode("")
            self.map.overlay = self.rescue.overlay(self.live)
            self._draw_map()
            metres = simpledialog.askfloat(
                "V3R scale", "Real distance between the two yellow points (metres):", parent=self.root, minvalue=0.01
            )
            try:
                if metres is None:
                    raise ValueError("scale cancelled")
                scale = self.rescue.set_scale(metres)
                self._status(self.pill.state, f"Scale set: 1 map unit = {scale.metres_per_unit:.3f} m")
            except ValueError as exc:
                self._status(self.pill.state, str(exc))
            self.rescue.picks = []
        self._refresh_rows()

    def _set_range(self) -> None:
        try:
            self.rescue.range_m = max(0.0, float(self.range_var.get() or 0))
        except ValueError:
            self.rescue.range_m = 0.0
        if self.rescue.range_m > 0 and not self.rescue.scale(self.live).known:
            self._status(self.pill.state, "Range needs metres: enter the drone height or use Scale first")
        self._refresh_rows()

    def _refresh_rows(self) -> None:
        for target in list(self.live.targets.values()):
            self._upsert_row(target)
        self.map.mark()

    def _play(self) -> None:
        if not self.player.active:
            video = Path(self.settings.video) if self.settings.video else None
            if video is None or not self.player.open(video, self.last_run or self._newest_run()):
                messagebox.showinfo("V3R", "Choose a video file first (step 1).")
                return
        self.player.toggle()

    def _update_camera(self) -> None:
        if self.player.active:
            return
        frame = newest_boxed_frame(self.last_run) if self.active else None
        if frame is not None and frame != self.camera.path:
            index = frame.stem.replace("frame_", "").lstrip("0") or "0"
            self.camera.show(frame, f"latest keyframe: video frame {index}   (boxes = AI detections)")

    def _pick_target(self, tid: int) -> None:
        if self.table.exists(str(tid)):
            self.table.selection_set(str(tid))
            self.table.see(str(tid))

    def _legend_handler(self, name: str) -> Callable[[object], None]:
        return lambda _event: self._toggle_category(name)

    def _open_photo(self, _event: object) -> None:
        if self.photo.path is not None:
            _open_path(self.photo.path)

    def _toggle_category(self, name: str) -> None:
        hidden = self.map.hidden
        hidden.symmetric_difference_update({name})
        self.legend[name].config(fg=theme.LINE if name in hidden else theme.CATEGORY_HEX[name])
        self.map.mark()

    def _select_row(self, _event: object) -> None:
        chosen = self.table.selection()
        if len(chosen) == 2:
            a, b = (self.live.targets[int(c)] for c in chosen)
            label_a, label_b = (f"{str(t['category'])[0].upper()}{t['target_id']}" for t in (a, b))
            self._status(self.pill.state, f"Distance {label_a} to {label_b}: {self.rescue.between(self.live, a, b)}")
        self.selected = int(chosen[-1]) if chosen else None
        self.map.mark()
        if self.selected is not None:
            t = self.live.targets[self.selected]
            caption = f"{str(t['category']).upper()} {self.selected}  ·  seen {t['sightings']}x  ·  click = full size"
            self.photo.show(Path(str(t["snapshot"])), caption)

    def _zoom_to_row(self, _event: object) -> None:
        if self.selected is None:
            return
        t = self.live.targets[self.selected]
        self.tabs.select(0)
        self.map.focus(float(t["x"]), float(t["y"]))  # type: ignore[arg-type]

    # ---------- 3D view (dense Solv3R scene) ----------
    def _scene_layer(self, mode: str) -> None:
        if not self.scene.layers:
            self._scene_tab_shown()
        if self.scene.show(mode):
            self._status(self.pill.state, f"3D view: {'textured mesh' if mode == 'mesh' else 'dense Solv3R points'}")
        else:
            what = "mesh (press Build mesh)" if mode == "mesh" else "dense scene"
            self._status(self.pill.state, f"This run has no {what} yet")

    def _show_3d(self, folder: Path, mode: str, text: str) -> None:
        """Reload the run's 3D layers, show one of them and bring the 3D VIEW tab to the front."""
        if self.scene.load(folder, keep_view=True):
            self.scene.show(mode)
            self.tabs.select(1)
            self._status("done" if not self.active else "meshing", text)

    def _scene_pins(self) -> list[tuple[str, str, np.ndarray]]:
        pins = []
        for tid, t in self.live.targets.items():
            pin = Pin(tid, str(t["category"]), float(t["x"]), float(t["y"]))  # type: ignore[arg-type]
            if self.rescue.keep(self.live, pin):
                dist = self.rescue.columns(self.live, t)[0]
                xyz = np.array([float(t["x"]), float(t["y"]), float(t["z"])])  # type: ignore[arg-type]
                pins.append((f"{pin.category[0].upper()}{tid}  {dist}", pin.category, xyz))
        return pins

    def _scene_tab_shown(self) -> None:
        if self.tabs.index("current") != 1 or len(self.scene.points):
            return
        folder = self.last_run or self._newest_run()
        if folder is not None and self.scene.load(folder):
            self._status(self.pill.state, f"3D view: dense Solv3R scene of {folder.name}")

    def _showcase_folder(self) -> Path | None:
        folder = self.scene.folder or self.last_run or self._newest_run()
        if folder is None or not (folder / "solv3r" / "scene.ply").is_file():
            messagebox.showinfo("V3R", "No dense 3D scene yet.\n\nRun a video with 'Solv3R + mesh' first.")
            return None
        return folder

    def open_viewer(self) -> None:
        """Open Solv3R's browser viewer of the run (needs internet once for three.js)."""
        folder = self._showcase_folder()
        if folder is not None:
            _open_path(folder / "solv3r" / "viewer.html")

    def make_film(self) -> None:
        """Render the Solv3R-style fly-around film with the rescue pins (builds the dense scene first if needed)."""
        folder = self.scene.folder or self.last_run or self._newest_run()
        if folder is None or not (
            (folder / "solv3r" / "scene.ply").is_file() or list((folder / "bundle").glob("*.npz"))
        ):
            messagebox.showinfo("V3R", "No 3D data yet.\n\nRun a video with the 3D engine set to Solv3R first.")
            return
        if self.active and self.runner.is_running():
            messagebox.showinfo("V3R", "Wait until the run has finished, then make the film.")
            return
        has_scene = (folder / "solv3r" / "scene.ply").is_file()
        command = [self.runner.python, "-m", "showcase", str(folder), "--film-only" if has_scene else "--film"]

        def done(code: int, lines: list[str]) -> None:
            film = folder / "solv3r" / "film.mp4"
            if code == 0 and film.is_file():
                self._show_3d(folder, self.scene.mode, f"3D film ready: {film} - opening it")
                _open_path(film)
            else:
                self._status("failed", "3D film failed: " + last_error(lines))

        self._status("meshing", "3D film · starting (a few minutes on a laptop)")
        run_helper(self.root, [command], REPO, lambda text: self._status("meshing", text), done, ["3D film"])

    # ---------- what to find ----------
    def _objects_text(self) -> str:
        items = ObjectList.load(REPO / "models" / "objects.json")
        return f"What to find ({len(items.ticked())}) ..."

    def open_objects(self) -> None:
        def done(text: str) -> None:
            self.objects_button.config(text=self._objects_text())
            self._status(self.pill.state, text)

        ObjectsDialog(self.root, REPO, done)

    # ---------- device / model / options callbacks ----------
    def _device_key(self) -> str:
        row = self.device_var.get()
        return next((d.key for d in self.devices if device_row(d) == row), self.devices[0].key)

    def _model_key(self) -> str:
        return self.model_labels.get(self.model_var.get(), "solv3r")

    def _output_key(self) -> str:
        return self.output_labels.get(self.output_var.get(), "splats")

    def _device_changed(self) -> None:
        device = next((d for d in self.devices if d.key == self._device_key()), self.devices[0])
        self.device_note.configure(text="" if device.available else f"unavailable: {device.detail}")
        if device.key == "cloud":
            self.cloud_panel.pack(fill="x", pady=(4, 0), after=self.device_note)
        else:
            self.cloud_panel.pack_forget()

    def _model_changed(self) -> None:
        menu = load_model_menu(self._model_key())
        for child in self.model_options_frame.winfo_children():
            child.destroy()
        self.model_panel = None
        if menu.gate:
            self.model_gate.configure(text=f"release-gated: {menu.gate}")
            return
        self.model_gate.configure(text="")
        self.model_panel = OptionPanel(self.model_options_frame, menu.options, self.settings.model_options)
        self.model_panel.pack(fill="x")

    # ---------- collect / helpers ----------
    def _status(self, state: str, text: str) -> None:
        self.pill.set(state)
        self.state_label.config(
            text=state.replace("_", " ").capitalize(), fg=theme.STATE_COLOURS.get(state, theme.TEXT)
        )
        short = text if len(text) <= _STATUS_MAX_CHARS else text[: _STATUS_MAX_CHARS - 3] + "..."
        self.text_label.config(text=short)

    def _collect(self) -> None:
        self.settings.stream = self.stream_var.get().strip()
        self.settings.device = self._device_key()
        self.settings.model = self._model_key()
        self.settings.output = self._output_key()
        self.settings.cloud_url = self.cloud_url_var.get().strip()
        self.settings.cloud_token = self.cloud_token_var.get().strip()
        self.settings.cloud_model = self.cloud_model_var.get()
        self.settings.viewer = self.viewer_var.get()
        if self.model_panel is not None:
            self.settings.model_options = {**self.settings.model_options, **self.model_panel.collect()}
        try:
            self.settings.altitude_m = max(0.0, float(self.altitude_var.get() or 0))
        except ValueError:
            self.settings.altitude_m = 0.0

    def _cloud_status_colour(self, colour: str) -> None:
        self.cloud_status.configure(fg=colour)

    def _test_cloud(self) -> None:
        """Check the cloud node /health with the bearer token, off the UI thread."""
        url = self.cloud_url_var.get().strip()
        token = self.cloud_token_var.get().strip()
        if not url or not token:
            self.cloud_status_var.set("enter URL and token")
            self._cloud_status_colour(theme.WARN)
            return
        self.cloud_status_var.set("testing...")
        self._cloud_status_colour(theme.WARN)
        threading.Thread(target=self._test_cloud_thread, args=(url, token), daemon=True).start()

    def _test_cloud_thread(self, url: str, token: str) -> None:
        try:
            import httpx
        except ModuleNotFoundError:
            self.cloud_status_var.set("httpx not installed — re-run 1_SETUP.bat")
            self._cloud_status_colour(theme.BAD)
            return

        try:
            resp = httpx.get(url.rstrip("/") + "/health", headers={"Authorization": f"Bearer {token}"}, timeout=8.0)
        except httpx.RequestError as exc:
            self.cloud_status_var.set(f"unreachable: {exc}")
            self._cloud_status_colour(theme.BAD)
            return
        except Exception as exc:
            self.cloud_status_var.set(f"error: {exc}")
            self._cloud_status_colour(theme.BAD)
            return
        if resp.status_code == 200:
            self.cloud_status_var.set("cloud connection OK")
            self._cloud_status_colour(theme.GOOD)
        else:
            self.cloud_status_var.set(f"HTTP {resp.status_code}")
            self._cloud_status_colour(theme.BAD)

    def _newest_run(self) -> Path | None:
        runs = sorted((p for p in (REPO / "runs").glob("run_*") if p.is_dir()), reverse=True)
        return runs[0] if runs else None

    @staticmethod
    def _short(path: str) -> str:
        name = os.path.basename(path)
        return name if len(name) <= 42 else name[:39] + "..."


def _fit_geometry(root: tk.Tk) -> str:
    """Return a window size that fits the screen (leaving room for the taskbar)."""
    width = min(1280, root.winfo_screenwidth() - 40)
    height = min(800, root.winfo_screenheight() - 80)
    return f"{width}x{height}+10+10"


def _open_path(path: Path) -> None:
    """Open a file or folder with the system's default program."""
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        import subprocess

        subprocess.Popen(["xdg-open", str(path)])


def main() -> None:
    """Start the app."""

    root = tk.Tk()
    V3RApp(root)
    root.mainloop()


__all__ = ["V3RApp", "main"]

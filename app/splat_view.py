"""Splat viewer: serves run/splats/ over plain HTTP and opens it in a browser, Brush or Blender.

The viewer page (PlayCanvas SuperSplat-style WebGL2) auto-reloads scene.ply / scene.splat by
mtime so the map grows live while a run streams blocks. Brush (native, fastest on AMD) and
Blender (5.3+ native import) are launched on scene.ply. The Tk point renderer stays the fallback.
"""

from __future__ import annotations

import http.server
import subprocess
import threading
import webbrowser
from pathlib import Path

VIEWER_HTML = (
    "<!DOCTYPE html><html><head><meta charset='utf-8'><title>V3R splats</title>"
    "<style>html,body,#view{margin:0;height:100%}#msg{position:absolute;top:10px;left:10px;"
    "background:rgba(0,0,0,0.6);color:#fff;padding:6px;font-family:sans-serif;font-size:12px}</style>"
    "</head><body><div id='msg'>loading scene.ply…</div><div id='view'></div>"
    "<script>var view = document.getElementById('view'), msg = document.getElementById('msg'), last = 0;"
    "function reload(){ fetch('/scene.ply?' + Date.now(), {method:'HEAD'}).then(function(r){"
    " var t = r.headers.get('last-modified');"
    " if (t && t != last) { last = t; location.reload(); } }).catch(function(){}).finally(function(){"
    " setTimeout(reload, 2000); }); }"
    "reload();</script></body></html>"
)


class SplatViewer:
    """Serves one run's splats folder and opens the viewer."""

    def __init__(self, run_folder: str | Path) -> None:
        self.run_folder = Path(run_folder)
        self.splats = self.run_folder / "splats"
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    def start(self, port: int = 0) -> int:
        """Start a threading http.server on run/splats/ (port 0 = pick a free one)."""
        handler = http.server.SimpleHTTPRequestHandler
        if not self.splats.is_dir():
            self.splats.mkdir(parents=True, exist_ok=True)
        (self.splats / "index.html").write_text(VIEWER_HTML, encoding="utf-8")
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.port = server.server_address[1]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, name="v3r-viewer", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None

    def url(self) -> str:
        assert self.port is not None
        return f"http://127.0.0.1:{self.port}/index.html"

    def open_browser(self) -> None:
        self.start()
        webbrowser.open(self.url())

    def open_brush(self, brush_binary: str, splat_ply: str) -> None:
        """Launch Brush on scene.ply (fastest native AMD viewer)."""
        subprocess.Popen([brush_binary, splat_ply])

    def open_blender(self, blender_binary: str, splat_ply: str) -> None:
        """Launch Blender on scene.ply (native splat import from Blender 5.3)."""
        subprocess.Popen([blender_binary, splat_ply])

"""Memor (facebook/memor) geometry runner, grounded in memor docs/api.md + demo/README.md.

Returns the V3R recon NPZ contract: points(S,H,W,3), conf(S,H,W), c2w(S,3,4), colors(S,H,W,3),
depth(S,H,W), K(S,3,3), image_size, patch_size, grid="stretch".
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
from numpy.typing import NDArray

from recon_server.errors import RunnerError
from recon_server.solv3r_runner import unproject

MEMOR_MAX_VIEWS = 64


class MemorRunner:
    """Builds a Memor scene memory over a stream of frames and decodes geometry per window."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        """Load Memor trunk + GeometryDecoder; raises RunnerError when memor is not installed."""
        try:
            import torch
            from memor import GeometryDecoder, Memor, load_images
        except ImportError as exc:
            raise RunnerError(
                f"Memor is not installed in this environment: {exc} (see memor docs/installation.md)"
            ) from exc
        self._torch = torch
        self._load_images = load_images
        self.image_size = image_size
        if device_name == "cpu":
            opts = dict(device="cpu", backend="exact_eager", compute_dtype=torch.float32, embedding_dtype=torch.float32)
        else:
            opts = dict(
                device="cuda",
                backend="accelerated_w8a16_kv8",
                quantize="w8a16_kv8",
                compute_dtype=torch.float16,
                embedding_dtype=torch.float16,
            )
        repo = checkpoint or "facebook/memor"
        try:
            self.model = Memor.from_pretrained(repo, **opts)
            self.geom = GeometryDecoder.from_pretrained(repo, **opts)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RunnerError(f"cannot load Memor weights {repo!r}: {exc}") from exc
        self._stack, self.memory, self.views = ExitStack(), None, 0

    def reconstruct(self, frame_paths: list[str]) -> dict[str, NDArray]:
        """Decode one window into the recon contract; proves the pixel-centre convention."""
        images = self._load_images([str(p) for p in frame_paths], long_side=self.image_size)
        if self.memory is None or self.views + len(frame_paths) > MEMOR_MAX_VIEWS:
            self._reset()
            self.memory = self._stack.enter_context(
                self.model.build_memory(
                    images,
                    backend="accelerated_w8a16_kv8",
                    quantize="w8a16_kv8",
                    compute_dtype=self._torch.float16,
                    embedding_dtype=self._torch.float16,
                )
            )
            self.views = len(frame_paths)
        else:
            self.memory.extend(images)
            self.views += len(frame_paths)
        g = self.geom.decode(self.memory, filter_edges=True).to_numpy()
        n = len(frame_paths)
        colors = (np.clip(g["images"][-n:].transpose(0, 2, 3, 1), 0, 1) * 255).round().astype(np.uint8)
        out = {
            "points": g["points"][-n:].astype(np.float32),
            "conf": g["mask"][-n:].astype(np.float32),
            "c2w": g["camera_to_world"][-n:, :3, :].astype(np.float32),
            "colors": colors,
            "depth": g["depth"][-n:].astype(np.float32),
            "K": g["intrinsics"][-n:].astype(np.float32),
            "image_size": np.array(self.image_size),
            "patch_size": np.array(14),
            "grid": np.array("stretch"),
        }
        self._verify_unproject(out)
        return out

    def _verify_unproject(self, out: dict[str, NDArray]) -> None:
        """Memor uses integer pixel centres; Solv3R's unproject has no half-pixel offset — prove agreement."""
        c2w = np.eye(4)
        c2w[:3] = out["c2w"][0]
        err = float(np.abs(unproject(out["depth"][0], c2w, out["K"][0].astype(np.float64)) - out["points"][0]).max())
        if err > 1e-2:
            raise RunnerError(f"Memor/Solv3R pixel-centre convention mismatch (err={err}); read memor demo/README.md")

    def warm_up(self, frame_paths: list[str]) -> float:
        """Run one window; kept for the server --selftest contract."""
        import time

        start = time.perf_counter()
        self.reconstruct(frame_paths)
        return (time.perf_counter() - start) * 1000.0

    def _reset(self) -> None:
        self._stack.close()
        self._stack, self.memory, self.views = ExitStack(), None, 0

    def close(self) -> None:
        self._reset()

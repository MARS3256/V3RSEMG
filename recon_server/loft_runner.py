"""LoFT (HorizonRobotics/LoFT) video-geometry runner, grounded in the official README.

Released Apache-2.0 with pretrained weights on Hugging Face (HorizonRobotics/LoFT,
duplicated from Svithjod/LoFT). Returns the V3R recon NPZ contract.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from recon_server.errors import RunnerError


class LoftRunner:
    """Runs LoFT over ordered frames and returns one shared world frame per window."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        """Load LoFT; raises RunnerError when the loft package or weights are not usable."""
        try:
            from loft.infer import load_config, run_inference
        except ImportError as exc:
            raise RunnerError(
                f"LoFT is not installed in this environment: {exc} (github.com/HorizonRobotics/LoFT)"
            ) from exc
        self._run_inference = run_inference
        self._load_config = load_config
        self.image_size = image_size
        self.device = "cpu" if device_name == "cpu" else "cuda"
        path = Path(checkpoint) if checkpoint else Path("checkpoint.pt")
        if path.is_file():
            self.checkpoint = str(path)
        elif checkpoint and "/" in checkpoint:
            raise RunnerError(
                f"LoFT weights not found at {checkpoint}; run `hf download {checkpoint} checkpoint.pt` "
                "and pass the local checkpoint.pt path"
            )
        else:
            raise RunnerError(f"LoFT checkpoint not found: {checkpoint or 'checkpoint.pt'}")

    def reconstruct(self, frame_paths: list[str]) -> dict[str, NDArray]:
        """Infer ordered frames and return the recon contract (one shared first-frame world)."""
        cfg = self._load_config(None, [])
        outputs = self._run_inference(
            cfg,
            [str(p) for p in frame_paths],
            checkpoint_path=self.checkpoint,
            output_dir=None,
            device=self.device,
            image_resolution=self.image_size,
            save_outputs=False,
        )
        poses = outputs["camera_poses"]  # (S, 4, 4) camera-to-world
        intrinsics = outputs["intrinsics"]  # (S, 3, 3)
        depth = np.asarray(outputs["depth"], dtype=np.float32)  # (S, H, W)
        conf = np.asarray(outputs.get("depth_conf", outputs.get("point_masks")), dtype=np.float32)
        images = np.asarray(outputs["images"])  # (S, H, W, 3) [0, 1]
        colors = np.clip(images * 255.0, 0, 255).round().astype(np.uint8)
        points = np.asarray(outputs["world_points"], dtype=np.float32)  # (S, H, W, 3)
        return {
            "points": points,
            "conf": conf,
            "c2w": poses[:, :3, :4].astype(np.float32),
            "colors": colors,
            "depth": depth,
            "K": intrinsics.astype(np.float32),
            "image_size": np.array(self.image_size),
            "patch_size": np.array(16),
            "grid": np.array("stretch"),
        }

    def warm_up(self, frame_paths: list[str]) -> float:
        """Run one window; kept for the server --selftest contract."""
        import time

        start = time.perf_counter()
        self.reconstruct(frame_paths)
        return (time.perf_counter() - start) * 1000.0


def _unused() -> None:
    """LoFT preset is unused; kept for the uniform runner signature."""

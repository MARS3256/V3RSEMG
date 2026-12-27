"""Solv3R streaming options (the worker's Solv3RRunner honours preset, weights, long side and window knobs)."""

from __future__ import annotations

from app.options import Option

TITLE = "Solv3R"
OPTIONS = (
    Option("solv3r_preset", "Solver preset", "choice", (("S4", "S4"), ("L4", "L4"), ("L8", "L8")), "S4"),
    Option("solv3r_checkpoint", "Weights (HF repo or .safetensors)", "text", default="jgkwak/solv3r"),
    Option("dvlt_image_size", "Image size (long side)", "int", default=504, unit="px", lo=280, hi=518),
    Option("window_frames", "Window frames", "int", default=8, lo=3, hi=32),
    Option("window_overlap", "Window overlap", "int", default=2, lo=1, hi=8),
    Option("keyframe_interval_s", "Keyframe interval", "float", default=1.0, unit="s", lo=0.05, hi=30.0),
    Option("min_sharpness", "Min sharpness", "float", default=30.0, lo=0.0),
)

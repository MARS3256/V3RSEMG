"""Deja View (dvlt) options: resolution, inference steps, weights and the window knobs."""

from __future__ import annotations

from app.options import Option

TITLE = "Deja View"
OPTIONS = (
    Option("dvlt_image_size", "Image size (long side)", "int", default=448, unit="px", lo=224, hi=518),
    Option("dvlt_steps", "Inference steps", "int", default=8, lo=1, hi=32),
    Option("dvlt_checkpoint", "Weights (HF repo or local dir)", "text", default="nvidia/dvlt"),
    Option("window_frames", "Window frames", "int", default=8, lo=3, hi=32),
    Option("window_overlap", "Window overlap", "int", default=2, lo=1, hi=8),
    Option("keyframe_interval_s", "Keyframe interval", "float", default=1.0, unit="s", lo=0.05, hi=30.0),
    Option("min_sharpness", "Min sharpness", "float", default=30.0, lo=0.0),
)

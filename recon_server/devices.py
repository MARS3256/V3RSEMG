"""Torch device selection shared by every runner (DirectML on AMD, CUDA on NVIDIA, CPU).

The torch import lives inside the function so this module stays importable without torch.
"""

from __future__ import annotations

from recon_server.errors import RunnerError


def resolve_device(name: str, kind: str, hint: str) -> object:
    """Return the torch device for 'directml', 'cuda' or 'cpu'.

    `kind` is the engine name and `hint` the install hint shown when torch-directml is missing.
    """
    import torch

    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RunnerError("CUDA requested but no NVIDIA GPU is available to torch")
    if name != "directml":
        raise RunnerError(f"unknown {kind} device: {name}")
    try:
        import torch_directml
    except ImportError as exc:
        raise RunnerError(f"torch-directml is not installed; {hint}") from exc
    if torch_directml.device_count() < 1:
        raise RunnerError("torch-directml found no DirectX 12 GPU")
    return torch_directml.device()

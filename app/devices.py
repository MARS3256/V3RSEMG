"""Hardware scan for the single device dropdown (CPU, CUDA, DirectML, Cloud).

The scan runs once at startup in a short child process, so the app itself never imports torch
(D-011 keeps torch inside recon_server/). Cloud is always offered; unavailable local devices are
still listed but disabled with a reason.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass

_PROBE = (
    "import json\n"
    "out = {'cuda': False, 'cuda_name': '', 'directml': 0}\n"
    "try:\n"
    "    import torch\n"
    "    if torch.cuda.is_available():\n"
    "        out['cuda'] = True\n"
    "        out['cuda_name'] = torch.cuda.get_device_name(0)\n"
    "except Exception:\n"
    "    pass\n"
    "try:\n"
    "    import torch_directml\n"
    "    out['directml'] = int(torch_directml.device_count())\n"
    "except Exception:\n"
    "    pass\n"
    "print(json.dumps(out))\n"
)


@dataclass(frozen=True)
class Device:
    """One dropdown device: key, label, whether it can run, and a short reason."""

    key: str
    label: str
    available: bool
    detail: str


def _probe() -> dict[str, object]:
    """Return {'cuda': bool, 'cuda_name': str, 'directml': int} from a child process."""
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=20)
        data = json.loads(done.stdout.strip().splitlines()[-1])
        return data if isinstance(data, dict) else {}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
        return {}


def scan_devices() -> list[Device]:
    """Return the devices in dropdown order; CPU and Cloud are always available."""
    info = _probe()
    cuda = bool(info.get("cuda"))
    cuda_name = str(info.get("cuda_name") or "")
    raw_directml = info.get("directml")
    directml = int(raw_directml) if isinstance(raw_directml, (int, float)) else 0
    return [
        Device("cpu", "CPU", True, "always available"),
        Device("cuda", "CUDA (NVIDIA GPU)", cuda, cuda_name or "no CUDA device found"),
        Device(
            "directml",
            "DirectML (GPU)",
            directml > 0,
            f"{directml} GPU(s)" if directml else "torch-directml unavailable",
        ),
        Device("cloud", "Cloud tunnel", True, "Kaggle node over HTTPS"),
    ]


def device_row(device: Device) -> str:
    """Return the dropdown row text; unavailable devices are suffixed with their reason."""
    return device.label if device.available else f"{device.label}  -  {device.detail}"

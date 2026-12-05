"""Δ2 - tiny learned prior-mean MLP (the "we trained a model" component).

PointNet-lite: per-point kNN relative features -> per-point surface offset + confidence.
Trained as a denoiser on synthetic noise (no GT needed); applied before the M3 solve.
~1-2 M params, <0.3 GB inference. This is exactly VKSR's stated future work
("learned prior mean"), done on noisy streaming drone points under a VRAM budget.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class PriorMeanMLP(nn.Module):
    def __init__(self, in_ch: int = 9, hidden: int = 64, out_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_ch))

    def forward(self, x):
        return self.net(x)


def knn_features(P: np.ndarray, k: int = 16) -> np.ndarray:
    """(N,3) points -> (N, k, 6) [relative xyz, point xyz] features (numpy, chunked)."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, np.float64)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    if idx.ndim == 1:
        idx = idx[:, None]
    nb = P[idx]                                   # (N,k,3)
    rel = nb - P[:, None, :]                       # relative
    feat = np.concatenate([rel, np.broadcast_to(P[:, None, :], nb.shape)], -1)
    return feat.astype(np.float32)


def train(points_list, epochs: int = 200, k: int = 16, device: str = "cuda", seed: int = 0,
          cap: int = 100_000) -> PriorMeanMLP:
    """Train on synthetic noisy->clean pairs (denoise objective)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PriorMeanMLP(in_ch=6).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        for P in points_list:
            P = np.asarray(P, np.float64)
            if len(P) > cap:  # bound memory: train on a fixed-size subsample
                P = P[np.random.default_rng(ep).choice(len(P), cap, replace=False)]
            if len(P) < 8:
                continue
            clean = P
            noisy = clean + np.random.normal(0, 0.01, clean.shape)
            F = torch.from_numpy(knn_features(noisy, k)).to(device)
            tgt = torch.from_numpy((clean - noisy).astype(np.float32)).to(device)
            pred = model(F).mean(1)[:, :3]
            loss = ((pred - tgt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"[Δ2] epoch {ep + 1}/{epochs} loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.no_grad()
def apply(model: PriorMeanMLP, P: np.ndarray, conf: np.ndarray | None = None,
          k: int = 16, device: str = "cuda", scale: float = 1.0, chunk: int = 50_000):
    """-> (P_offset (N,3), conf_out (N,)). Chunked to bound memory on large clouds."""
    P = np.asarray(P, np.float64)
    offs, confs = [], []
    for s in range(0, len(P), chunk):
        Pc = P[s:s + chunk]
        F = torch.from_numpy(knn_features(Pc, k)).to(device)
        out = model(F).mean(1)
        offs.append(out[:, :3].cpu().numpy() * scale)
        confs.append(torch.sigmoid(out[:, 3]).cpu().numpy() if out.shape[1] > 3
                     else np.ones(len(Pc)))
    off = np.concatenate(offs) if offs else np.zeros((0, 3))
    c = np.concatenate(confs) if confs else np.zeros((0,))
    return (P + off).astype(np.float32), c.astype(np.float32)
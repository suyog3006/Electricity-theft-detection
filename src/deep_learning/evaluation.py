"""Explanations for sequence models: integrated gradients, gradient saliency and occlusion.

These show *which days / periods moved the score*, not why a customer stole electricity: attributions
are properties of the model, they are not causal and can be unstable for correlated inputs.
"""
from __future__ import annotations

import numpy as np
import torch

from .training import DEVICE


def _logit(model, x, f=None):
    return model(x, f)


def integrated_gradients(model, A: np.ndarray, F: np.ndarray | None = None, baseline: np.ndarray | None = None,
                         steps: int = 64) -> np.ndarray:
    """IG attributions (same shape as A) for the logit, path from ``baseline`` (default: zeros =
    a customer at the training-mean level with no missing readings)."""
    model = model.to(DEVICE).eval()
    x = torch.as_tensor(A, device=DEVICE, dtype=torch.float32)
    b = torch.zeros_like(x) if baseline is None else torch.as_tensor(baseline, device=DEVICE, dtype=torch.float32)
    f = None if F is None else torch.as_tensor(F, device=DEVICE, dtype=torch.float32)
    total = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps, device=DEVICE):
        xi = (b + a * (x - b)).requires_grad_(True)
        out = _logit(model, xi, f).sum()
        g, = torch.autograd.grad(out, xi)
        total += g
    return ((x - b) * total / steps).detach().cpu().numpy()


def saliency(model, A: np.ndarray, F: np.ndarray | None = None) -> np.ndarray:
    """|d logit / d input|, summed over channels -> (n, T)."""
    model = model.to(DEVICE).eval()
    x = torch.as_tensor(A, device=DEVICE, dtype=torch.float32).requires_grad_(True)
    f = None if F is None else torch.as_tensor(F, device=DEVICE, dtype=torch.float32)
    _logit(model, x, f).sum().backward()
    return x.grad.abs().sum(1).detach().cpu().numpy()


@torch.no_grad()
def occlusion(model, A: np.ndarray, F: np.ndarray | None = None, window: int = 30, stride: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Drop in theft probability when a window of days is replaced by ordinary, fully observed
    consumption at the training-mean level (value 0, mask 0: the same reference as the integrated-
    gradients baseline). Returns (window centres, delta of shape (n, n_windows)); positive = the
    window's actual readings (including any gaps) pushed the score up."""
    model = model.to(DEVICE).eval()
    x = torch.as_tensor(A, device=DEVICE, dtype=torch.float32)
    f = None if F is None else torch.as_tensor(F, device=DEVICE, dtype=torch.float32)
    base = torch.sigmoid(_logit(model, x, f))
    T = x.shape[-1]
    starts = np.arange(0, T - window + 1, stride)
    out = np.zeros((len(x), len(starts)), dtype=np.float32)
    for j, s in enumerate(starts):
        xo = x.clone()
        xo[:, 0, s:s + window] = 0.0
        if xo.shape[1] > 1:
            xo[:, 1, s:s + window] = 0.0
        out[:, j] = (base - torch.sigmoid(_logit(model, xo, f))).cpu().numpy()
    return starts + window // 2, out

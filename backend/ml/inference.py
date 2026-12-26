"""Sliding-window modulation classification of a whole capture."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from backend.dsp.loader import Capture
from backend.dsp.parameters import Parameters

from .model import AMCNet, features

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "amc_best.pt"
WINDOW, HOP, MAX_WINDOWS = 1024, 512, 256


@lru_cache(maxsize=1)
def load_model() -> tuple[AMCNet, list[str]]:
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    net = AMCNet(len(ckpt["classes"]))
    net.load_state_dict(ckpt["state_dict"])
    return net.eval(), ckpt["classes"]


def windows(cap: Capture, par: Parameters) -> np.ndarray:
    """Centre the signal and bring its bandwidth into the range the network was trained on."""
    parts = []
    for a, b in sorted(cap.bursts, key=lambda s: s[0] - s[1])[:MAX_WINDOWS]:  # longest first
        x = cap.iq[a:b] * np.exp(-2j * np.pi * par.cfo_hz / cap.fs * np.arange(b - a))
        if par.obw_hz < 0.1 * cap.fs:
            x = resample_poly(x, 1, max(1, min(int(0.2 * cap.fs / par.obw_hz), len(x) // (4 * WINDOW))))
        if len(x) < WINDOW:
            x = np.resize(x, WINDOW)
        parts.append(np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP])
    w = np.concatenate(parts)
    if len(w) > MAX_WINDOWS:
        w = w[np.linspace(0, len(w) - 1, MAX_WINDOWS).astype(int)]
    return w.astype(np.complex64)


@torch.no_grad()
def classify(cap: Capture, par: Parameters) -> dict:
    net, classes = load_model()
    w = windows(cap, par)
    probs = torch.softmax(net(features(torch.from_numpy(w))), 1).numpy()
    mean = probs.mean(0)
    order = np.argsort(-mean)
    return {"label": classes[order[0]], "confidence": float(mean[order[0]]),
            "top3": [{"label": classes[i], "confidence": float(mean[i])} for i in order[:3]],
            "stability": float((probs.argmax(1) == order[0]).mean()), "windows": len(w)}

"""Stage 4b: carrier and timing recovery, constellation, EVM, and BPSK/QPSK/GFSK bit recovery."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, resample

from backend.data.rf_generator import CONSTELLATIONS, rrc

from .loader import Capture
from .parameters import Parameters, _parabolic, channelize, m2m4_snr_db

SPS = 8  # working samples per symbol after resampling
ROLLOFFS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
PHASE_ORDER = {"BPSK": 2, "PAM4": 2, "QPSK": 4, "16QAM": 4, "64QAM": 4, "8PSK": 8}

# Extension hook for blind FEC / interleaver analysis. Append a function that takes the recovered bits
# (uint8 array of 0/1) and returns a JSON-serialisable finding. None ship with the project.
BITSTREAM_ANALYZERS: list[Callable[[np.ndarray], dict]] = []


@dataclass
class Demodulation:
    status: str                        # "bits", "symbols" or "none"
    note: str
    constellation: np.ndarray          # complex symbols (or raw samples when status is "none")
    ideal: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    evm_percent: float | None = None
    evm_kind: str | None = None
    rolloff: float | None = None
    modulation_index: float | None = None
    bits: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    analyses: list[dict] = field(default_factory=list)


def _sample_times(energy: np.ndarray) -> np.ndarray:
    """Square-law timing: `energy` peaks once per symbol. Tracks a small symbol-rate error by finding the
    slow rotation of the timing phase that makes all blocks agree."""
    block = 32 * SPS
    count = len(energy) // block
    c = (energy[: count * block] * np.exp(-2j * np.pi * np.arange(count * block) / SPS)).reshape(count, block).sum(1)
    pos = (np.arange(count) + 0.5) / count
    turns = np.linspace(-3, 3, 241) if count >= 8 else np.zeros(1)
    sums = np.exp(-2j * np.pi * turns[:, None] * pos) @ c
    i = int(np.argmax(np.abs(sums)))
    theta, turn, symbols = np.angle(sums[i]), turns[i], len(energy) / SPS
    k = np.arange(1, int(symbols) - 4)
    t = SPS * (k - theta / (2 * np.pi)) / (1 + turn / symbols)
    return t[(t >= 0) & (t <= len(energy) - 1)]


def _recover_carrier(s: np.ndarray, order: int, window: int) -> np.ndarray:
    """Remove residual frequency, then track phase with a sliding M-th power average."""
    u = s ** order
    spec = np.abs(np.fft.fftshift(np.fft.fft(u * np.hanning(len(u))))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(len(u)))
    near = np.flatnonzero(np.abs(f) < 0.12 * min(order, 4))
    i = int(near[np.argmax(spec[near])])
    s = s * np.exp(-2j * np.pi * (f[i] + _parabolic(spec, i) / len(u)) / order * np.arange(len(s)))
    # QPSK and square QAM have E[s^4] < 0 when axis-aligned; the others have E[s^M] > 0.
    u = s ** order * (-1 if order == 4 else 1)
    w = uniform_filter1d(u.real, window) + 1j * uniform_filter1d(u.imag, window)
    return s * np.exp(-1j * np.unwrap(np.angle(w)) / order)


def _slice(s: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale to the ideal constellation and return (symbols, EVM %)."""
    s = s / np.sqrt(np.mean(np.abs(s) ** 2))
    for _ in range(3):
        d = points[np.argmin(np.abs(s[:, None] - points), axis=1)]
        s = s / (np.sum(s * np.conj(d)).real / np.sum(np.abs(d) ** 2))
    d = points[np.argmin(np.abs(s[:, None] - points), axis=1)]
    return s, float(100 * np.sqrt(np.mean(np.abs(s - d) ** 2)))


def _linear(z: np.ndarray, modulation: str) -> Demodulation:
    order, points = PHASE_ORDER[modulation], CONSTELLATIONS[modulation]
    best: tuple[float, float, np.ndarray] | None = None
    t = np.arange(-10 * SPS, 10 * SPS + 1) / SPS
    for a in ROLLOFFS:
        m = fftconvolve(z, rrc(t, a), "same")
        s = CubicSpline(np.arange(len(m)), m)(_sample_times(np.abs(m) ** 2))
        s = _recover_carrier(s, order, 64 if modulation in ("BPSK", "QPSK", "PAM4") else 256)
        s, evm = _slice(s, points)
        if best is None or evm < best[0]:
            best = (evm, a, s)
    evm, a, s = best
    if modulation == "BPSK":
        bits = (s.real > 0).astype(np.uint8)
    elif modulation == "QPSK":
        bits = np.stack([s.real > 0, s.imag > 0], 1).ravel().astype(np.uint8)
    else:
        return Demodulation("symbols", f"Symbols recovered; bit mapping is not implemented for {modulation}.", s, points,
                            evm, "error vector magnitude", a)
    turn = "180°" if modulation == "BPSK" else "a multiple of 90°"
    return Demodulation("bits", f"Absolute carrier phase is unknown without a preamble: the bits may be rotated by {turn}.",
                        s, points, evm, "error vector magnitude", a, bits=bits)


def _gfsk(z: np.ndarray) -> Demodulation:
    f = np.angle(z[1:] * np.conj(z[:-1])) * SPS / (2 * np.pi)  # cycles per symbol
    f = uniform_filter1d(f, 6)
    f = f - np.mean(np.percentile(f, [10, 90]))
    t = _sample_times(f ** 2)
    v = CubicSpline(np.arange(len(f)), f)(t)
    dev = float(np.median(np.abs(v)))
    points = CubicSpline(np.arange(len(z)), z)(t)
    return Demodulation("bits", "Bit 1 is the higher frequency.", points / np.sqrt(np.mean(np.abs(points) ** 2)),
                        evm_percent=float(100 * np.sqrt(np.mean((np.abs(v) - dev) ** 2)) / dev),
                        evm_kind="frequency deviation error", modulation_index=2 * dev, bits=(v > 0).astype(np.uint8))


def demodulate(cap: Capture, par: Parameters, modulation: str) -> Demodulation:
    y = channelize(cap.active, cap.fs, par.cfo_hz, 1.5 * par.obw_hz, par.drift_hz_s, tuple(q.freq_hz for q in par.lines))
    samples = y / np.sqrt(np.mean(np.abs(y) ** 2))
    if modulation not in (*PHASE_ORDER, "GFSK"):
        return Demodulation("none", f"{modulation} has no single-carrier symbols to slice; the plot shows baseband samples.",
                            samples)
    if not par.symbol_rate:
        return Demodulation("none", "No symbol clock was found, so symbols could not be sampled; the plot shows baseband samples.",
                            samples)
    count = int(round(len(samples) * SPS * par.symbol_rate / cap.fs))
    if count < 128 * SPS:
        return Demodulation("none", "Fewer than 128 symbols in the burst: too short to lock timing.", samples)
    z = resample(samples, count)
    out = _gfsk(z) if modulation == "GFSK" else _linear(z, modulation)
    if modulation in ("BPSK", "QPSK", "8PSK"):
        par.snr_m2m4_db = m2m4_snr_db(out.constellation)
    if len(out.bits):
        out.analyses = [analyze(out.bits) for analyze in BITSTREAM_ANALYZERS]
    return out

"""Synthetic RF signals: 10 modulation classes, RF impairments, and the six demo captures.

All frequencies here are normalised to the sample rate. SNR is signal power over the noise power in
the full sampled bandwidth, the convention of the public AMC datasets.

    python -m backend.data.rf_generator     # rewrites demo_captures/
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.special import erf

CLASSES = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "GFSK", "AM-DSB", "WBFM", "OFDM")
FRAME = 1024
SPAN = 8  # pulse half-length in symbols
DEMO_DIR = Path(__file__).resolve().parents[2] / "demo_captures"


def _qam(m: int) -> np.ndarray:
    a = np.arange(1 - m, m, 2)
    c = (a[:, None] + 1j * a[None, :]).ravel()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


# BPSK: bit 1 = +1. QPSK: index = 2*b0 + b1, b0 sets the sign of I and b1 the sign of Q.
CONSTELLATIONS: dict[str, np.ndarray] = {
    "BPSK": np.array([-1, 1], complex),
    "QPSK": np.array([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j]) / np.sqrt(2),
    "8PSK": np.exp(2j * np.pi * np.arange(8) / 8),
    "16QAM": _qam(4),
    "64QAM": _qam(8),
    "PAM4": np.array([-3, -1, 1, 3], complex) / np.sqrt(5),
}


def rrc(t: np.ndarray, alpha: float) -> np.ndarray:
    """Unit-energy root-raised-cosine pulse, t in symbols."""
    t = np.where(np.abs(t) < 1e-8, 1e-8, t)
    singular = np.abs(np.abs(4 * alpha * t) - 1) < 1e-6
    ts = np.where(singular, t + 1e-4, t)
    return (np.sin(np.pi * ts * (1 - alpha)) + 4 * alpha * ts * np.cos(np.pi * ts * (1 + alpha))) / (
        np.pi * ts * (1 - (4 * alpha * ts) ** 2))


def _gauss_pulse(t: np.ndarray, bt: float) -> np.ndarray:
    c = np.pi * bt * np.sqrt(2 / np.log(2))
    return 0.5 * (erf(c * (t + 0.5)) - erf(c * (t - 0.5)))


def _shape(sym: np.ndarray, sps: float, n: int, t0: float, pulse: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Pulse-shape at any (fractional) samples-per-symbol. Symbol k peaks at sample (k - SPAN - t0) * sps."""
    t = np.arange(n) / sps + t0 + SPAN
    k = np.floor(t).astype(int)
    out = np.zeros(n, sym.dtype)
    for d in range(-SPAN + 1, SPAN + 1):
        i = k + d
        ok = (i >= 0) & (i < len(sym))
        out[ok] += sym[i[ok]] * pulse(t[ok] - i[ok])
    return out


def _message(n: int, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    """Band-limited noise standing in for audio, peak 1."""
    f = np.fft.rfftfreq(n)
    s = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * ((f >= lo) & (f <= hi))
    s[1] += 1e-9
    m = np.fft.irfft(s, n)
    return m / np.abs(m).max()


@dataclass
class Clean:
    x: np.ndarray      # unit power
    bits: np.ndarray   # transmitted bits, empty for classes the demodulator does not decode


def modulate(kind: str, n: int, rng: np.random.Generator, *, sps: float | None = None, alpha: float | None = None,
             h: float | None = None, audio: tuple[float, float] | None = None, depth: float | None = None,
             deviation: float | None = None, nfft: int | None = None, cp: int | None = None,
             occupancy: float | None = None, bt: float | None = None, manchester: bool = False, load: float = 1) -> Clean:
    """One clean signal. Every unset parameter is drawn at random."""
    sps = sps or rng.uniform(3.5, 10)
    nsym = int(n / sps) + 2 * SPAN + 3
    bits = np.zeros(0, np.uint8)
    if kind in CONSTELLATIONS:
        a = alpha or rng.uniform(0.2, 0.5)
        points = CONSTELLATIONS[kind]
        idx = rng.integers(len(points), size=nsym)
        if manchester:  # only meaningful for BPSK: every bit is sent as two opposite half-symbols
            idx = np.repeat(idx, 2)[:nsym] ^ (np.arange(nsym) & 1)
        if kind == "BPSK":
            bits = idx.astype(np.uint8)
        elif kind == "QPSK":
            bits = np.stack([idx >> 1, idx & 1], 1).ravel().astype(np.uint8)
        x = _shape(points[idx], sps, n, rng.random(), lambda t: rrc(t, a))
    elif kind == "GFSK":
        h = h or rng.uniform(0.35, 0.8)
        bt = bt or rng.uniform(0.3, 0.6)
        bits = rng.integers(2, size=nsym, dtype=np.uint8)
        if manchester:
            bits = np.repeat(bits, 2)[:nsym] ^ (np.arange(nsym) & 1).astype(np.uint8)
        f = _shape(2.0 * bits - 1, sps, n, rng.random(), lambda t: _gauss_pulse(t, bt))
        x = np.exp(2j * np.pi * np.cumsum(f * h / 2 / sps))
    elif kind == "AM-DSB":
        lo, hi = audio or (0.002, rng.uniform(0.02, 0.1))
        x = 1 + (depth or rng.uniform(0.5, 1.0)) * _message(n, lo, hi, rng) + 0j
    elif kind == "WBFM":
        lo, hi = audio or (0.001, rng.uniform(0.01, 0.035))
        dev = deviation or min(0.2, hi * rng.uniform(3, 8))
        x = np.exp(2j * np.pi * dev * np.cumsum(_message(n, lo, hi, rng)))
    elif kind == "OFDM":
        nfft = nfft or int(rng.choice([64, 128, 256]))
        cp = cp or nfft // int(rng.choice([4, 8, 16]))
        half = min(max(4, int(nfft * (occupancy or rng.uniform(0.2, 0.85)) / 2)), nfft // 2 - 1)
        blocks = n // (nfft + cp) + 2
        points = CONSTELLATIONS[str(rng.choice(["QPSK", "16QAM"]))]
        grid = np.zeros((blocks, nfft), complex)
        used = np.r_[1:half + 1, -half:0]
        grid[:, used] = points[rng.integers(len(points), size=(blocks, len(used)))]
        if load < 1:  # idle resource blocks of 12 subcarriers carry only every sixth subcarrier, as pilots
            idle = np.repeat(rng.random((blocks, nfft // 12 + 1)) > load, 12, axis=1)[:, :nfft]
            grid[idle & (np.arange(nfft) % 6 != 0)] = 0
        t = np.fft.ifft(grid, axis=1)
        start = rng.integers(nfft + cp)
        x = np.concatenate([t[:, nfft - cp:], t], 1).ravel()[start:start + n]
    else:
        raise ValueError(f"unknown modulation {kind}")
    return Clean((x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(complex), bits)


def impair(x: np.ndarray, rng: np.random.Generator, *, snr_db: float, cfo: float = 0, drift: float = 0,
           phase_noise: float = 0, iq_gain_db: float = 0, iq_phase_deg: float = 0, lo_leak_db: float | None = None,
           spurs: tuple[tuple[float, float], ...] = ()) -> np.ndarray:
    """Apply impairments to a unit-power signal in transmit-to-receive order.

    drift: cycles/sample^2. phase_noise: rad/sqrt(sample). lo_leak_db and spur levels: dB relative to the signal.
    """
    n = len(x)
    t = np.arange(n)
    phase = 2 * np.pi * (cfo * t + 0.5 * drift * (t - n / 2) ** 2) + rng.uniform(0, 2 * np.pi)
    if phase_noise:
        phase = phase + np.cumsum(rng.normal(scale=phase_noise, size=n))
    y = x * np.exp(1j * phase)
    for f, level in spurs:
        y = y + 10 ** (level / 20) * np.exp(1j * (2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)))
    y = y + np.sqrt(10 ** (-snr_db / 10) / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    if iq_gain_db or iq_phase_deg:
        g, p = 10 ** (iq_gain_db / 20), np.deg2rad(iq_phase_deg)
        y = g * y.real + 1j * (y.imag * np.cos(p) + y.real * np.sin(p))
    if lo_leak_db is not None:
        y = y + 10 ** (lo_leak_db / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    return y


def training_frame(kind: str, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """One randomly impaired 1024-sample frame at unit power."""
    on = rng.random(5) < 0.35
    y = impair(modulate(kind, FRAME, rng).x, rng, snr_db=snr_db, cfo=rng.uniform(-0.03, 0.03),
               drift=rng.uniform(-1, 1) * 5e-6 * on[0], phase_noise=rng.uniform(0, 0.01) * on[1],
               iq_gain_db=rng.uniform(-1.5, 1.5) * on[2], iq_phase_deg=rng.uniform(-6, 6) * on[2],
               lo_leak_db=rng.uniform(-30, -8) if on[3] else None,
               spurs=((rng.uniform(-0.5, 0.5), rng.uniform(-25, -2)),) if on[4] else ())
    return (y / np.sqrt(np.mean(np.abs(y) ** 2))).astype(np.complex64)


def field_frame(kind: str, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """A frame closer to off-air recordings: wider signal parameters, line coding, idle OFDM blocks, two-path
    propagation, a receiver filter that colours the noise, burst edges and 8-bit samples."""
    def log_uniform(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    kw: dict = {}
    if kind in CONSTELLATIONS:
        a = rng.uniform(0.12, 0.9)
        kw = {"alpha": a, "sps": log_uniform(1.05 * (1 + a), 14), "manchester": kind == "BPSK" and rng.random() < 0.25}
        width = (1 + a) / kw["sps"]
    elif kind == "GFSK":
        h = log_uniform(0.3, 6)
        kw = {"h": h, "sps": log_uniform(max(3, (1 + h) / 0.8), 24), "bt": rng.uniform(0.3, 1.5), "manchester": rng.random() < 0.3}
        width = (1 + h) / kw["sps"]
    elif kind == "AM-DSB":
        hi = log_uniform(0.01, 0.15)
        kw, width = {"audio": (rng.uniform(0.0005, 0.004), hi), "depth": rng.uniform(0.2, 1)}, 2 * hi
    elif kind == "WBFM":
        hi = log_uniform(0.008, 0.08)
        kw = {"audio": (rng.uniform(0.0005, 0.002), hi), "deviation": rng.uniform(max(0.04, 1.5 * hi), 0.35)}
        width = min(2 * (kw["deviation"] * 0.6 + hi), 1)
    else:
        nfft, used = int(rng.choice([64, 128, 256, 512, 1024])), rng.uniform(0.2, 1)
        kw = {"nfft": nfft, "cp": nfft // int(rng.choice([4, 8, 14, 16])), "occupancy": used, "load": rng.uniform(0.2, 1.3)}
        width = 0.7 * used
    x = modulate(kind, FRAME, rng, **kw).x
    on = rng.random(9) < 0.3
    if on[0]:
        x = x + rng.uniform(0, 0.5) * np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.roll(x, rng.integers(1, 7))
    if on[1] and on[2]:
        edge = int(rng.uniform(0.05, 0.4) * FRAME)
        x[slice(None, edge) if rng.random() < 0.5 else slice(-edge, None)] = 0
    y = impair(x, rng, snr_db=snr_db, cfo=rng.uniform(-0.03, 0.03) * min(1, 2 * width), drift=rng.uniform(-1, 1) * 5e-6 * on[3],
               phase_noise=rng.uniform(0, 0.01) * on[4], iq_gain_db=rng.uniform(-1.5, 1.5) * on[5],
               iq_phase_deg=rng.uniform(-6, 6) * on[5], lo_leak_db=rng.uniform(-30, -8) if on[6] else None,
               spurs=((rng.uniform(-0.5, 0.5), rng.uniform(-25, -2)),) if on[7] else ())
    if rng.random() < 0.6:
        passband = rng.uniform(min(1.05 * width, 1), 1)
        offset = rng.uniform(-1, 1) * max(passband - width, 0) / 2
        distance = np.abs(np.fft.fftfreq(FRAME) - offset) - passband / 2
        y = np.fft.ifft(np.fft.fft(y) * np.maximum(1 / (1 + np.exp(np.clip(distance / 0.006, -50, 50))), 10 ** rng.uniform(-4, -1.5)))
    if on[8]:
        scale = np.abs(y).max() * rng.uniform(0.6, 4) / 127
        y = np.clip(np.round(y.real / scale), -127, 127) + 1j * np.clip(np.round(y.imag / scale), -127, 127)
    return (y / np.sqrt(np.mean(np.abs(y) ** 2) + 1e-12)).astype(np.complex64)


def make_dataset(frames: int, seed: int, snr: tuple[float, float] = (-10, 20), field: float = 0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced (frames, labels, snrs). `field` is the share of field_frame() frames; they get 10 dB more SNR."""
    rng = np.random.default_rng(seed)
    y = np.arange(frames) % len(CLASSES)
    s = rng.uniform(*snr, size=frames)
    in_field = np.arange(frames) // len(CLASSES) % 100 < 100 * field
    s[in_field] += 10
    x = np.stack([(field_frame if f else training_frame)(CLASSES[k], v, rng) for k, v, f in zip(y, s, in_field)])
    return x, y.astype(np.int64), s.astype(np.float32)


# ---------------------------------------------------------------- demo captures

def _save_iq(path: Path, x: np.ndarray) -> None:
    (0.5 * x / np.abs(x).max()).astype(np.complex64).tofile(path)


def write_demos(out: Path = DEMO_DIR) -> list[dict]:
    out.mkdir(exist_ok=True)
    n, index = 1 << 17, []

    def add(name: str, title: str, note: str, fs: float, truth: dict, bits: np.ndarray | None = None) -> None:
        if bits is not None:
            truth["bits"] = "".join(map(str, bits[:4096]))
        index.append({"filename": name, "title": title, "note": note, "sample_rate_hz": fs, "truth": truth})

    rng, fs = np.random.default_rng(1), 1e6
    c = modulate("QPSK", n, rng, sps=10, alpha=0.35)
    _save_iq(out / "clean_qpsk_100ksps.iq", impair(c.x, rng, snr_db=25, cfo=1500 / fs))
    add("clean_qpsk_100ksps.iq", "Clean QPSK", "100 kBd, 25 dB SNR", fs,
        {"modulation": "QPSK", "symbol_rate_baud": 100e3, "cfo_hz": 1500, "snr_db": 25, "anomalies": []}, c.bits)

    rng = np.random.default_rng(2)
    c = modulate("16QAM", n, rng, sps=8, alpha=0.35)
    _save_iq(out / "noisy_16qam_snr4db.iq", impair(c.x, rng, snr_db=4, cfo=-2200 / fs))
    add("noisy_16qam_snr4db.iq", "Noisy 16QAM", "125 kBd, 4 dB SNR", fs,
        {"modulation": "16QAM", "symbol_rate_baud": 125e3, "cfo_hz": -2200, "snr_db": 4, "anomalies": []})

    rng = np.random.default_rng(3)
    c = modulate("BPSK", n, rng, sps=8, alpha=0.3)
    _save_iq(out / "drifting_bpsk_spur.iq", impair(c.x, rng, snr_db=18, cfo=12e3 / fs, drift=10e3 / fs**2,
                                                   lo_leak_db=-14, spurs=((210e3 / fs, -12),)))
    add("drifting_bpsk_spur.iq", "Drifting BPSK", "Carrier drift, spur, LO leakage", fs,
        {"modulation": "BPSK", "symbol_rate_baud": 125e3, "cfo_hz": 12e3, "snr_db": 18, "drift_hz_per_s": 10e3,
         "spur_hz": 210e3, "anomalies": ["carrier_drift", "lo_leakage", "spur"]}, c.bits)

    rng, fs = np.random.default_rng(4), 250e3
    c = modulate("GFSK", n, rng, sps=10, h=0.5)
    y = impair(c.x, rng, snr_db=20, cfo=1800 / fs)
    pcm = np.stack([y.real, y.imag], 1) / np.abs(y).max() * 0.7 * 32767
    wavfile.write(out / "stereo_gfsk_iq.wav", int(fs), pcm.astype(np.int16))
    add("stereo_gfsk_iq.wav", "GFSK stereo WAV", "I/Q on two channels, 25 kBd", fs,
        {"modulation": "GFSK", "symbol_rate_baud": 25e3, "cfo_hz": 1800, "snr_db": 20, "anomalies": []}, c.bits)

    rng, fs = np.random.default_rng(5), 192e3
    m = 2 * n
    c = modulate("AM-DSB", m, rng, audio=(200 / fs, 5000 / fs), depth=0.9)
    t = np.arange(m)
    y = np.real(c.x * np.exp(2j * np.pi * 40e3 / fs * t)) * np.sqrt(2)
    y = y + 10 ** (-15 / 20) * rng.normal(size=m)
    wavfile.write(out / "real_passband_am.wav", int(fs), (y / np.abs(y).max() * 0.7 * 32767).astype(np.int16))
    add("real_passband_am.wav", "AM real passband", "One channel, 40 kHz carrier", fs,
        {"modulation": "AM-DSB", "symbol_rate_baud": None, "cfo_hz": 40e3, "snr_db": 15, "anomalies": []})

    rng, fs = np.random.default_rng(6), 2e6
    c = modulate("OFDM", n, rng, nfft=128, cp=16, occupancy=0.6)
    y = impair(c.x, rng, snr_db=20, cfo=3000 / fs, spurs=((260e3 / fs, -6),))
    gap = slice(int(0.62 * n), int(0.62 * n) + 6000)
    y[gap] = 0.02 * (rng.normal(size=6000) + 1j * rng.normal(size=6000))
    _save_iq(out / "ofdm_jammed_burst.iq", y)
    add("ofdm_jammed_burst.iq", "Jammed OFDM", "In-band jammer and a 3 ms dropout", fs,
        {"modulation": "OFDM", "symbol_rate_baud": None, "cfo_hz": 3000, "snr_db": 20, "spur_hz": 260e3,
         "subcarrier_spacing_hz": fs / 128, "anomalies": ["dropout", "spur"]})

    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


if __name__ == "__main__":
    for d in write_demos():
        print(d["filename"], {k: v for k, v in d["truth"].items() if k != "bits"})

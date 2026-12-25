"""Stage 2: blind parameter extraction (PSD, bandwidth, SNR, carrier, symbol rate, spectrogram)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import binary_closing, label, median_filter, uniform_filter1d
from scipy.signal import welch
from scipy.stats import theilslopes

from .loader import Capture

EPS = 1e-20


def db(p):
    return 10 * np.log10(np.maximum(p, EPS))


@dataclass
class Line:
    freq_hz: float
    excess_db: float   # above the neighbouring bins
    power: float       # line power in PSD units * bins


@dataclass
class Parameters:
    freqs: np.ndarray          # baseband Hz
    psd: np.ndarray            # linear, unit-RMS signal sums to 1
    noise_floor: float         # linear, per bin
    band_hz: tuple[float, float]
    obw_hz: float
    bw3_hz: float
    snr_db: float              # signal power / noise power in the full sampled bandwidth
    snr_inband_db: float       # signal power / noise power inside the occupied bandwidth
    cfo_hz: float
    cfo_method: str
    cfo_order: int             # power that exposes the carrier line; 0 = spectral centroid
    drift_hz_s: float          # 0 when not significant
    drift_sigma: float         # drift over the capture / its standard error
    symbol_rate: float | None
    symbol_rate_method: str
    symbol_rate_autocorr: float | None
    lines: list[Line]          # narrowband lines that are not the signal's own carrier
    ofdm_useful_samples: int | None
    snr_m2m4_db: float | None = None


def power_spectrum(x: np.ndarray, fs: float, max_nfft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    nfft = int(np.clip(2 ** int(np.log2(len(x) / 8)), 256, max_nfft))
    f, p = welch(x, fs, "hann", nfft, return_onesided=False, detrend=False, scaling="density")
    return np.fft.fftshift(f), np.fft.fftshift(p) * fs / nfft


def _parabolic(p: np.ndarray, i: int) -> float:
    """Fractional peak offset from three points, on a log scale."""
    if not 0 < i < len(p) - 1:
        return 0.0
    a, b, c = np.log(p[i - 1:i + 2] + EPS)
    d = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) if d < 0 else 0.0


def find_lines(f: np.ndarray, p: np.ndarray, min_excess_db: float = 10) -> list[Line]:
    """Spectral lines that stand above the median level on *both* sides, so band edges do not count."""
    med = median_filter(p, 15, mode="wrap")
    side = np.maximum(np.roll(med, 12), np.roll(med, -12))
    excess = db(p) - db(side)
    out = []
    for i in np.flatnonzero((excess > min_excess_db) & (p > 1e-3 * med.max())):
        around = np.arange(i - 4, i + 5) % len(p)
        if p[i] >= p[around].max():
            power = float(np.maximum(p[around] - side[i], 0).sum())
            out.append(Line(float(f[i] + _parabolic(p, i) * (f[1] - f[0])), float(excess[i]), power))
    return sorted(out, key=lambda line: -line.excess_db)


def occupied_band(f: np.ndarray, p: np.ndarray) -> tuple[float, float, float, float, float]:
    """(low, high, centroid, -3 dB width, noise floor per bin) of the strongest emission.

    Works on a median-filtered PSD so spurs neither widen nor capture the band.
    """
    k = len(p)
    smooth = uniform_filter1d(median_filter(p, k // 64 | 1, mode="wrap"), max(k // 128, 1), mode="wrap")
    floor = float(np.percentile(smooth, 8))
    mask = smooth > 1.5 * floor
    if mask.sum() < k // 128:  # signal narrower than the median window: use the PSD itself
        smooth, mask = p, p > max(4 * floor, 0.01 * p.max())
    regions, count = label(binary_closing(mask, np.ones(k // 25 | 1)) | mask)
    excess = np.maximum(smooth - floor, 0)
    if not count or excess.sum() <= 0:
        return float(f[0]), float(f[-1]), 0.0, float(f[-1] - f[0]), floor
    best = 1 + int(np.argmax([excess[regions == r].sum() for r in range(1, count + 1)]))
    e = np.where(regions == best, excess, 0)
    c = np.cumsum(e) / e.sum()
    lo, hi = np.interp([0.005, 0.995], c, f)
    strong = np.flatnonzero(e > e.max() / 2)
    return float(lo), float(hi), float((e * f).sum() / e.sum()), float(f[strong[-1]] - f[strong[0]] + f[1] - f[0]), floor


def channelize(x: np.ndarray, fs: float, center: float, width: float, slope: float = 0.0,
               notches: tuple[float, ...] = ()) -> np.ndarray:
    """Remove carrier offset (and linear drift about mid-capture), then keep +-width/2."""
    n = sfft.prev_fast_len(len(x))
    t = np.arange(n) / fs
    mix = np.exp(-2j * np.pi * (center * t + 0.5 * slope * (t - n / fs / 2) ** 2))
    if notches:
        spec, f = sfft.fft(x[:n]), sfft.fftfreq(n, 1 / fs)
        for line in notches:
            spec[np.abs(f - line) < max(fs / 4096, 3 * fs / n)] = 0
        x = sfft.ifft(spec)
    spec = sfft.fft(x[:n] * mix)
    spec[np.abs(sfft.fftfreq(n, 1 / fs)) > width / 2] = 0
    return sfft.ifft(spec)


def _power_line(y: np.ndarray, fs: float, order: int, reach: float) -> tuple[float, float]:
    """Carrier offset from the line in the spectrum of y**order, and its height over the median."""
    nfft = int(np.clip(2 ** int(np.log2(len(y) / 8)), 256, 16384))
    f, p = welch(y ** order, fs, "hann", nfft, return_onesided=False, detrend=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    near = np.flatnonzero(np.abs(f) <= order * reach)
    if len(near) < 16:
        return 0.0, 0.0
    i = near[np.argmax(p[near])]
    return float((f[i] + _parabolic(p, i) * fs / nfft) / order), float(p[i] / np.median(p[near]))


def _drift(y: np.ndarray, fs: float, order: int, reach: float, obw: float) -> tuple[float, float]:
    """(slope Hz/s, significance) of the carrier over the capture."""
    segments = min(32, len(y) // 1024)
    if segments < 8:
        return 0.0, 0.0
    size = len(y) // segments
    parts = y[: segments * size].reshape(segments, size) ** max(order, 1)
    nfft = sfft.next_fast_len(4 * size) if order else size
    p = np.abs(np.fft.fftshift(sfft.fft(parts * np.hanning(size), nfft, axis=1), axes=1)) ** 2
    f = np.fft.fftshift(sfft.fftfreq(nfft, 1 / fs))
    if order:
        near = np.flatnonzero(np.abs(f) <= order * reach)
        track = f[near[np.argmax(p[:, near], axis=1)]] / order
    else:
        track = (p * f).sum(1) / p.sum(1)
    t = (np.arange(segments) + 0.5) * size / fs
    slope, icept, *_ = theilslopes(track, t)
    error = max(1.5 * np.median(np.abs(track - slope * t - icept)), fs / nfft / max(order, 1) / 4) * np.sqrt(12 / segments)
    total = abs(slope) * len(y) / fs
    return float(slope), float(total / error) if total > (0.001 if order else 0.03) * obw else 0.0


def _symbol_rate(y: np.ndarray, fs: float, obw: float) -> tuple[float | None, str]:
    """Cyclostationary line in |y|^2 (linear modulation) or in squared instantaneous frequency (FSK)."""
    y = y[: 1 << 18]
    inst = np.angle(y[1:] * np.conj(y[:-1]))
    inst = np.clip(inst - np.median(inst), *np.percentile(inst - np.median(inst), [1, 99]))
    best: tuple[float, float | None, str] = (30.0, None, "not detected")  # 30 = false-alarm threshold over the median
    for name, feature in (("squared envelope", np.abs(y) ** 2), ("squared instantaneous frequency", inst ** 2)):
        n = len(feature)
        p = np.abs(sfft.rfft((feature - feature.mean()) * np.hanning(n))) ** 2
        lo, hi = int(0.35 * obw * n / fs), min(int(1.4 * obw * n / fs), len(p) - 2)
        if hi - lo < 32:
            continue
        # Compare with the higher of the two sides, so the edge of an audio spectrum is not taken for a line.
        med = np.pad(median_filter(p[: hi + 200], 101, mode="nearest"), 56, mode="edge")
        ratio = p[lo:hi] / (np.maximum(med[lo:hi], med[lo + 112:hi + 112]) + EPS)
        i = int(np.argmax(ratio))
        if ratio[i] > best[0]:
            best = (float(ratio[i]), (lo + i + _parabolic(p, lo + i)) * fs / n, name)
    return best[1], best[2]


def _symbol_rate_autocorr(y: np.ndarray, fs: float, obw: float) -> float | None:
    """Coarse cross-check: first periodicity in the autocorrelation of the envelope's activity."""
    e = np.abs(np.diff(y[: 1 << 18])) ** 2
    e -= e.mean()
    n = sfft.next_fast_len(2 * len(e))
    r = sfft.irfft(np.abs(sfft.rfft(e, n)) ** 2, n)[: int(6 * fs / obw) + 3]
    lo, hi = max(int(fs / (1.1 * obw)), 2), min(int(np.ceil(fs / (0.35 * obw))), len(r) - 2)
    peaks = [i for i in range(lo, hi + 1) if r[i] > r[i - 1] and r[i] >= r[i + 1]]
    if not peaks:
        return None
    i = max(peaks, key=lambda j: r[j])
    a, b, c = r[i - 1:i + 2]
    return float(fs / (i + 0.5 * (a - c) / (a - 2 * b + c)))


def _cyclic_prefix(y: np.ndarray, fs: float, obw: float) -> int | None:
    """OFDM repeats the end of each symbol, so the signal correlates with itself one FFT length later."""
    n = sfft.next_fast_len(2 * len(y))
    r = np.abs(sfft.ifft(np.abs(sfft.fft(y, n)) ** 2))
    lo, hi = int(16 * fs / obw), min(len(y) // 8, 20000)
    if hi - lo < 16:
        return None
    r = r[lo:hi] / r[0]
    i = int(np.argmax(r))
    return lo + i if r[i] > max(0.04, 8 / np.sqrt(len(y) * obw / fs)) else None


def m2m4_snr_db(symbols: np.ndarray) -> float | None:
    """Moment-based SNR for constant-modulus symbols (PSK)."""
    p = np.abs(symbols) ** 2
    m2, m4 = p.mean(), (p ** 2).mean()
    s = np.sqrt(max(2 * m2 ** 2 - m4, 0))
    return float(db(s / (m2 - s))) if 0 < s < m2 else None


def extract(cap: Capture) -> Parameters:
    x, fs = cap.active, cap.fs
    f, p = power_spectrum(x, fs)
    lo, hi, center, bw3, floor = occupied_band(f, p)
    obw = max(hi - lo, 2 * (f[1] - f[0]))

    # A line near the middle that outweighs the rest of the band is an AM-style carrier, i.e. signal.
    lines = find_lines(f, p)
    inside = (f >= lo - 0.1 * obw) & (f <= hi + 0.1 * obw)
    in_band = float(np.maximum(p[inside] - floor, 0).sum())
    carrier = next((q for q in lines if abs(q.freq_hz - (lo + hi) / 2) < 0.1 * obw
                    and q.power > 0.33 * in_band), None)
    if carrier is None and lines:
        # Sidebands can be buried in noise: a line holding most of the power is then the signal itself.
        top = max(lines, key=lambda q: q.power)
        contained = lo - 0.1 * obw <= top.freq_hz <= hi + 0.1 * obw
        if top.power > 3 * (in_band - top.power * contained):
            carrier, in_band, obw = top, top.power, 4 * (f[1] - f[0])
            lo, hi, bw3 = top.freq_hz - obw / 2, top.freq_hz + obw / 2, 1.5 * (f[1] - f[0])
    spurs = [q for q in lines if q is not carrier]
    signal = max(in_band - sum(q.power for q in spurs if lo <= q.freq_hz <= hi), EPS)
    noise = max(floor * len(p), EPS)

    notches = tuple(q.freq_hz for q in spurs)
    width, reach = 1.4 * obw, 0.12 * obw
    y = channelize(x, fs, carrier.freq_hz if carrier else center, width, notches=notches)
    order, method = 0, "spectral centroid"
    if carrier:
        order, method = 1, "carrier line"
    else:
        for m in (2, 4):
            if _power_line(y, fs, m, reach)[1] > 8:
                order, method = m, f"line in the spectrum of x^{m}"
                break
    slope, sigma = _drift(y, fs, order, reach, obw)
    slope = slope if sigma > 6 else 0.0
    cfo = carrier.freq_hz if carrier else center
    if slope:
        y = channelize(x, fs, cfo, width, slope, notches)
    if order:
        cfo += _power_line(y, fs, order, reach)[0]
    useful = _cyclic_prefix(y, fs, obw)
    # OFDM has cyclic lines of its own, at multiples of its block rate; they are not a single-carrier clock.
    rate, rate_method = (None, "cyclic prefix found: OFDM") if useful else _symbol_rate(y, fs, obw)
    return Parameters(
        freqs=f, psd=p, noise_floor=floor, band_hz=(lo, hi), obw_hz=obw, bw3_hz=bw3,
        snr_db=float(db(signal / noise)), snr_inband_db=float(db(signal / noise * fs / obw)),
        cfo_hz=cfo, cfo_method=method, cfo_order=order, drift_hz_s=slope, drift_sigma=sigma,
        symbol_rate=rate, symbol_rate_method=rate_method, symbol_rate_autocorr=_symbol_rate_autocorr(y, fs, obw),
        lines=spurs, ofdm_useful_samples=useful)


def spectrogram(x: np.ndarray, nfft: int = 256, rows: int = 256) -> np.ndarray:
    """(time, frequency) power in dB. Every sample contributes; short frames are averaged into rows."""
    frames = len(x) // nfft
    hop = nfft if frames >= rows else max((len(x) - nfft) // (rows - 1), 1)
    view = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    p = np.abs(np.fft.fftshift(sfft.fft(view * np.hanning(nfft), axis=1), axes=1)) ** 2 / (nfft * nfft * 0.375)
    group = max(len(p) // rows, 1)
    p = p[: len(p) // group * group].reshape(-1, group, nfft).mean(1)[:rows]
    return db(p)

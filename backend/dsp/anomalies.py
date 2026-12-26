"""Stage 4a: carrier and hardware anomaly detectors. Each returns only the findings that cross its threshold."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from .loader import Capture
from .parameters import Parameters, db, power_spectrum


@dataclass
class Finding:
    type: str
    severity: str          # low | medium | high
    metric_value: float
    threshold: float
    unit: str
    description: str
    freq_hz: float | None = None


def _grade(value: float, medium: float, high: float) -> str:
    return "high" if value >= high else "medium" if value >= medium else "low"


def lo_leakage(cap: Capture, par: Parameters, modulation: str) -> list[Finding]:
    if cap.real_passband or (modulation == "AM-DSB" and abs(par.cfo_hz) < cap.fs / 2048):
        return []  # no I/Q mixer in the path, or the line at 0 Hz is the AM carrier itself
    f, p = power_spectrum(cap.raw, cap.fs)
    i = int(np.argmin(np.abs(f)))
    excess = float(db(p[i]) - db(np.median(np.r_[p[i - 20:i - 3], p[i + 4:i + 21]])))
    limit = 8.0
    if excess < limit:
        return []
    return [Finding("lo_leakage", _grade(excess, 15, 25), excess, limit, "dB",
                    f"Bin at 0 Hz is {excess:.1f} dB above its neighbours: local-oscillator leakage or ADC DC offset.",
                    cap.center_hz)]


def iq_imbalance(cap: Capture, par: Parameters, modulation: str) -> list[Finding]:
    """A circular signal has E[x^2] = 0. Gain or phase error between I and Q breaks that."""
    if cap.real_passband:
        return []
    x = cap.active - cap.active.mean()
    duration = len(x) / cap.fs
    if modulation in ("BPSK", "PAM4", "AM-DSB") and abs(2 * par.cfo_hz) < 8 / duration:
        return []  # these are non-circular by design and only average out when the carrier offset rotates them
    i2, q2 = np.mean(x.real ** 2), np.mean(x.imag ** 2)
    gain_db = float(10 * np.log10(i2 / q2))
    phase = float(np.degrees(np.arcsin(np.clip(np.mean(x.real * x.imag) / np.sqrt(i2 * q2), -1, 1))))
    rho = abs(np.mean(x ** 2)) / np.mean(np.abs(x) ** 2)
    image_db = float(20 * np.log10(max(rho / 2, 1e-6)))
    limit = -35.0
    if image_db < limit or rho < 5 / np.sqrt(len(x) * par.obw_hz / cap.fs):
        return []
    return [Finding("iq_imbalance", _grade(image_db, -28, -20), image_db, limit, "dBc",
                    f"Mirror image at {image_db:.1f} dBc: I/Q gain error {gain_db:+.2f} dB, quadrature error {phase:+.1f}°.")]


def carrier_drift(cap: Capture, par: Parameters, modulation: str) -> list[Finding]:
    if not par.drift_hz_s:
        return []
    total = abs(par.drift_hz_s) * len(cap.active) / cap.fs
    share = 100 * total / par.obw_hz
    return [Finding("carrier_drift", _grade(share, 1, 5), par.drift_hz_s, 0.0, "Hz/s",
                    f"Carrier moves {par.drift_hz_s:+,.0f} Hz/s, {total:,.0f} Hz over the burst "
                    f"({share:.1f}% of the bandwidth, {par.drift_sigma:.0f}x its measurement error).")]


def spurs(cap: Capture, par: Parameters, modulation: str) -> list[Finding]:
    out, limit = [], 10.0
    for q in par.lines[:8]:
        if not cap.real_passband and abs(q.freq_hz) < 2.5 * cap.fs / len(par.freqs):
            continue  # 0 Hz belongs to the LO leakage detector
        inside = par.band_hz[0] <= q.freq_hz <= par.band_hz[1]
        if inside and modulation == "GFSK" and par.symbol_rate and par.obw_hz > 2.5 * par.symbol_rate:
            continue  # wide FSK has tones of its own
        f = q.freq_hz + cap.center_hz
        out.append(Finding("spur", _grade(q.excess_db, 18, 28), q.excess_db, limit, "dB",
                           f"Narrowband line at {f / 1e3:+,.2f} kHz, {q.excess_db:.1f} dB above the local floor, "
                           f"{'inside the signal band: jamming or interference' if inside else 'outside the signal band'}.", f))
    return out


def clipping_dropout_impulses(cap: Capture, par: Parameters, modulation: str) -> list[Finding]:
    out = []
    clip = 100 * cap.rail_fraction
    if clip > 0.2:
        out.append(Finding("clipping", _grade(clip, 1, 5), clip, 0.2, "%",
                           f"{clip:.2f}% of samples sit on the ADC rails: the front end is overdriven."))
    # Only gaps between active stretches count; silence before or after a burst is not a dropout.
    gaps = [(a[1], b[0]) for a, b in zip(cap.bursts, cap.bursts[1:])]
    if gaps:
        lost = 1e3 * sum(b - a for a, b in gaps) / cap.fs
        out.append(Finding("dropout", _grade(lost / (1e3 * len(cap.iq) / cap.fs), 0.02, 0.1), lost, 0.0, "ms",
                           f"{len(gaps)} gap{'s' if len(gaps) > 1 else ''} with the signal off, {lost:.2f} ms "
                           f"in total, first at {1e3 * gaps[0][0] / cap.fs:.2f} ms: dropout or burst boundary."))
    # Impulses are short, so compare each sample with the power around it rather than with the whole burst.
    p = np.abs(cap.active) ** 2
    q = p / np.maximum(uniform_filter1d(p, 1024), 1e-12)
    excess = float(np.mean(q ** 2) - 2)  # complex Gaussian = 0; every supported modulation is at or below it
    if excess > 0.7:
        out.append(Finding("impulsive_interference", _grade(excess, 2, 10), excess, 0.7, "excess kurtosis",
                           f"Amplitude kurtosis is {excess:.1f} above Gaussian: short impulses, {int((q > 16).sum())} samples "
                           "more than 12 dB over the local mean."))
    return out


DETECTORS = (lo_leakage, iq_imbalance, carrier_drift, spurs, clipping_dropout_impulses)


def detect(cap: Capture, par: Parameters, modulation: str) -> list[dict]:
    rank = {"high": 0, "medium": 1, "low": 2}
    found = [f for detector in DETECTORS for f in detector(cap, par, modulation)]
    return [asdict(f) for f in sorted(found, key=lambda f: rank[f.severity])]

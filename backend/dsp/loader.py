"""Stage 1: read .iq/.cf32/.cs16/.cu8/.wav into complex baseband."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import PurePath

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

MAX_SAMPLES = 1 << 20  # ponytail: only the first ~1M samples are analysed; page through the file if longer captures matter
MIN_SAMPLES = 2048
DEFAULT_FS = 1_000_000.0
DTYPES = ("cf32", "cs16", "cu8")
EXTENSIONS = {".iq": None, ".bin": None, ".cf32": "cf32", ".cfile": "cf32", ".fc32": "cf32",
              ".cs16": "cs16", ".sc16": "cs16", ".cu8": "cu8", ".wav": "wav"}


class CaptureError(ValueError):
    """The file cannot be analysed; the message is safe to show to the user."""


@dataclass
class Capture:
    raw: np.ndarray            # complex64, full scale = 1.0, DC offset intact
    iq: np.ndarray             # complex64, unit RMS, DC removed (unless DC is the signal's own carrier)
    fs: float                  # rate of `raw`/`iq`
    file_fs: float             # rate of the file (2x fs for real passband input)
    center_hz: float           # file frequency that sits at 0 Hz in `iq`
    fmt: str
    dc: complex
    rms: float
    bursts: list[tuple[int, int]]
    rail_fraction: float       # share of samples sitting on the ADC rails
    real_passband: bool
    truncated: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def active(self) -> np.ndarray:
        """Longest active burst."""
        a, b = max(self.bursts, key=lambda s: s[1] - s[0])
        return self.iq[a:b]


def guess_dtype(data: bytes) -> str:
    """Tell cf32, cs16 and cu8 apart from the byte statistics of a headerless file."""
    head = data[: 1 << 18]
    f = np.frombuffer(head[: len(head) // 8 * 8], "<f4")
    with np.errstate(invalid="ignore"):
        mag = np.abs(f)
        plausible = np.isfinite(f) & ((mag == 0) | ((mag > 1e-12) & (mag < 1e6)))
    if len(f) and plausible.mean() > 0.999:
        return "cf32"
    # High bytes of int16 samples cluster near 0x00/0xFF; uint8 samples cluster near 127.5.
    high = np.frombuffer(head[: len(head) // 2 * 2], np.uint8)[1::2].astype(float)
    return "cu8" if (np.abs(high - 127.5) < 64).mean() > 0.5 else "cs16"


def _decode_iq(data: bytes, dtype: str) -> tuple[np.ndarray, float]:
    size = {"cf32": 8, "cs16": 4, "cu8": 2}[dtype]
    data = data[: len(data) // size * size]
    if dtype == "cf32":
        v = np.frombuffer(data, "<f4").astype(np.float32)
        return v[0::2] + 1j * v[1::2], _float_rails(v)
    if dtype == "cs16":
        n = np.frombuffer(data, "<i2").astype(np.int32)
        rails = float((np.abs(n) >= 32767).mean()) if len(n) else 0.0
        v = n.astype(np.float32) / 32768
    else:
        u = np.frombuffer(data, np.uint8)
        rails = float(((u == 0) | (u == 255)).mean()) if len(u) else 0.0
        v = (u.astype(np.float32) - 127.5) / 127.5
    return v[0::2] + 1j * v[1::2], rails


def _float_rails(v: np.ndarray) -> float:
    a = np.abs(v)
    top = float(np.nanmax(a)) if len(a) else 0.0
    return float((a >= top * (1 - 1e-6)).mean()) if top > 0 else 0.0


def _decode_wav(data: bytes) -> tuple[float, np.ndarray, float]:
    try:
        fs, x = wavfile.read(io.BytesIO(data))
    except Exception as e:  # scipy raises several unrelated types on malformed headers
        raise CaptureError(f"Not a readable WAV file: {e}") from e
    if x.ndim == 2 and x.shape[1] > 2:
        raise CaptureError(f"WAV has {x.shape[1]} channels; expected 1 (real) or 2 (I/Q)")
    if x.dtype == np.uint8:
        rails, v = float(((x == 0) | (x == 255)).mean()), (x.astype(np.float32) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        rails = float(((x >= info.max) | (x <= info.min + 1)).mean())
        v = (x / -float(info.min)).astype(np.float32)
    else:
        v = x.astype(np.float32)
        rails = _float_rails(v)
    return float(fs), v, rails


def real_to_baseband(x: np.ndarray, fs: float) -> tuple[np.ndarray, float, float]:
    """Real passband -> complex baseband. The analytic signal only fills 0..fs/2, so moving it
    down by fs/4 and keeping every second sample loses nothing. Returns (iq, fs/2, centre)."""
    a = hilbert(x - x.mean())
    a *= np.array([1, -1j, -1, 1j])[np.arange(len(a)) % 4]
    return a[::2].astype(np.complex64), fs / 2, fs / 4


def find_bursts(x: np.ndarray, win: int = 256) -> list[tuple[int, int]]:
    """Stretches whose smoothed power is within 10 dB of the strong part of the capture."""
    p = uniform_filter1d(np.abs(x) ** 2, win, mode="nearest")
    on = p > 0.1 * np.percentile(p, 90)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0])).reshape(-1, 2)
    merged: list[list[int]] = []
    for a, b in edges:
        if merged and a - merged[-1][1] < win:
            merged[-1][1] = int(b)
        else:
            merged.append([int(a), int(b)])
    return [(a, b) for a, b in merged if b - a >= MIN_SAMPLES] or [(0, len(x))]


def load_capture(data: bytes, filename: str, sample_rate: float | None = None, dtype: str | None = None) -> Capture:
    ext = PurePath(filename).suffix.lower()
    if ext not in EXTENSIONS:
        raise CaptureError(f"Unsupported file type '{ext}'. Use one of: {', '.join(EXTENSIONS)}")
    if dtype and dtype not in DTYPES:
        raise CaptureError(f"Unknown dtype '{dtype}'. Use one of: {', '.join(DTYPES)}")
    if sample_rate is not None and not (np.isfinite(sample_rate) and 1 <= sample_rate <= 1e11):
        raise CaptureError("Sample rate must be between 1 Hz and 100 GHz")

    warnings: list[str] = []
    real, center = False, 0.0
    if ext == ".wav":
        header_fs, v, rails = _decode_wav(data)
        file_fs = sample_rate or header_fs
        if v.ndim == 2 and v.shape[1] == 2:
            x, fmt = v[:, 0] + 1j * v[:, 1], "wav, 2-channel I/Q"
        else:
            real, x, fmt = True, v.reshape(-1), "wav, 1-channel real passband"
    else:
        kind = dtype or EXTENSIONS[ext]
        if kind is None:
            kind = guess_dtype(data)
            warnings.append(f"Sample format detected as {kind} from the data")
        x, rails = _decode_iq(data, kind)
        file_fs, fmt = sample_rate or DEFAULT_FS, f"{kind} interleaved I/Q"
        if sample_rate is None:
            warnings.append("No sample rate given; assumed 1 MHz. Every Hz and baud figure scales with it")

    limit = MAX_SAMPLES * (2 if real else 1)
    truncated = len(x) > limit
    x = x[:limit]
    if truncated:
        warnings.append(f"Only the first {MAX_SAMPLES:,} complex samples were analysed")
    if len(x) < MIN_SAMPLES * (2 if real else 1):
        raise CaptureError(f"Capture too short: {len(x)} samples, need at least {MIN_SAMPLES * (2 if real else 1)}")
    bad = ~np.isfinite(x)
    if bad.any():
        if bad.mean() > 0.01:
            raise CaptureError("The data is full of NaN/Inf values; the sample format is probably wrong")
        x = np.where(bad, 0, x)
        warnings.append(f"{int(bad.sum())} NaN/Inf samples were zeroed")

    fs = file_fs
    if real:
        x, fs, center = real_to_baseband(x, file_fs)
    x = x.astype(np.complex64)
    power = float(np.mean(np.abs(x) ** 2))
    if power <= 1e-20:
        raise CaptureError("The capture is silent (all samples are zero)")
    dc = 0j if real else complex(x.mean())
    # A DC term holding much of the power is an AM carrier tuned to 0 Hz, not leakage: keep it.
    y = x if abs(dc) ** 2 > 0.3 * power else x - np.complex64(dc)
    rms = float(np.sqrt(np.mean(np.abs(y) ** 2)))
    return Capture(raw=x, iq=(y / rms).astype(np.complex64), fs=fs, file_fs=file_fs, center_hz=center, fmt=fmt, dc=dc,
                   rms=rms, bursts=find_bursts(y), rail_fraction=rails, real_passband=real, truncated=truncated,
                   warnings=warnings)

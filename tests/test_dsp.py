"""Every check compares a measurement with the value the signal was generated with."""
import io

import numpy as np
import pytest
from scipy.io import wavfile

from backend.data.rf_generator import CLASSES, FRAME, field_frame, impair, make_dataset, modulate
from backend.dsp.anomalies import detect
from backend.dsp.demodulator import demodulate
from backend.dsp.loader import CaptureError, find_bursts, load_capture
from backend.dsp.parameters import extract

FS, N = 1e6, 1 << 16


def capture(x, fs=FS):
    return load_capture((0.3 * x / np.abs(x).max()).astype(np.complex64).tobytes(), "x.cf32", fs)


def signal(kind, seed=0, snr_db=25, cfo_hz=2000.0, drift_hz_s=0.0, spurs=(), n=N, mod=None, **imp):
    rng = np.random.default_rng(seed)
    c = modulate(kind, n, rng, **(mod or {}))
    return impair(c.x, rng, snr_db=snr_db, cfo=cfo_hz / FS, drift=drift_hz_s / FS**2,
                  spurs=tuple((f / FS, a) for f, a in spurs), **imp), c.bits


def bit_error_rate(got, sent, rotations):
    """Best match over start offset and the carrier phase ambiguity."""
    probe, best = 400, 1.0
    for rotated in rotations(got):
        window = rotated[200:200 + probe]
        errors = [np.mean(window != sent[k:k + probe]) for k in range(0, min(len(sent) - probe, 800))]
        k = int(np.argmin(errors))
        m = min(len(rotated) - 200, len(sent) - k)
        best = min(best, float(np.mean(rotated[200:200 + m] != sent[k:k + m])))
    return best


def qpsk_rotations(bits):
    i, q = bits[0::2], bits[1::2]
    for a, b in ((i, q), (1 - q, i), (1 - i, 1 - q), (q, 1 - i)):
        yield np.stack([a, b], 1).ravel()


# ---------------------------------------------------------------- ingestion

@pytest.mark.parametrize("dtype", ["cf32", "cs16", "cu8"])
def test_iq_formats_decode_and_autodetect(dtype):
    x, _ = signal("QPSK", mod={"sps": 8})
    x = 0.6 * x / np.abs(x).max()
    v = np.stack([x.real, x.imag], 1).ravel()
    data = {"cf32": lambda: v.astype("<f4"), "cs16": lambda: (v * 32767).astype("<i2"),
            "cu8": lambda: np.round(v * 127.5 + 127.5).astype(np.uint8)}[dtype]().tobytes()
    cap = load_capture(data, "capture.iq", FS)
    assert cap.fmt.startswith(dtype)
    assert np.abs(cap.raw - x).max() < 0.01


def test_stereo_wav_is_iq():
    x, _ = signal("QPSK")
    x = 0.6 * x / np.abs(x).max()
    buf = io.BytesIO()
    wavfile.write(buf, 48000, (np.stack([x.real, x.imag], 1) * 32767).astype(np.int16))
    cap = load_capture(buf.getvalue(), "a.wav")
    assert cap.fs == 48000 and not cap.real_passband
    assert np.abs(cap.raw - x).max() < 1e-3


def test_mono_wav_recovers_the_analytic_signal():
    fs, f0 = 48000, 9000.0
    t = np.arange(1 << 16) / fs
    buf = io.BytesIO()
    wavfile.write(buf, fs, (0.5 * np.cos(2 * np.pi * f0 * t)).astype(np.float32))
    cap = load_capture(buf.getvalue(), "a.wav")
    assert cap.real_passband and cap.fs == fs / 2 and cap.center_hz == fs / 4
    spectrum = np.abs(np.fft.fft(cap.raw))
    f = np.fft.fftfreq(len(cap.raw), 1 / cap.fs)[np.argmax(spectrum)] + cap.center_hz
    assert abs(f - f0) < 1
    assert np.sort(spectrum)[-10:].sum() / spectrum.sum() > 0.5  # one tone, no mirror image


@pytest.mark.parametrize("data,name,kwargs", [
    (b"", "a.iq", {}), (b"\0" * 80000, "a.iq", {}), (b"junk", "a.wav", {}), (b"\0" * 80000, "a.exe", {}),
    (b"\0" * 80000, "a.iq", {"dtype": "cf64"}), (b"\0" * 80000, "a.iq", {"sample_rate": -1.0}),
    (np.full(20000, np.nan, "<f4").tobytes(), "a.cf32", {})])
def test_bad_input_is_a_clear_error(data, name, kwargs):
    with pytest.raises(CaptureError):
        load_capture(data, name, **kwargs)


# ---------------------------------------------------------------- parameters

@pytest.mark.parametrize("kind,sps", [("BPSK", 8), ("QPSK", 10), ("8PSK", 6.4), ("16QAM", 8), ("64QAM", 5.3), ("PAM4", 7),
                                      ("GFSK", 10)])
def test_symbol_rate(kind, sps):
    x, _ = signal(kind, snr_db=15, mod={"sps": sps})
    assert extract(capture(x)).symbol_rate == pytest.approx(FS / sps, rel=2e-3)


@pytest.mark.parametrize("kind", ["AM-DSB", "WBFM", "OFDM"])
def test_no_symbol_rate_is_invented(kind):
    x, _ = signal(kind)
    assert extract(capture(x)).symbol_rate is None


@pytest.mark.parametrize("kind,tolerance", [("BPSK", 20), ("QPSK", 20), ("16QAM", 50), ("AM-DSB", 20), ("GFSK", 1500)])
@pytest.mark.parametrize("cfo", [-31e3, 1500, 180e3])
def test_carrier_offset(kind, tolerance, cfo):
    x, _ = signal(kind, cfo_hz=cfo, snr_db=15, mod={"sps": 8})
    assert extract(capture(x)).cfo_hz == pytest.approx(cfo, abs=tolerance)


@pytest.mark.parametrize("kind", ["QPSK", "16QAM", "GFSK", "OFDM", "AM-DSB"])
@pytest.mark.parametrize("snr", [0, 10, 20])
def test_snr(kind, snr):
    x, _ = signal(kind, snr_db=snr)
    assert extract(capture(x)).snr_db == pytest.approx(snr, abs=1.5)


def test_occupied_bandwidth():
    alpha, rate = 0.35, 125e3
    x, _ = signal("QPSK", mod={"sps": 8, "alpha": alpha})
    p = extract(capture(x))
    assert rate < p.obw_hz < rate * (1 + alpha) * 1.05
    assert p.bw3_hz == pytest.approx(rate, rel=0.1)


def test_ofdm_subcarrier_spacing():
    x, _ = signal("OFDM", mod={"nfft": 128, "cp": 16})
    assert extract(capture(x)).ofdm_useful_samples == 128


# ---------------------------------------------------------------- anomalies

def found(x, kind, fs=FS):
    cap = capture(x, fs)
    return {f["type"]: f for f in detect(cap, extract(cap), kind)}


@pytest.mark.parametrize("kind", CLASSES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_clean_signals_raise_no_alarm(kind, seed):
    x, _ = signal(kind, seed, cfo_hz=7000)
    assert found(x, kind) == {}


def test_lo_leakage():
    x, _ = signal("QPSK", cfo_hz=20e3, lo_leak_db=-15)
    assert set(found(x, "QPSK")) == {"lo_leakage"}


def test_iq_imbalance():
    x, _ = signal("QPSK", iq_gain_db=1.0, iq_phase_deg=5)
    f = found(x, "QPSK")
    assert set(f) == {"iq_imbalance"}
    assert "+1.0" in f["iq_imbalance"]["description"] or "+0.9" in f["iq_imbalance"]["description"]


@pytest.mark.parametrize("rate", [-20e3, 20e3])
def test_carrier_drift(rate):
    x, _ = signal("BPSK", drift_hz_s=rate, cfo_hz=9e3, mod={"sps": 8})
    f = found(x, "BPSK")
    assert set(f) == {"carrier_drift"}
    assert f["carrier_drift"]["metric_value"] == pytest.approx(rate, rel=0.1)


@pytest.mark.parametrize("freq", [30e3, 300e3])
def test_spur(freq):
    x, _ = signal("QPSK", spurs=((freq, -12),), mod={"sps": 8})
    f = found(x, "QPSK")
    assert set(f) == {"spur"}
    assert f["spur"]["freq_hz"] == pytest.approx(freq, abs=100)


def test_clipping():
    x, _ = signal("OFDM")
    lim = 1.2 * np.sqrt(0.5)
    assert "clipping" in found(np.clip(x.real, -lim, lim) + 1j * np.clip(x.imag, -lim, lim), "OFDM")


def test_dropout():
    x, _ = signal("QPSK")
    x[30000:34000] *= 0.01
    f = found(x, "QPSK")
    assert f["dropout"]["metric_value"] == pytest.approx(4.0, abs=0.4)


def test_impulses():
    x, _ = signal("QPSK")
    x[np.random.default_rng(0).integers(N, size=60)] += 15
    assert "impulsive_interference" in found(x, "QPSK")


# ---------------------------------------------------------------- demodulation

@pytest.mark.parametrize("kind,rotations", [
    ("BPSK", lambda b: (b, 1 - b)), ("QPSK", qpsk_rotations), ("GFSK", lambda b: (b,))])
@pytest.mark.parametrize("sps,seed", [(8, 1), (6.3, 2), (10, 3)])
def test_bits_are_recovered(kind, rotations, sps, seed):
    x, sent = signal(kind, seed, snr_db=20, cfo_hz=-6e3, mod={"sps": sps})
    cap = capture(x)
    out = demodulate(cap, extract(cap), kind)
    assert out.status == "bits" and len(out.bits) > 0.95 * len(sent)
    assert bit_error_rate(out.bits, sent, rotations) < 1e-3
    assert out.evm_percent < 25


def test_bits_survive_carrier_drift():
    x, sent = signal("BPSK", 4, snr_db=18, cfo_hz=12e3, drift_hz_s=2e4, mod={"sps": 8})
    cap = capture(x)
    assert bit_error_rate(demodulate(cap, extract(cap), "BPSK").bits, sent, lambda b: (b, 1 - b)) < 1e-3


@pytest.mark.parametrize("kind", ["8PSK", "16QAM", "64QAM", "PAM4"])
def test_evm_matches_noise(kind):
    x, _ = signal(kind, snr_db=25, mod={"sps": 8})
    cap = capture(x)
    out = demodulate(cap, extract(cap), kind)
    # 25 dB SNR over the full band + 9 dB matched-filter gain at 8 samples/symbol = 34 dB, i.e. 2% EVM.
    assert out.status == "symbols" and out.evm_percent < 5


# ---------------------------------------------------------------- generator

def test_dataset_is_balanced_and_reproducible():
    x, y, s = make_dataset(200, seed=5)
    assert x.shape == (200, FRAME) and np.isfinite(x).all()
    assert (np.bincount(y) == 20).all() and s.min() >= -10 and s.max() <= 20
    assert np.array_equal(x, make_dataset(200, seed=5)[0])


@pytest.mark.parametrize("kind", CLASSES)
def test_field_frames_are_usable(kind):
    rng = np.random.default_rng(5)
    for _ in range(40):
        x = field_frame(kind, 10, rng)
        assert x.shape == (1024,) and np.isfinite(x).all() and np.mean(np.abs(x) ** 2) == pytest.approx(1, abs=1e-3)


def test_receiver_start_up_click_is_ignored():
    rng = np.random.default_rng(6)
    x = rng.normal(size=20_000) + 1j * rng.normal(size=20_000)
    x[:100] *= 60
    assert find_bursts(x) == [(1024, 20_000)]


def test_short_bursts_are_found():
    rng = np.random.default_rng(7)
    x = 0.05 * (rng.normal(size=200_000) + 1j * rng.normal(size=200_000))
    x[90_000:96_000] += np.exp(0.3j * np.arange(6_000))
    (a, b), = find_bursts(x)
    assert abs(a - 90_000) < 300 and abs(b - 96_000) < 300

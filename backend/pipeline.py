"""Runs all stages on one capture and shapes the JSON result."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np

from backend.dsp.anomalies import detect
from backend.dsp.demodulator import BITSTREAM_ANALYZERS, demodulate
from backend.dsp.loader import load_capture
from backend.dsp.parameters import db, extract, spectrogram
from backend.ml.inference import classify

CLOCKLESS = ("AM-DSB", "WBFM", "OFDM")  # no single-carrier symbol clock to report


def _round(values: np.ndarray, digits: int) -> list:
    return np.round(np.asarray(values, float), digits).tolist()


def _bits(bits: np.ndarray) -> dict:
    whole = bits[: len(bits) // 8 * 8]
    return {"count": len(bits), "binary": "".join(map(str, bits[:512])), "hex": np.packbits(whole)[:256].tobytes().hex()}


def analyze(data: bytes, filename: str, sample_rate: float | None = None, dtype: str | None = None) -> dict:
    cap = load_capture(data, filename, sample_rate, dtype)
    par = extract(cap)
    amc = classify(cap, par)
    label = amc["label"]
    dem = demodulate(cap, par, label)
    anomalies = detect(cap, par, label)

    level = 20 * np.log10(cap.rms)  # back from unit RMS to dB relative to full scale
    psd = par.psd.reshape(-1, max(len(par.psd) // 2048, 1)).max(1)  # keep peaks when thinning
    freqs = par.freqs.reshape(len(psd), -1).mean(1) + cap.center_hz
    shown = dem.constellation[np.linspace(0, len(dem.constellation) - 1, min(2000, len(dem.constellation))).astype(int)]
    clocked = label not in CLOCKLESS
    ofdm = par.ofdm_useful_samples if label == "OFDM" else None
    waterfall = spectrogram(cap.raw)

    return {
        "analysis_id": uuid.uuid4().hex,
        "filename": filename,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": {
            "format": cap.fmt, "sample_rate_hz": cap.file_fs, "baseband_rate_hz": cap.fs, "center_hz": cap.center_hz,
            "samples": len(cap.iq), "duration_s": len(cap.iq) / cap.fs, "truncated": cap.truncated,
            "level_dbfs": level, "dc_offset": [cap.dc.real, cap.dc.imag],
            "bursts_s": [[a / cap.fs, b / cap.fs] for a, b in cap.bursts], "warnings": cap.warnings},
        "modulation": amc,
        "parameters": {
            "symbol_rate_baud": par.symbol_rate if clocked else None,
            "symbol_rate_method": par.symbol_rate_method if clocked else f"not applicable to {label}",
            "symbol_rate_autocorr_baud": par.symbol_rate_autocorr if clocked and par.symbol_rate else None,
            "carrier_hz": par.cfo_hz + cap.center_hz, "carrier_is_absolute": cap.real_passband, "carrier_method": par.cfo_method,
            "drift_hz_per_s": par.drift_hz_s, "obw_hz": par.obw_hz, "bw_3db_hz": par.bw3_hz,
            "band_hz": [par.band_hz[0] + cap.center_hz, par.band_hz[1] + cap.center_hz],
            "snr_db": par.snr_db, "snr_inband_db": par.snr_inband_db, "snr_m2m4_db": par.snr_m2m4_db,
            "noise_floor_dbfs": float(db(par.noise_floor)) + level,
            "ofdm_subcarrier_spacing_hz": cap.fs / ofdm if ofdm else None},
        "anomalies": anomalies,
        "demodulation": {
            "status": dem.status, "note": dem.note, "evm_percent": dem.evm_percent, "evm_kind": dem.evm_kind,
            "rolloff": dem.rolloff, "modulation_index": dem.modulation_index,
            "bits": _bits(dem.bits) if len(dem.bits) else None,
            "bitstream_analyses": dem.analyses, "bitstream_analyzers": len(BITSTREAM_ANALYZERS)},
        "constellation": {"points": [[round(z.real, 3), round(z.imag, 3)] for z in shown.tolist()],
                          "ideal": [[round(z.real, 3), round(z.imag, 3)] for z in dem.ideal.tolist()]},
        "psd": {"freq_hz": _round(freqs, 1), "power_dbfs": _round(db(psd) + level, 2)},
        "spectrogram": {"db": _round(waterfall, 1), "freq_hz": [cap.center_hz - cap.fs / 2, cap.center_hz + cap.fs / 2],
                        "duration_s": len(cap.raw) / cap.fs},
    }

"""Whole-pipeline accuracy on random captures the tests do not use:  python -m tests.benchmark [samples]

Every capture has random symbol rate, pulse shape, carrier offset and phase noise. Writes models/benchmark.json,
unless a capture length is given.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from backend.data.rf_generator import CLASSES, impair, modulate
from backend.dsp.anomalies import detect
from backend.dsp.demodulator import demodulate
from backend.dsp.loader import load_capture
from backend.dsp.parameters import extract
from backend.ml.inference import MODEL_PATH, classify
from tests.test_dsp import bit_error_rate, qpsk_rotations

FS, N, SEEDS, SNRS = 1e6, 1 << 16, 6, (0, 5, 10, 20)
TURNS = {"BPSK": lambda b: (b, 1 - b), "QPSK": qpsk_rotations, "GFSK": lambda b: (b,)}


def run(job: tuple[str, int, int, int]) -> dict:
    torch.set_num_threads(1)
    kind, snr, seed, n = job
    rng = np.random.default_rng([99, CLASSES.index(kind), snr, seed])
    sps, cfo = rng.uniform(3.5, 16), rng.uniform(-0.1, 0.1)
    c = modulate(kind, n, rng, sps=sps)
    x = impair(c.x, rng, snr_db=snr, cfo=cfo, phase_noise=rng.uniform(0, 0.003))
    cap = load_capture((0.4 * x / np.abs(x).max()).astype(np.complex64).tobytes(), "x.cf32", FS)
    par = extract(cap)
    amc = classify(cap, par)
    out = {"kind": kind, "snr": snr, "predicted": amc["label"], "confidence": amc["confidence"],
           "snr_error": par.snr_db - snr, "cfo_error_hz": abs(par.cfo_hz - cfo * FS),
           "false_alarms": [f["type"] for f in detect(cap, par, kind)]}
    if kind not in ("AM-DSB", "WBFM", "OFDM"):
        out["rate_ok"] = par.symbol_rate is not None and abs(par.symbol_rate * sps / FS - 1) < 2e-3
    if kind in TURNS:
        bits = demodulate(cap, par, kind).bits  # true class given, to measure the demodulator on its own
        out["ber"] = bit_error_rate(bits, c.bits, TURNS[kind]) if len(bits) > 2000 else 0.5
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N
    jobs = [(k, s, i, n) for k in CLASSES for s in SNRS for i in range(SEEDS)]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(run, jobs))
    table = []
    for s in SNRS:
        r = [q for q in rows if q["snr"] == s]
        table.append({
            "snr_db": s, "captures": len(r),
            "modulation_accuracy": float(np.mean([q["predicted"] == q["kind"] for q in r])),
            "symbol_rate_found": float(np.mean([q["rate_ok"] for q in r if "rate_ok" in q])),
            "cfo_error_hz_median": float(np.median([q["cfo_error_hz"] for q in r])),
            "snr_error_db_median": float(np.median([abs(q["snr_error"]) for q in r])),
            "captures_with_false_alarm": float(np.mean([bool(q["false_alarms"]) for q in r])),
            "ber_median": {k: float(np.median([q["ber"] for q in r if q["kind"] == k])) for k in TURNS}})
    wrong = [f"{q['kind']} at {q['snr']} dB read as {q['predicted']} ({q['confidence']:.2f})" for q in rows if q["predicted"] != q["kind"]]
    alarms = [f"{q['kind']} at {q['snr']} dB: {', '.join(q['false_alarms'])}" for q in rows if q["false_alarms"]]
    no_rate = [f"{q['kind']} at {q['snr']} dB" for q in rows if q.get("rate_ok") is False]
    result = {"samples_per_capture": n, "table": table, "misclassified": wrong, "false_alarms": alarms, "symbol_rate_missed": no_rate}
    if n == N:
        (MODEL_PATH.parent / "benchmark.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

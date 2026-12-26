"""Try the pipeline on over-the-air recordings published by others:  python -m tests.real_recordings [--held-out | --all | name ...]

Downloads about 60 MB from public GitHub repositories, pinned to a commit, into real_recordings/ (not in git).
Writes models/real_recordings.json. This is a report, not a test: nothing fails when an answer is wrong.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from backend.ml.inference import MODEL_PATH
from backend.pipeline import analyze

CACHE = Path(__file__).resolve().parents[1] / "real_recordings"
SATELLITES = "daniestevez/satellite-recordings/952ddfe53f62a150c53559249c83370630254cab/"
LTE = "JiaoXianjun/rtl-sdr-LTE/037a25f164f17b1a1d82e2eb02285550f50af9b9/scan-capture/"
TPMS = "merbanan/rtl_433_tests/b10ed32dc7453d1e5b433d57ddda144a541901d5/tests/"
GSM = "ptrkrysik/test_data/e2e5b44bc2906d5f01944355ce5c83b39eec6fee/"
FM = "777arc/498x/415ab39925c4741b00a32532267d4e0644258f78/"
MAX_BYTES = 8 << 20


@dataclass
class Recording:
    name: str
    path: str
    kind: str                      # nearest of the ten classes
    rate: float | None = None      # published symbol rate, Bd
    fs: float | None = None        # None: in the WAV header
    dtype: str | None = None


RECORDINGS = [
    Recording("FM broadcast station", FM + "fm_rds_250k_1Msamples.iq", "WBFM", fs=250e3, dtype="cf32"),
    Recording("GSM downlink", GSM + "sms_multirtl_downlink_tail.cfile", "GFSK", 1625e3 / 6, 1e6),
    Recording("GSM uplink", GSM + "sms_multirtl_uplink_tail.cfile", "GFSK", 1625e3 / 6, 1e6),
    Recording("LTE cell, 1860 MHz", LTE + "frequency-1850-1880MHz/f1860_s1.92_g0_1s_strong.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("LTE cell, 1890 MHz", LTE + "frequency-1880-1900MHz/f1890_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("LTE cell, 2565 MHz", LTE + "frequency-2555-2575MHz/f2565_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("LTE cell, 2585 MHz", LTE + "frequency-2575-2595MHz/f2585_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("FUNcube-1 satellite", SATELLITES + "ao73.wav", "BPSK", 1200),
    Recording("PicSat satellite", SATELLITES + "picsat.wav", "BPSK", 1200),
    Recording("PicSat satellite, 9k6", SATELLITES + "picsat_9k6.wav", "BPSK", 9600),
    Recording("BY70-1 satellite", SATELLITES + "by701.wav", "BPSK", 9600),
    Recording("BY02 satellite", SATELLITES + "by02.wav", "BPSK", 9600),
    Recording("LilacSat-1 satellite", SATELLITES + "lilacsat1.wav", "BPSK", 9600),
    # Manchester coding: 400 Bd of data sent as 800 half-symbols a second.
    Recording("QO-100 beacon", SATELLITES + "qo100.wav", "BPSK", 800),
    Recording("AO-40 satellite", SATELLITES + "ao40_uncoded.wav", "BPSK", 800),
    Recording("Ford tyre sensor", TPMS + "Ford_TPMS/gfile059.cu8", "GFSK", 1e6 / 52, 250e3),
    Recording("Citroen tyre sensor", TPMS + "Citroen_TPMS/gfile001.cu8", "GFSK", 1e6 / 52, 250e3),
    Recording("Hyundai tyre sensor", TPMS + "Elantra2012TPMS/g001_315M_250k.cu8", "GFSK", 1e6 / 49, 250e3),
]

# Chosen and set aside before the code was tuned on the list above. Only this list shows how it does on something new.
HELD_OUT = [
    Recording("KR01 satellite", SATELLITES + "kr01.wav", "BPSK"),  # published for both 1200 and 9600 Bd
    Recording("LilacSat-1 image", SATELLITES + "lilacsat1-image.wav", "BPSK", 9600),
    Recording("LTE cell, 1889.9 MHz", LTE + "frequency-1880-1900MHz/f1889.9_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("LTE cell, 2605 MHz", LTE + "frequency-2595-2615MHz/f2605_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("LTE cell, 2645 MHz", LTE + "frequency-2635-2655MHz/f2645_s1.92_g0_1s.bin", "OFDM", fs=1.92e6, dtype="cu8"),
    Recording("Renault tyre sensor", TPMS + "Renault_TPMS/gfile070.cu8", "GFSK", 1e6 / 52, 250e3),
    Recording("Toyota tyre sensor", TPMS + "Toyota_TPMS/gfile006.cu8", "GFSK", 1e6 / 52, 250e3),
    Recording("Jansite tyre sensor", TPMS + "Jansite_TPMS/01/FL-08-22_433.92M_250k.cu8", "GFSK", 1e6 / 52, 250e3),
    Recording("Bresser weather station", TPMS + "bresser_5in1/01/g001_868.3M_250k.cu8", "GFSK", 1e6 / 124, 250e3),
    Recording("Ecowitt thermometer", TPMS + "EcoWitt-WH40/WH31_433.92M_250k.cu8", "GFSK", 1e6 / 58, 250e3),
]


def fetch(path: str) -> bytes:
    local = CACHE / path.replace("/", "_")
    if not local.exists():
        request = urllib.request.Request("https://raw.githubusercontent.com/" + path, headers={"Range": f"bytes=0-{MAX_BYTES - 1}"})
        with urllib.request.urlopen(request, timeout=120) as r:
            data = r.read(MAX_BYTES)
        CACHE.mkdir(exist_ok=True)
        local.write_bytes(data)
    return local.read_bytes()


def run(r: Recording) -> dict:
    out = analyze(fetch(r.path), Path(r.path).name, r.fs, r.dtype)
    p, m = out["parameters"], out["modulation"]
    rate = p["symbol_rate_baud"]
    return {"name": r.name, "source": "https://raw.githubusercontent.com/" + r.path, "expected": r.kind, "read_as": m["label"],
            "confidence": round(m["confidence"], 3), "expected_baud": r.rate and round(r.rate, 1), "measured_baud": rate and round(rate, 1),
            "rate_ok": None if r.rate is None else bool(rate and abs(rate / r.rate - 1) < 0.005),
            "carrier_hz": round(p["carrier_hz"], 1), "obw_hz": round(p["obw_hz"]), "snr_db": round(p["snr_db"], 1),
            "subcarrier_spacing_hz": p["ofdm_subcarrier_spacing_hz"], "bursts": len(out["metadata"]["bursts_s"]),
            "anomalies": [a["type"] for a in out["anomalies"]], "top3": m["top3"], "evm_percent": out["demodulation"]["evm_percent"]}


def report(title: str, recordings: list[Recording]) -> list[dict]:
    rows = []
    for r in recordings:
        rows.append(q := run(r))
        print(f"{q['name']:24} {q['expected']:5} read as {q['read_as']:6} {q['confidence']:.2f}  Bd {q['expected_baud']} -> {q['measured_baud']}"
              f"  obw {q['obw_hz']}  snr {q['snr_db']}  sc {q['subcarrier_spacing_hz']}  bursts {q['bursts']}  {q['anomalies']}"
              f"  {[(t['label'], round(t['confidence'], 2)) for t in q['top3']]}", flush=True)
    rates = [q["rate_ok"] for q in rows if q["rate_ok"] is not None]
    print(f"{title}: modulation {sum(q['read_as'] == q['expected'] for q in rows)} of {len(rows)}, symbol rate {sum(rates)} of {len(rates)}")
    return rows


def main() -> None:
    wanted = sys.argv[1:]
    if wanted == ["--all"]:
        result = {"tuned_on": report("tuned on", RECORDINGS), "held_out": report("held out", HELD_OUT)}
        (MODEL_PATH.parent / "real_recordings.json").write_text(json.dumps(result, indent=1))
    elif wanted == ["--held-out"]:
        report("held out", HELD_OUT)
    else:
        report("tuned on", [r for r in RECORDINGS if not wanted or any(w.lower() in r.name.lower() for w in wanted)])


if __name__ == "__main__":
    main()

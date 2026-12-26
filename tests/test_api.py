"""End-to-end: all six demo captures through the HTTP API, checked against their ground truth."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import DEMOS, app
from backend.ml.inference import MODEL_PATH

INDEX = json.loads((DEMOS / "index.json").read_text())
client = TestClient(app)


@pytest.fixture(scope="module")
def results():
    out = {}
    for d in INDEX:
        r = client.post(f"/api/samples/{d['filename']}/analyze")
        assert r.status_code == 200, r.text
        out[d["filename"]] = r.json()
    return out


def test_sample_list_hides_the_answers():
    listed = client.get("/api/samples").json()
    assert len(listed) == 6 and all("truth" not in d for d in listed)


@pytest.mark.parametrize("demo", INDEX, ids=lambda d: d["filename"])
def test_demo_matches_ground_truth(results, demo):
    r, truth = results[demo["filename"]], demo["truth"]
    p = r["parameters"]
    assert r["modulation"]["label"] == truth["modulation"]
    assert len(r["modulation"]["top3"]) == 3
    if truth["symbol_rate_baud"]:
        assert p["symbol_rate_baud"] == pytest.approx(truth["symbol_rate_baud"], rel=2e-3)
    else:
        assert p["symbol_rate_baud"] is None
    width = p["obw_hz"]
    assert p["carrier_hz"] == pytest.approx(truth["cfo_hz"], abs=50 if p["carrier_method"] != "spectral centroid" else 0.02 * width)
    # Unfiltered OFDM has spectral skirts about 23 dB down, which a blind estimate cannot tell from noise.
    assert p["snr_db"] == pytest.approx(truth["snr_db"], abs=2.5 if truth["modulation"] == "OFDM" else 1.5)
    assert sorted({a["type"] for a in r["anomalies"]}) == truth["anomalies"]
    if "spur_hz" in truth:
        assert any(a["type"] == "spur" and abs(a["freq_hz"] - truth["spur_hz"]) < 500 for a in r["anomalies"])
    if "drift_hz_per_s" in truth:
        assert p["drift_hz_per_s"] == pytest.approx(truth["drift_hz_per_s"], rel=0.1)
    if "subcarrier_spacing_hz" in truth:
        assert p["ofdm_subcarrier_spacing_hz"] == pytest.approx(truth["subcarrier_spacing_hz"])
    assert len(r["psd"]["freq_hz"]) == len(r["psd"]["power_dbfs"])
    assert np.isfinite(np.array(r["spectrogram"]["db"])).all()
    assert r["constellation"]["points"]


@pytest.mark.parametrize("name", ["clean_qpsk_100ksps.iq", "drifting_bpsk_spur.iq", "stereo_gfsk_iq.wav"])
def test_demo_bits(results, name):
    r = results[name]
    truth = next(d["truth"] for d in INDEX if d["filename"] == name)
    got = np.array(list(r["demodulation"]["bits"]["binary"]), int)[40:440]
    sent = np.array(list(truth["bits"]), int)
    i, q = got[0::2], got[1::2]
    turns = {"QPSK": [np.stack(t, 1).ravel() for t in ((i, q), (1 - q, i), (1 - i, 1 - q), (q, 1 - i))],
             "BPSK": [got, 1 - got], "GFSK": [got]}[truth["modulation"]]
    assert min(np.sum(g != sent[k:k + 400]) for g in turns for k in range(200)) == 0


@pytest.mark.parametrize("fmt,start", [("html", "<!doctype html>"), ("md", "# Signal analysis")])
def test_reports(results, fmt, start):
    for name, r in results.items():
        assert r["reports"][fmt].startswith(start) and name in r["reports"][fmt]
        assert len(json.dumps(r)) < 4_000_000  # Vercel refuses responses over 4.5 MB


def test_upload_and_hostile_filename():
    data = (DEMOS / "clean_qpsk_100ksps.iq").read_bytes()
    r = client.post("/api/analyze", files={"file": ("<img src=x onerror=1>.iq", data)}, data={"sample_rate": "1e6", "dtype": "cf32"})
    assert r.status_code == 200 and r.json()["modulation"]["label"] == "QPSK"
    assert "<img" not in r.json()["reports"]["html"]


def test_result_says_when_only_the_beginning_was_sent():
    data = (DEMOS / "clean_qpsk_100ksps.iq").read_bytes()
    for size, said in ((len(data), False), (9_000_000, True)):
        r = client.post("/api/analyze", files={"file": ("a.iq", data)}, data={"dtype": "cf32", "file_bytes": size}).json()
        assert any("of this 9.0 MB recording" in w for w in r["metadata"]["warnings"]) == said
        assert ("of this 9.0 MB recording" in r["reports"]["html"]) == said


@pytest.mark.parametrize("name,data,form", [
    ("a.iq", b"", {}), ("a.wav", b"not a wav", {}), ("a.txt", b"0" * 99999, {}), ("a.iq", b"0" * 99999, {"dtype": "nope"})])
def test_bad_uploads_are_422(name, data, form):
    r = client.post("/api/analyze", files={"file": (name, data)}, data=form)
    assert r.status_code == 422


def test_unknown_ids_and_paths_outside_the_demo_folder():
    assert client.post("/api/samples/nope.iq/analyze").status_code == 404
    assert client.post("/api/samples/index.json/analyze").status_code == 404
    assert client.post("/api/samples/..%2Fmain.py/analyze").status_code in (404, 405)  # never reaches the handler


def test_model_passes_the_quality_gate():
    m = json.loads((MODEL_PATH.parent / "metrics.json").read_text())
    assert m["gate"]["passed"] and m["gate"]["accuracy"] >= 0.85
    assert np.array(m["confusion_matrix"]).shape == (10, 10)

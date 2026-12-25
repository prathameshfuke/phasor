"""Render the film:  python film/render.py [--stills | --graphics]     needs ffmpeg and Chrome, for example:

    uv run --with playwright --with pillow --with numpy film/render.py

Reads the analyses and screenshot written by tests/browser_check.py (screens/), writes film/sideband.mp4 and docs/*.webp.
"""
import functools
import http.server
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FPS, WORKERS = 60, 3  # every frame depends only on its time, so browsers can share the work
STILLS = (0.6, 1.6, 3, 4.8, 6.8, 8.7, 9.4, 11, 12.7, 13.4, 14.5, 17, 18.1, 19.1, 20.1, 21, 22.4, 23.6, 24.6, 25.8, 26.9, 28.6, 30, 32, 33.4, 34.2, 35.5)
WING = "M7.5 0V-34C9 -15 15.5 -3 29.5 0Z"


def data() -> None:
    """Everything on screen comes from real analyses of the demo captures."""
    load = lambda name: json.loads((ROOT / "screens" / f"{name}.json").read_text())  # noqa: E731
    qpsk, bpsk, ofdm = load("clean_qpsk_100ksps"), load("drifting_bpsk_spur"), load("ofdm_jammed_burst")
    psd = lambda r: {"f": r["psd"]["freq_hz"], "v": r["psd"]["power_dbfs"], "carrier": r["parameters"]["carrier_hz"],  # noqa: E731
                     "band": r["parameters"]["band_hz"], "floor": r["parameters"]["noise_floor_dbfs"]}
    found = {a["type"]: a for a in bpsk["anomalies"]}
    freqs = bpsk["psd"]["freq_hz"]
    nearest = lambda v: min(range(len(freqs)), key=lambda i: abs(freqs[i] - v))  # noqa: E731
    drift, leak, spur = found["carrier_drift"], found["lo_leakage"], found["spur"]
    faults = [
        {"name": "Carrier drift", "value": f"{drift['metric_value'] / 1e3:+.1f} kHz/s", "freq": None},
        {"name": "LO leakage", "value": f"{leak['metric_value']:.0f} dB", "freq": leak["freq_hz"], "bin": nearest(leak["freq_hz"])},
        {"name": "Spur", "value": f"{spur['freq_hz'] / 1e3:+.0f} kHz", "freq": spur["freq_hz"], "bin": nearest(spur["freq_hz"])}]
    p, metrics = qpsk["parameters"], ROOT / "models" / "metrics.json"
    raw = np.fromfile(ROOT / "demo_captures" / "clean_qpsk_100ksps.iq", "<f4", 2 * 220).reshape(-1, 2)
    wave = {k: (raw[:, i] / np.abs(raw).max()).round(3).tolist() for i, k in enumerate("iq")}
    (HERE / "data.json").write_text(json.dumps({
        "wing": WING, "metrics": json.loads(metrics.read_text()), "benchmark": json.loads((metrics.parent / "benchmark.json").read_text()), "wave": wave, "ofdm": psd(ofdm), "waterfalls": [ofdm["spectrogram"]["db"], bpsk["spectrogram"]["db"]],
        "qpsk": {"psd": psd(qpsk), "rate": p["symbol_rate_baud"], "carrier": p["carrier_hz"], "obw": p["obw_hz"], "snr": p["snr_db"],
                 "confidence": qpsk["modulation"]["confidence"], "top3": qpsk["modulation"]["top3"], "points": qpsk["constellation"]["points"],
                 "bits": qpsk["demodulation"]["bits"]["binary"]},
        "bpsk": {"psd": psd(bpsk), "faults": faults}}))
    Image.open(ROOT / "screens" / "clean_qpsk_100ksps.png").convert("RGB").crop((0, 0, 2880, 1800)).save(HERE / "ui.png")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_: object) -> None: ...


@contextmanager
def film(page_name: str = "film.html"):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=HERE))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{server.server_port}/{page_name}")
        page.evaluate("window.ready")
        yield page
        browser.close()
    server.shutdown()
    if errors:
        raise RuntimeError(f"{page_name}: {errors[0]}")


def draw(folder: str, frames: list[tuple[str, float]]) -> int:
    with film() as page:
        for name, t in frames:
            page.evaluate("t => window.render(t)", t)
            page.screenshot(path=f"{folder}/{name}.jpg", type="jpeg", quality=95)
    return len(frames)


def main() -> None:
    run = lambda *a: subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", *map(str, a)], check=True)  # noqa: E731
    data()
    if "--graphics" in sys.argv:
        (ROOT / "docs").mkdir(exist_ok=True)
        with film("graphics.html") as page, tempfile.TemporaryDirectory() as folder:
            for name in ("cover", "how", "results"):
                page.locator(f"#{name}").screenshot(path=f"{folder}/{name}.png")
                Image.open(f"{folder}/{name}.png").save(ROOT / "docs" / f"{name}.webp", quality=90, method=6)
        return
    with tempfile.TemporaryDirectory() as folder:
        if "--stills" in sys.argv:
            draw(folder, [(f"{i:04d}", t) for i, t in enumerate(STILLS)])
            run("-i", f"{folder}/%04d.jpg", "-vf", "scale=640:-1,tile=4x7:padding=6", "-frames:v", 1, "-update", 1, HERE / "contact.jpg")
            return
        with film() as page:
            seconds = page.evaluate("window.DURATION")
        frames = [(f"{i:04d}", i / FPS) for i in range(round(seconds * FPS))]
        subprocess.run([sys.executable, HERE / "music.py", HERE / "music.wav"], check=True)
        with ProcessPoolExecutor(WORKERS) as pool:
            assert sum(pool.map(draw, [folder] * WORKERS, [frames[k::WORKERS] for k in range(WORKERS)])) == len(frames)
        out = HERE / "sideband.mp4"
        run("-framerate", FPS, "-i", f"{folder}/%04d.jpg", "-i", HERE / "music.wav", "-c:v", "libx264", "-preset", "medium", "-crf", 18,
            "-pix_fmt", "yuv420p", "-af", "loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000", "-c:a", "aac", "-b:a", "256k", "-t", seconds, "-movflags", "+faststart", out)
        # GitHub does not play repository videos inside a README, so a silent moving preview links to the film.
        first, *rest = [Image.open(f"{folder}/{n}.jpg").resize((960, 540), Image.LANCZOS) for n, _ in frames[:: FPS // 10]]
        (ROOT / "docs").mkdir(exist_ok=True)
        first.save(ROOT / "docs" / "film.webp", save_all=True, append_images=rest, duration=100, loop=0, quality=70, method=4)
        print(out.stat().st_size, (ROOT / "docs" / "film.webp").stat().st_size)


if __name__ == "__main__":
    main()

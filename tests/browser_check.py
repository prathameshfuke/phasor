"""Drive the running app in Chromium and save screenshots:  python tests/browser_check.py [out_dir]"""
import json
import os
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = os.getenv("PHASOR_URL", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "screens")
OUT.mkdir(exist_ok=True)
demos = json.loads((ROOT / "demo_captures" / "index.json").read_text())
problems: list[str] = []


def watch(page):
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    page.on("console", lambda m: problems.append(f"console: {m.text}") if m.type == "error" else None)
    page.on("request", lambda r: None if r.url.startswith((URL, "blob:", "data:")) else problems.append(f"outside request: {r.url}"))
    return page


def settled(page, name):
    expect(page.get_by_role("status")).to_have_text(f"{name} analysed", timeout=60_000)
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(300)
    wide, view = page.evaluate("[document.documentElement.scrollWidth, innerWidth]")
    if wide > view:
        problems.append(f"{name}: page is {wide} px wide in a {view} px window")


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = watch(browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2))
    page.goto(URL)
    page.get_by_text("No capture loaded").wait_for()
    page.screenshot(path=OUT / "empty.png")
    for d in demos:
        page.get_by_role("button", name=d["title"]).click()
        settled(page, d["filename"])
        named = page.locator("dl dd").first.inner_text()
        if named != d["truth"]["modulation"]:
            problems.append(f"{d['filename']}: named {named}, truth {d['truth']['modulation']}")
        page.screenshot(path=OUT / f"{Path(d['filename']).stem}.png", full_page=True)
        with page.expect_download() as got:
            page.get_by_role("link", name="JSON").click()
        got.value.save_as(OUT / f"{Path(d['filename']).stem}.json")

    with page.expect_download() as got:
        page.get_by_role("link", name="Export report").click()
    got.value.save_as(OUT / "report.html")

    page.get_by_label("Sample rate, Hz").fill("1000000")
    page.get_by_label("Recording").set_input_files(ROOT / "demo_captures" / "clean_qpsk_100ksps.iq")
    settled(page, "clean_qpsk_100ksps.iq")
    page.get_by_role("button", name="Binary").click()
    box = page.get_by_role("region", name="Spectrum").locator("canvas").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + 80)
    page.screenshot(path=OUT / "upload_hover.png")

    # An unusable file must produce a message, not a blank page. The 422 itself is expected in the console.
    before = len(problems)
    page.get_by_label("Recording").set_input_files({"name": "broken.wav", "mimeType": "audio/wav", "buffer": b"not a wav"})
    expect(page.get_by_role("alert")).to_contain_text("Not a readable WAV file")
    problems[before:] = [q for q in problems[before:] if "422" not in q]

    for name, w, h in (("phone", 390, 844), ("tablet", 820, 1180), ("wide", 1920, 1080)):
        page = watch(browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2))
        page.goto(f"{URL}/?demo=drifting_bpsk_spur.iq")
        settled(page, "drifting_bpsk_spur.iq")
        page.screenshot(path=OUT / f"{name}.png", full_page=True)
    browser.close()

print("\n".join(problems) or "browser check passed")
sys.exit(bool(problems))

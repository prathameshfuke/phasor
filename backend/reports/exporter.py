"""Standalone HTML, Markdown and JSON reports."""
from __future__ import annotations

import json
from html import escape


def _hz(v: float | None, unit: str = "Hz") -> str:
    if v is None:
        return "not detected"
    for scale, prefix in ((1e6, "M"), (1e3, "k")):
        if abs(v) >= scale:
            return f"{v / scale:,.3f} {prefix}{unit}"
    return f"{v:,.1f} {unit}"


def _db(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f} dB"


def _rows(r: dict) -> list[tuple[str, str]]:
    p, m, d, meta = r["parameters"], r["modulation"], r["demodulation"], r["metadata"]
    rows = [
        ("Modulation", f"{m['label']} ({100 * m['confidence']:.1f}% confidence, {100 * m['stability']:.0f}% of {m['windows']} windows agree)"),
        ("Runners-up", ", ".join(f"{t['label']} {100 * t['confidence']:.1f}%" for t in m["top3"][1:])),
        ("Symbol rate", _hz(p["symbol_rate_baud"], "Bd") if p["symbol_rate_baud"] else p["symbol_rate_method"]),
        ("Carrier frequency" if p["carrier_is_absolute"] else "Carrier offset", f"{_hz(p['carrier_hz'])} ({p['carrier_method']})"),
        ("Carrier drift", f"{p['drift_hz_per_s']:+,.0f} Hz/s" if p["drift_hz_per_s"] else "none detected"),
        ("Occupied bandwidth (99%)", _hz(p["obw_hz"])),
        ("Bandwidth (-3 dB)", _hz(p["bw_3db_hz"])),
        ("SNR, full sampled bandwidth", _db(p["snr_db"])),
        ("SNR, inside occupied bandwidth", _db(p["snr_inband_db"])),
    ]
    if p["snr_m2m4_db"] is not None:
        rows.append(("SNR per symbol (M2M4 cross-check)", _db(p["snr_m2m4_db"])))
    if p["ofdm_subcarrier_spacing_hz"]:
        rows.append(("OFDM subcarrier spacing", _hz(p["ofdm_subcarrier_spacing_hz"])))
    if d["evm_percent"] is not None:
        rows.append((d["evm_kind"].capitalize(), f"{d['evm_percent']:.1f}%"))
    return rows + [
        ("Format", meta["format"]), ("Sample rate", _hz(meta["sample_rate_hz"], "S/s")),
        ("Duration", f"{1e3 * meta['duration_s']:,.2f} ms ({meta['samples']:,} complex samples)"),
        ("Level", f"{meta['level_dbfs']:.1f} dBFS")]


def to_json(r: dict) -> str:
    return json.dumps(r, indent=1)


def to_markdown(r: dict) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("\n", " ")

    out = [f"# Signal analysis: {cell(r['filename'])}", "", f"{r['created']} · analysis `{r['analysis_id']}`", "",
           "| Parameter | Value |", "|---|---|", *(f"| {k} | {cell(v)} |" for k, v in _rows(r)), "", "## Anomalies", ""]
    if r["anomalies"]:
        out += ["| Severity | Type | Finding |", "|---|---|---|",
                *(f"| {a['severity']} | {a['type'].replace('_', ' ')} | {cell(a['description'])} |" for a in r["anomalies"])]
    else:
        out.append("None of the detectors crossed its threshold.")
    d = r["demodulation"]
    out += ["", "## Demodulation", "", d["note"]]
    if d["bits"]:
        out += ["", f"{d['bits']['count']:,} bits recovered. First bytes:", "", "```", d["bits"]["hex"], "```"]
    out += ["", "Blind FEC and interleaver analysis was not performed.", ""]
    if r["metadata"]["warnings"]:
        out += ["## Notes", "", *(f"- {w}" for w in r["metadata"]["warnings"]), ""]
    return "\n".join(out)


def _psd_svg(r: dict, w: int = 900, h: int = 260) -> str:
    f, p, (lo, hi) = r["psd"]["freq_hz"], r["psd"]["power_dbfs"], r["parameters"]["band_hz"]
    left, bottom = 52, 30
    top_db, low_db = max(p) + 4, max(min(p) - 2, max(p) - 110)

    def x(v: float) -> float:
        return left + (v - f[0]) / (f[-1] - f[0]) * (w - left - 8)

    def y(v: float) -> float:
        return 8 + (top_db - max(v, low_db)) / (top_db - low_db) * (h - bottom - 8)

    line = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(f, p))
    step = next(s for s in (5, 10, 20, 50) if (top_db - low_db) / s <= 6)
    grid = "".join(f'<line x1="{left}" x2="{w - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e3e6ea"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>'
                   for v in range(int(low_db // step + 1) * step, int(top_db) + 1, step))
    ticks = "".join(f'<text x="{x(v):.1f}" y="{h - 8}" text-anchor="{a}">{_hz(v)}</text>'
                    for v, a in ((f[0], "start"), ((f[0] + f[-1]) / 2, "middle"), (f[-1], "end")))
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Power spectral density in dBFS per bin">'
            f'<rect x="{x(lo):.1f}" y="8" width="{max(x(hi) - x(lo), 1):.1f}" height="{h - bottom - 8}" fill="#257de0" opacity=".12"/>'
            f'{grid}<polyline points="{line}" fill="none" stroke="#257de0" stroke-width="1.5"/>{ticks}</svg>')


def to_html(r: dict) -> str:
    e = escape
    rows = "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in _rows(r))
    if r["anomalies"]:
        found = "<table><tr><th>Severity</th><th>Type</th><th>Finding</th></tr>" + "".join(
            f"<tr><td class='{e(a['severity'])}'>{e(a['severity'])}</td><td>{e(a['type'].replace('_', ' '))}</td>"
            f"<td>{e(a['description'])}</td></tr>" for a in r["anomalies"]) + "</table>"
    else:
        found = "<p>None of the detectors crossed its threshold.</p>"
    d = r["demodulation"]
    bits = f"<p>{d['bits']['count']:,} bits recovered. First bytes:</p><pre>{e(d['bits']['hex'])}</pre>" if d["bits"] else ""
    notes = "".join(f"<li>{e(w)}</li>" for w in r["metadata"]["warnings"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Signal analysis: {e(r['filename'])}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;color:#1b2430;max-width:940px;margin:40px auto;padding:0 20px}}
h1{{font-size:26px;margin:0}}h2{{font-size:18px;margin:32px 0 8px}}small{{color:#5b6672}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:7px 12px 7px 0;border-bottom:1px solid #e3e6ea;vertical-align:top}}th{{font-weight:600}}
td{{font-variant-numeric:tabular-nums}}pre{{white-space:pre-wrap;word-break:break-all;background:#f3f5f7;padding:12px}}
svg{{width:100%;height:auto;margin-top:20px}}svg text{{font:11px system-ui;fill:#5b6672}}.high{{color:#b3261e;font-weight:700}}
.medium{{color:#8a5300;font-weight:700}}@media print{{body{{margin:0}}}}</style>
<h1>{e(r['filename'])}</h1><small>{e(r['created'])} · analysis {e(r['analysis_id'])}</small>
{_psd_svg(r)}<small>Power spectral density, dBFS per bin. Shaded: 99% occupied bandwidth.</small>
<h2>Parameters</h2><table>{rows}</table><h2>Anomalies</h2>{found}
<h2>Demodulation</h2><p>{e(d['note'])}</p>{bits}<p>Blind FEC and interleaver analysis was not performed.</p>
{f'<h2>Notes</h2><ul>{notes}</ul>' if notes else ''}</html>"""

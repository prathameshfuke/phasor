import { StrictMode, useEffect, useRef, useState, type DragEvent, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { analyzeFile, analyzeSample, listSamples, reportFile, si, type Analysis, type Sample, type Severity } from "./api";
import { Constellation, Spectrum } from "./charts";
import "./index.css";

const SEVERITY: Record<Severity, { mark: string; color: string }> = {
  high: { mark: "▲", color: "text-bad" }, medium: { mark: "◆", color: "text-person" }, low: { mark: "■", color: "text-soft" },
};

function App() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [result, setResult] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listSamples().then(setSamples, (e: Error) => setError(e.message));
    const demo = new URLSearchParams(location.search).get("demo");
    if (demo) runDemo(demo);
  }, []);

  async function run(name: string, job: () => Promise<Analysis>) {
    if (busy) return;
    setBusy(name); setError(null);
    try { setResult(await job()); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(null); }
  }

  const runDemo = (name: string) => {
    history.replaceState(null, "", `?demo=${encodeURIComponent(name)}`);
    run(name, () => analyzeSample(name));
  };
  const runFile = (f: File, rate: string, dtype: string) => {
    history.replaceState(null, "", location.pathname);
    run(f.name, () => analyzeFile(f, rate, dtype));
  };

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[272px_minmax(0,1fr)]">
      <aside className="border-line bg-panel p-4 max-lg:border-b lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto lg:border-r">
        <h1 className="flex items-center gap-2.5 text-lg font-medium"><Mark /> Phasor</h1>
        <p className="mt-1 text-dim">RF signal workbench</p>
        <Uploader busy={!!busy} onFile={runFile} />
        <h2 className="mt-7 mb-2 font-medium">Demo captures</h2>
        <ul className="-mx-2 grid gap-0.5 max-lg:grid-flow-col max-lg:auto-cols-[13rem] max-lg:overflow-x-auto max-lg:pb-2">
          {samples.map((s) => {
            const on = (busy ?? result?.filename) === s.filename;
            return (
              <li key={s.filename}>
                <button type="button" disabled={!!busy} aria-current={on} title={s.filename}
                  onClick={() => runDemo(s.filename)}
                  className={`h-full w-full cursor-pointer rounded-md px-2 py-2 text-left hover:bg-line ${on ? "bg-person-soft" : ""}`}>
                  <span className="block font-medium">{s.title}</span>
                  <span className="block text-[13px] text-dim">{s.note}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </aside>

      <main className="min-w-0" aria-busy={!!busy}>
        <div className="h-0.5 overflow-hidden">{busy && <div className="busy-bar h-full w-1/3 bg-trace" />}</div>
        <p className="sr-only" role="status">{busy ? `Analysing ${busy}` : result ? `${result.filename} analysed` : ""}</p>
        {error && <p role="alert" className="border-b border-line bg-[var(--color-bad-soft)] px-4 py-3"><b className="text-bad">Analysis failed.</b> {error}</p>}
        {result ? <div className={busy ? "opacity-50" : ""}><Results a={result} /></div> : busy ? <Skeleton name={busy} /> : (
          <div className="grid min-h-[60vh] place-items-center p-8 text-center">
            <div className="max-w-sm">
              <p className="text-xl font-medium">No capture loaded</p>
              <p className="mt-2 text-dim">Choose a demo capture, or drop an .iq or .wav recording into the box.</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

const Skeleton = ({ name }: { name: string }) => (
  <div>
    <div className="border-b border-line px-4 py-3"><p className="font-medium">{name}</p><p className="text-[13px] text-dim">Measuring, classifying and demodulating</p></div>
    <div className="grid grid-cols-2 gap-px border-b border-line bg-line sm:grid-cols-3 xl:grid-cols-6" aria-hidden="true">
      {["Modulation", "Symbol rate", "Carrier offset", "99% bandwidth", "SNR", "Anomalies"].map((k) => (
        <div key={k} className="bg-panel px-4 py-3"><p className="text-[13px] text-dim">{k}</p><div className="my-2 h-5 w-24 rounded-sm bg-line" /><div className="h-3 w-32 rounded-sm bg-line" /></div>
      ))}
    </div>
    <div className="m-4 h-[30rem] rounded-md bg-panel" aria-hidden="true" />
  </div>
);

const Mark = () => (
  <svg viewBox="0 0 64 64" className="size-8" aria-hidden="true">
    <rect x="29.5" y="6" width="5" height="52" rx="2.5" fill="var(--color-accent)" />
    <path fill="var(--color-cool)" d="M39 56V24c1.5 17 8 29 22 32ZM25 56V24C23.5 41 16 53 3 56Z" />
  </svg>
);

function Uploader({ busy, onFile }: { busy: boolean; onFile: (f: File, rate: string, dtype: string) => void }) {
  const [over, setOver] = useState(false);
  const [rate, setRate] = useState("");
  const [dtype, setDtype] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const take = (f?: File) => { if (f && !busy) onFile(f, rate, dtype); };
  const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); };
  const field = "num mt-1 w-full h-9 rounded-md border border-edge bg-deep px-2 text-sm text-ink";
  return (
    <div className="mt-5">
      <button type="button" disabled={busy} onClick={() => input.current?.click()} onDrop={drop}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        className={`h-full w-full cursor-pointer rounded-md border border-dashed px-3 py-6 ${over ? "border-person bg-person-soft" : "border-edge bg-deep hover:border-dim"}`}>
        <span className="block font-medium whitespace-nowrap">Drop a recording here</span>
        <span className="block text-[13px] whitespace-nowrap text-dim">or click to choose .iq or .wav</span>
      </button>
      <input ref={input} type="file" className="hidden" aria-label="Recording" accept=".iq,.bin,.cf32,.cfile,.fc32,.cs16,.sc16,.cu8,.wav"
        onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }} />
      <div className="mt-3 grid grid-cols-2 gap-2 text-[13px] text-dim">
        <label>Sample rate, Hz
          <input className={field} name="sample_rate" type="number" min="1" step="any" inputMode="decimal" placeholder="auto" value={rate} onChange={(e) => setRate(e.target.value)} />
        </label>
        <label>Sample format
          <select className={field} name="dtype" value={dtype} onChange={(e) => setDtype(e.target.value)}>
            <option value="">auto</option><option value="cf32">cf32</option><option value="cs16">cs16</option><option value="cu8">cu8</option>
          </select>
        </label>
      </div>
    </div>
  );
}

function Results({ a }: { a: Analysis }) {
  const p = a.parameters, m = a.modulation, worst = a.anomalies[0]?.severity;
  const [files, setFiles] = useState<Record<"html" | "md" | "json", { href: string; download: string }>>();
  useEffect(() => {
    const made = { html: reportFile(a, "html"), md: reportFile(a, "md"), json: reportFile(a, "json") };
    setFiles(made);
    return () => Object.values(made).forEach((f) => URL.revokeObjectURL(f.href));
  }, [a]);
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-line px-4 py-3">
        <div className="min-w-0">
          <h2 className="truncate font-medium">{a.filename}</h2>
          <p className="text-[13px] text-dim">{a.metadata.format}, {si(a.metadata.sample_rate_hz, "S/s")}, {(a.metadata.duration_s * 1e3).toFixed(1)} ms</p>
        </div>
        <div className="flex items-center gap-1">
          <a {...files?.html} className="inline-flex h-9 items-center rounded-md bg-person px-3.5 font-medium text-person-ink no-underline hover:bg-person/85">Export report</a>
          <a {...files?.md} className="inline-flex h-9 items-center rounded-md px-2.5 text-soft underline decoration-edge hover:text-person">Markdown</a>
          <a {...files?.json} className="inline-flex h-9 items-center rounded-md px-2.5 text-soft underline decoration-edge hover:text-person">JSON</a>
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-px border-b border-line bg-line sm:grid-cols-3 xl:grid-cols-6">
        <Stat k="Modulation" v={m.label} sub={`${(100 * m.confidence).toFixed(1)}% confidence`} />
        <Stat k="Symbol rate" v={p.symbol_rate_baud ? si(p.symbol_rate_baud, "Bd") : "None"}
          sub={p.symbol_rate_baud ? p.symbol_rate_method : p.ofdm_subcarrier_spacing_hz ? `${si(p.ofdm_subcarrier_spacing_hz, "Hz")} subcarriers` : p.symbol_rate_method} />
        <Stat k={p.carrier_is_absolute ? "Carrier frequency" : "Carrier offset"} v={si(p.carrier_hz, "Hz")}
          sub={p.drift_hz_per_s ? `drifting ${si(p.drift_hz_per_s, "Hz/s")}` : p.carrier_method.replace("^2", "²").replace("^4", "⁴")} />
        <Stat k="99% bandwidth" v={si(p.obw_hz, "Hz")} sub={`${si(p.bw_3db_hz, "Hz")} at -3 dB`} />
        <Stat k="SNR" v={`${p.snr_db.toFixed(1)} dB`} sub={`${p.snr_inband_db.toFixed(1)} dB in band`} />
        <Stat k="Anomalies" sub={worst ? `worst is ${worst}` : "all detectors quiet"}
          v={<span className={worst ? SEVERITY[worst].color : "text-good"}>{worst ? SEVERITY[worst].mark : "✓"} {a.anomalies.length}</span>} />
      </dl>

      <div className="grid border-b border-line xl:grid-cols-[minmax(0,1fr)_336px] xl:divide-x xl:divide-line max-xl:divide-y max-xl:divide-line">
        <Spectrum a={a} />
        <div className="grid content-start divide-y divide-line md:max-xl:grid-cols-2 md:max-xl:divide-x md:max-xl:divide-y-0">
          <Constellation a={a} />
          <section className="px-4 pt-3 pb-4" aria-label="Classifier output">
            <h2 className="font-medium">Classifier</h2>
            <ul className="mt-2 grid gap-2.5">
              {m.top3.map((t) => (
                <li key={t.label}>
                  <div className="flex justify-between"><span>{t.label}</span><span className="num">{(100 * t.confidence).toFixed(1)}%</span></div>
                  <div className="mt-1 h-1.5 rounded-sm bg-line"><div className="h-full rounded-sm bg-trace" style={{ width: `${100 * t.confidence}%` }} /></div>
                </li>
              ))}
            </ul>
            <p className="mt-3 text-[13px] text-dim">{Math.round(100 * m.stability)}% of {m.windows} windows agree</p>
          </section>
        </div>
      </div>

      <div className="grid xl:grid-cols-2 xl:divide-x xl:divide-line max-xl:divide-y max-xl:divide-line">
        <section className="min-w-0 p-4" aria-label="Anomalies">
          <h2 className="font-medium">Anomaly findings</h2>
          {a.anomalies.length ? (
            <table className="mt-2 w-full text-left">
              <thead className="text-[13px] text-dim"><tr><th className="py-1.5 pr-4 font-normal">Severity</th><th className="py-1.5 pr-4 font-normal">Finding</th><th className="py-1.5 text-right font-normal">Metric</th></tr></thead>
              <tbody>
                {a.anomalies.map((x, i) => (
                  <tr key={i} className="border-t border-line align-top">
                    <td className={`py-2.5 pr-4 font-medium whitespace-nowrap ${SEVERITY[x.severity].color}`}>{SEVERITY[x.severity].mark} {x.severity}</td>
                    <td className="py-2.5 pr-4"><b className="font-medium first-letter:uppercase inline-block">{x.type.replace("lo_", "LO ").replace("iq_", "I/Q ").replaceAll("_", " ")}</b><p className="text-dim">{x.description}</p></td>
                    <td className="num py-2.5 text-right whitespace-nowrap">{x.metric_value.toFixed(Math.abs(x.metric_value) >= 100 ? 0 : 1)} {x.unit}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p className="mt-2 text-dim">None of the detectors crossed its threshold.</p>}
          {a.metadata.warnings.length > 0 && <ul className="mt-4 list-disc pl-4 text-[13px] text-dim">{a.metadata.warnings.map((w) => <li key={w}>{w}</li>)}</ul>}
        </section>
        <Bits a={a} />
      </div>
    </>
  );
}

const Stat = ({ k, v, sub }: { k: string; v: ReactNode; sub: string }) => (
  <div className="min-w-0 bg-panel px-4 py-3">
    <dt className="text-[13px] text-dim">{k}</dt>
    <dd className="num mt-0.5 truncate text-xl font-normal">{v}</dd>
    <dd className="truncate text-[13px] text-dim" title={sub}>{sub}</dd>
  </div>
);

function Bits({ a }: { a: Analysis }) {
  const { bits, note, bitstream_analyzers } = a.demodulation;
  const [hex, setHex] = useState(true);
  const rows = bits ? (hex ? bits.hex.match(/.{1,32}/g) ?? [] : bits.binary.match(/.{1,64}/g) ?? []) : [];
  return (
    <section className="min-w-0 p-4" aria-label="Demodulated bitstream">
      <header className="flex items-center justify-between gap-4">
        <h2 className="font-medium">Demodulated bits{bits && <span className="num ml-2 font-normal text-dim">{bits.count.toLocaleString("en")}</span>}</h2>
        {bits && (
          <div role="group" aria-label="Number format" className="flex rounded-md border border-line p-0.5 text-[13px]">
            {([["Hex", true], ["Binary", false]] as const).map(([name, v]) => (
              <button key={name} type="button" aria-pressed={hex === v} onClick={() => setHex(v)}
                className={`cursor-pointer rounded px-2.5 py-0.5 ${hex === v ? "bg-line" : "text-dim hover:text-ink"}`}>{name}</button>
            ))}
          </div>
        )}
      </header>
      {bits && (
        <pre tabIndex={0} aria-label="Bit preview" className="num mt-3 max-h-52 overflow-auto rounded-md border border-line bg-deep p-3 text-[13px] leading-6 text-trace">
          {rows.map((r, i) => (
            <div key={i}><span className="mr-4 text-dim select-none">{(i * (hex ? 16 : 8)).toString(16).padStart(4, "0")}</span>{r.match(hex ? /.{1,2}/g : /.{1,8}/g)!.join(" ")}</div>
          ))}
        </pre>
      )}
      <p className="mt-3 max-w-prose text-dim">{note}</p>
      {bits && bitstream_analyzers === 0 && <p className="mt-1 max-w-prose text-dim">Error-correction coding and interleaving are not analysed.</p>}
    </section>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);

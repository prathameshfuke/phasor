export type Severity = "low" | "medium" | "high";

export interface Sample { filename: string; title: string; note: string; sample_rate_hz: number }

export interface Anomaly {
  type: string; severity: Severity; metric_value: number; threshold: number; unit: string;
  description: string; freq_hz: number | null;
}

export interface Analysis {
  analysis_id: string;
  filename: string;
  metadata: {
    format: string; sample_rate_hz: number; baseband_rate_hz: number; samples: number; duration_s: number;
    level_dbfs: number; warnings: string[];
  };
  modulation: {
    label: string; confidence: number; top3: { label: string; confidence: number }[]; stability: number; windows: number;
  };
  parameters: {
    symbol_rate_baud: number | null; symbol_rate_method: string; carrier_hz: number; carrier_is_absolute: boolean;
    carrier_method: string; drift_hz_per_s: number; obw_hz: number; bw_3db_hz: number; band_hz: [number, number];
    snr_db: number; snr_inband_db: number; snr_m2m4_db: number | null; noise_floor_dbfs: number;
    ofdm_subcarrier_spacing_hz: number | null;
  };
  anomalies: Anomaly[];
  demodulation: {
    status: "bits" | "symbols" | "none"; note: string; evm_percent: number | null; evm_kind: string | null;
    rolloff: number | null; modulation_index: number | null;
    bits: { count: number; binary: string; hex: string } | null; bitstream_analyzers: number;
  };
  constellation: { points: [number, number][]; ideal: [number, number][] };
  psd: { freq_hz: number[]; power_dbfs: number[] };
  spectrogram: { db: number[][]; freq_hz: [number, number]; duration_s: number };
  reports: { html: string; md: string };
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  // A host that is starting a new server can lose a request, so never wait for ever.
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(90_000) }).catch((e: Error) => {
    throw new Error(e.name === "TimeoutError" ? "The server did not answer within 90 seconds. Try again." : "The server could not be reached. Check your connection and try again.");
  });
  if (res.ok) return res.json();
  const body = await res.json().catch(() => null);
  const detail = body?.detail;
  throw new Error(typeof detail === "string" ? detail : `The server answered ${res.status}. Check the sample rate and format.`);
}

export const listSamples = () => call<Sample[]>("/api/samples");

export const analyzeSample = (name: string) =>
  call<Analysis>(`/api/samples/${encodeURIComponent(name)}/analyze`, { method: "POST" });

/** Set where the host caps request bodies, as Vercel does. Must be a multiple of 8 so no sample is split. */
const UPLOAD_LIMIT = Number(import.meta.env.VITE_UPLOAD_LIMIT) || Infinity;

export async function analyzeFile(file: File, sampleRate: string, dtype: string) {
  const form = new FormData();
  if (file.size > UPLOAD_LIMIT) {
    const mb = (UPLOAD_LIMIT / 1e6).toFixed(1);
    if (/\.wav$/i.test(file.name)) throw new Error(`This site takes WAV files up to ${mb} MB. Shorten the recording, or run Phasor on your own computer.`);
    form.append("file", file.slice(0, UPLOAD_LIMIT), file.name);
    form.append("file_bytes", String(file.size));
  } else form.append("file", file);
  if (sampleRate) form.append("sample_rate", sampleRate);
  if (dtype) form.append("dtype", dtype);
  return call<Analysis>("/api/analyze", { method: "POST", body: form });
}

export function reportFile({ reports, ...result }: Analysis, format: "html" | "md" | "json") {
  const type = { html: "text/html", md: "text/markdown", json: "application/json" }[format];
  const text = format === "json" ? JSON.stringify(result, null, 1) : reports[format];
  return { href: URL.createObjectURL(new Blob([text], { type })), download: `${result.filename.replace(/\.[^.]*$/, "")}_report.${format}` };
}

/** 125000 -> "125.0 k" with a unit; keeps four significant digits. */
export function si(v: number, unit: string): string {
  const [scale, prefix] = Math.abs(v) >= 1e9 ? [1e9, "G"] : Math.abs(v) >= 1e6 ? [1e6, "M"] : Math.abs(v) >= 1e3 ? [1e3, "k"] : [1, ""];
  const n = v / scale;
  return `${n.toFixed(Math.max(0, 3 - Math.max(1, Math.floor(Math.log10(Math.abs(n) || 1)) + 1)))} ${prefix}${unit}`;
}

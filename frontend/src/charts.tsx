import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { si, type Analysis } from "./api";

const token = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const INK = token("--color-ink"), DIM = token("--color-muted"), LINE = token("--color-rule"), TRACE = token("--color-cool"), SPUR = token("--color-bad");
const FONT = `12px ${token("--font-outlier")}`;
const LEFT = 48, RIGHT = 12; // shared, so the PSD and the waterfall line up on frequency

type Draw = (c: CanvasRenderingContext2D, w: number, h: number) => void;

/** Canvas that redraws on resize and stays sharp on high-density screens. */
function Plot({ draw, label, className }: { draw: Draw; label: string; className: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const paint = () => {
      const { width: w, height: h } = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const c = canvas.getContext("2d")!;
      c.scale(dpr, dpr);
      c.font = FONT;
      if (w > 0 && h > 0) draw(c, w, h);
    };
    paint();
    const seen = new ResizeObserver(paint);
    seen.observe(canvas);
    document.fonts.load(FONT).then(paint);
    return () => seen.disconnect();
  }, [draw]);
  return <canvas ref={ref} role="img" aria-label={label} className={`block w-full ${className}`} />;
}

function ticks(lo: number, hi: number, count: number): number[] {
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

const VIRIDIS = ["440154", "482878", "3e4a89", "31688e", "26828e", "1f9e89", "35b779", "6ece58", "b5de2b", "fde725"].map((h) =>
  [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)));

function viridis(t: number): number[] {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1), i = Math.min(Math.floor(x), VIRIDIS.length - 2);
  return VIRIDIS[i].map((a, k) => a + (VIRIDIS[i + 1][k] - a) * (x - i));
}

/** PSD above, waterfall below, on one frequency axis with one crosshair. */
export function Spectrum({ a }: { a: Analysis }) {
  const { freq_hz: f, power_dbfs: p } = a.psd;
  const [f0, f1] = a.spectrogram.freq_hz;
  const [at, setAt] = useState<number | null>(null); // 0..1 across the plot
  const box = useRef<HTMLDivElement>(null);
  const lines = useMemo(() => a.anomalies.filter((x) => x.freq_hz !== null), [a]);

  const drawPsd = useMemo<Draw>(() => (c, w, h) => {
    const top = 22, bottom = h - 6, peak = Math.max(...p) + 3, low = Math.max(Math.min(...p) - 3, peak - 110);
    const x = (v: number) => LEFT + ((v - f0) / (f1 - f0)) * (w - LEFT - RIGHT);
    const y = (v: number) => top + ((peak - Math.max(v, low)) / (peak - low)) * (bottom - top);
    const [b0, b1] = a.parameters.band_hz;
    c.fillStyle = TRACE; c.globalAlpha = 0.14;
    c.fillRect(x(b0), top, Math.max(x(b1) - x(b0), 1), bottom - top);
    c.globalAlpha = 1;
    c.textAlign = "right"; c.textBaseline = "middle"; c.lineWidth = 1;
    for (const v of ticks(low, peak, 5)) {
      c.strokeStyle = LINE; c.beginPath(); c.moveTo(LEFT, y(v)); c.lineTo(w - RIGHT, y(v)); c.stroke();
      c.fillStyle = DIM; c.fillText(v.toFixed(0), LEFT - 8, y(v));
    }
    c.strokeStyle = TRACE; c.lineWidth = 1.25; c.lineJoin = "round"; c.beginPath();
    f.forEach((v, i) => (i ? c.lineTo(x(v), y(p[i])) : c.moveTo(x(v), y(p[i]))));
    c.stroke();
    c.textBaseline = "alphabetic";
    c.fillStyle = INK;
    const label = `99% OBW ${si(b1 - b0, "Hz")}`;
    const mid = Math.min(Math.max((x(b0) + x(b1)) / 2, LEFT + c.measureText(label).width / 2), w - RIGHT - c.measureText(label).width / 2);
    c.textAlign = "center"; c.fillText(label, mid, 13);
    for (const s of lines) {
      const sx = x(s.freq_hz!);
      c.fillStyle = SPUR;
      c.beginPath(); c.moveTo(sx, top + 9); c.lineTo(sx - 5, top); c.lineTo(sx + 5, top); c.fill();
    }
  }, [a, f, p, f0, f1, lines]);

  const drawWaterfall = useMemo<Draw>(() => {
    const rows = a.spectrogram.db, cols = rows[0].length;
    const sorted = rows.flat().sort((m, n) => m - n);
    const lo = sorted[Math.floor(sorted.length * 0.05)], hi = Math.max(sorted[Math.floor(sorted.length * 0.998)], lo + 1);
    const image = new ImageData(cols, rows.length);
    rows.forEach((row, j) => row.forEach((v, i) => image.data.set([...viridis((v - lo) / (hi - lo)), 255], 4 * (j * cols + i))));
    const off = document.createElement("canvas");
    off.width = cols; off.height = rows.length;
    off.getContext("2d")!.putImageData(image, 0, 0);
    const ms = a.spectrogram.duration_s * 1e3;
    return (c, w, h) => {
      const top = 4, bottom = h - 24, width = w - LEFT - RIGHT;
      c.imageSmoothingEnabled = true;
      c.drawImage(off, LEFT, top, width, bottom - top);
      c.fillStyle = DIM; c.textAlign = "right"; c.textBaseline = "middle";
      for (const v of ticks(0, ms, 4)) if (v < ms * 0.97) c.fillText(v.toFixed(ms < 10 ? 1 : 0), LEFT - 8, top + 5 + (v / ms) * (bottom - top - 5));
      c.textBaseline = "alphabetic";
      for (const v of ticks(f0, f1, Math.max(3, Math.floor(width / 110)))) {
        const x = LEFT + ((v - f0) / (f1 - f0)) * width;
        c.textAlign = x > w - 40 ? "right" : x < LEFT + 30 ? "left" : "center";
        c.fillText(v === 0 ? "0" : si(v, "Hz").replace(/\.0+(?= )/, ""), x, h - 7);
      }
    };
  }, [a, f0, f1]);

  const move = (e: PointerEvent) => {
    const r = box.current!.getBoundingClientRect();
    const t = (e.clientX - r.left - LEFT) / (r.width - LEFT - RIGHT);
    setAt(t >= 0 && t <= 1 ? t : null);
  };
  const i = at === null ? 0 : Math.min(Math.round(at * (f.length - 1)), f.length - 1);
  const near = at === null ? undefined : lines.find((s) => Math.abs(s.freq_hz! - f[i]) < (f1 - f0) * 0.008);

  return (
    <section aria-label="Spectrum" className="flex min-w-0 flex-col">
      <header className="flex h-11 items-center justify-between gap-4 px-4">
        <h2 className="font-medium">Spectrum</h2>
        <p className="num truncate text-[13px] text-dim">
          {at === null ? "dBFS per bin, waterfall in ms" : <>
            <b className="font-medium text-ink">{p[i].toFixed(1)} dBFS</b> at {si(f[i], "Hz")}
            {near && <span className="text-bad"> {near.type.replaceAll("_", " ")}</span>}</>}
        </p>
      </header>
      <div ref={box} onPointerMove={move} onPointerLeave={() => setAt(null)} className="relative flex grow cursor-crosshair flex-col">
        <Plot draw={drawPsd} className="h-56" label={`Power spectral density. 99% occupied bandwidth ${si(a.parameters.obw_hz, "Hz")}.`} />
        <div className="relative min-h-64 grow"><Plot draw={drawWaterfall} className="absolute inset-0 h-full" label="Waterfall: power over time and frequency" /></div>
        {at !== null && <div className="pointer-events-none absolute inset-y-0 w-px bg-ink/60"
          style={{ left: `calc(${LEFT}px + (100% - ${LEFT + RIGHT}px) * ${at})` }} />}
      </div>
    </section>
  );
}

export function Constellation({ a }: { a: Analysis }) {
  const { points, ideal } = a.constellation, d = a.demodulation;
  const draw = useMemo<Draw>(() => (c, w, h) => {
    const reach = Math.max(1.5, ...ideal.flat().map((v) => Math.abs(v) + 0.35));
    const half = Math.min(w, h) / 2 - 4, cx = w / 2, cy = h / 2;
    const x = (v: number) => cx + (v / reach) * half, y = (v: number) => cy - (v / reach) * half;
    c.strokeStyle = LINE; c.lineWidth = 1;
    c.beginPath();
    for (const v of [-1, 0, 1]) { c.moveTo(x(v), cy - half); c.lineTo(x(v), cy + half); c.moveTo(cx - half, y(v)); c.lineTo(cx + half, y(v)); }
    c.stroke();
    c.fillStyle = DIM;
    c.textAlign = "right"; c.fillText("I", cx + half - 4, cy - 6);
    c.textAlign = "left"; c.fillText("Q", cx + 6, cy - half + 12);
    c.fillStyle = TRACE; c.globalAlpha = 0.5;
    for (const [i, q] of points) if (Math.abs(i) < reach && Math.abs(q) < reach) { c.beginPath(); c.arc(x(i), y(q), 1.6, 0, 7); c.fill(); }
    c.globalAlpha = 1;
    c.strokeStyle = INK; c.lineWidth = 1.25;
    for (const [i, q] of ideal) { c.beginPath(); c.arc(x(i), y(q), ideal.length > 16 ? 3.5 : 6, 0, 7); c.stroke(); }
  }, [points, ideal]);

  return (
    <section aria-label="Constellation" className="flex min-w-0 flex-col">
      <header className="flex h-11 items-center justify-between gap-4 px-4">
        <h2 className="font-medium">Constellation</h2>
        <p className="num text-[13px] text-dim">{ideal.length ? "rings mark ideal points" : "baseband samples"}</p>
      </header>
      <div className="px-4"><Plot draw={draw} className="h-72" label={`I against Q, ${points.length} points`} /></div>
      <dl className="grid gap-y-1.5 px-4 pt-3 pb-4">
        <div className="flex items-baseline justify-between gap-3">
          <dt className="text-dim">{d.evm_kind === "frequency deviation error" ? "Deviation error" : "EVM"}</dt>
          <dd className="num text-xl font-medium">{d.evm_percent === null ? "n/a" : `${d.evm_percent.toFixed(1)}%`}</dd>
        </div>
        {d.rolloff !== null && <Pair k="Roll-off" v={d.rolloff.toFixed(2)} />}
        {d.modulation_index !== null && <Pair k="Mod. index" v={d.modulation_index.toFixed(2)} />}
        {a.parameters.snr_m2m4_db !== null && <Pair k="Symbol SNR" v={`${a.parameters.snr_m2m4_db.toFixed(1)} dB`} />}
      </dl>
    </section>
  );
}

const Pair = ({ k, v }: { k: string; v: string }) => (
  <div className="flex items-baseline justify-between gap-2"><dt className="text-dim">{k}</dt><dd className="num">{v}</dd></div>
);

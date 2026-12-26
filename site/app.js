// Every picture here is drawn from data/: results Phasor returned for its six demo captures.
const $ = (s) => document.querySelector(s), css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const [GROUND, LINE, INK, DIM, BLUE, AMBER, RED] = ["--ground", "--line", "--ink", "--dim", "--blue", "--amber", "--red"].map(css);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]];
const N = 256, clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));

const hz = (v, unit = "Hz") => { const [s, p] = Math.abs(v) >= 1e6 ? [1e6, "M"] : Math.abs(v) >= 1e3 ? [1e3, "k"] : [1, ""]; return `${Number((v / s).toPrecision(3))} ${p}${unit}`; };
const signed = (v) => (v > 0 ? "+" : "") + hz(v);

// Size a canvas to its box and return a context in CSS pixels.
function pen(cv) {
  const r = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
  const c = cv.getContext("2d");
  c.setTransform(r, 0, 0, r, 0, 0); c.clearRect(0, 0, w, h);
  return [c, w, h];
}

// The waterfall is a 256 x 256 grey image, one row per moment, spanning c.lo to c.hi dB.
const falls = new Map();
function fall(cap) {
  if (!falls.has(cap.key)) falls.set(cap.key, (async () => {
    const img = new Image(); img.src = `data/${cap.key}.png`; await img.decode();
    const make = () => Object.assign(document.createElement("canvas"), { width: N, height: N });
    const cv = make(), c = cv.getContext("2d", { willReadFrequently: true });
    c.drawImage(img, 0, 0);
    const px = c.getImageData(0, 0, N, N), db = new Float32Array(N * N), [lo, hi] = cap.cut;
    for (let i = 0; i < db.length; i++) {
      db[i] = cap.lo + px.data[4 * i] / 255 * (cap.hi - cap.lo);
      const x = clamp((db[i] - lo) / (hi - lo)) * 8.999, k = x | 0;
      for (let n = 0; n < 3; n++) px.data[4 * i + n] = VIRIDIS[k][n] + (VIRIDIS[k + 1][n] - VIRIDIS[k][n]) * (x - k);
    }
    c.putImageData(px, 0, 0);
    const up = make(), u = up.getContext("2d"); // newest row on top, for playback
    u.translate(0, N); u.scale(1, -1); u.drawImage(cv, 0, 0);
    return { cv, up, db };
  })());
  return falls.get(cap.key);
}

function curve(c, values, x0, w, y) {
  c.beginPath();
  values.forEach((v, i) => c[i ? "lineTo" : "moveTo"](x0 + i / (values.length - 1) * w, y(v)));
  c.strokeStyle = BLUE; c.lineWidth = 1.75; c.lineJoin = "round"; c.stroke();
}
function tag(c, text, x, y, { color = RED, align = "center" } = {}) {
  c.font = "15px Hyper, monospace"; c.textAlign = "left"; c.textBaseline = "middle";
  const w = c.measureText(text).width + 16, left = align === "center" ? x - w / 2 : align === "right" ? x - w : x;
  c.fillStyle = GROUND; c.beginPath(); c.roundRect(left, y - 13, w, 26, 4); c.fill();
  c.fillStyle = color; c.fillText(text, left + 8, y + 1);
}

// Hero: the jammed OFDM capture, played back row by row.
async function hero(cap) {
  const cv = $("#live"), hold = $("#hold"), { up, db } = await fall(cap);
  const level = new Float32Array(N), jam = cap.faults.find((f) => f.type === "spur"), fx = (f) => (f - cap.freq[0]) / (cap.freq[1] - cap.freq[0]);
  // The dropout is the run of rows whose mean level collapses.
  const mean = [...Array(N)].map((_, r) => db.subarray(r * N, r * N + N).reduce((a, b) => a + b) / N), mid = (Math.max(...mean) + Math.min(...mean)) / 2;
  const gap = mean.flatMap((m, r) => (m < mid ? [r] : [])), gapAt = (gap[0] + gap.at(-1)) / 2;
  let t = still ? N - 1 : 60, then = 0, running = !still, seen = true;
  level.set(db.subarray(60 * N, 61 * N));

  function draw() {
    const [c, w, h] = pen(cv), narrow = innerWidth < 800;
    const x0 = narrow ? 0 : w * 0.45, span = w - x0, split = h * (narrow ? 0.42 : 0.47), fh = h - split, top = narrow ? 34 : h * 0.17;
    c.imageSmoothingQuality = "high";
    c.save(); c.beginPath(); c.rect(x0, split, span, fh); c.clip();
    const y = split + (t - N) / N * fh;
    c.drawImage(up, x0, y + fh, span, fh); c.drawImage(up, x0, y, span, fh + 1); // 1px overlap hides the join
    c.restore();
    const lo = cap.cut[0] - 4, hi = cap.hi + 1, ty = (v) => split - 10 - clamp((v - lo) / (hi - lo)) * (split - 10 - top);
    curve(c, still ? cap.psd.filter((_, i) => i % 2 === 0) : [...level], x0, span, still ? ((a, b) => (v) => split - 10 - clamp((v - a) / (b - a)) * (split - 10 - top))(Math.min(...cap.psd) - 2, Math.max(...cap.psd) + 1) : ty);
    if (!narrow) { const g = c.createLinearGradient(x0, 0, x0 + span * 0.26, 0); g.addColorStop(0, GROUND); g.addColorStop(1, GROUND + "00"); c.fillStyle = g; c.fillRect(x0 - 1, 0, span * 0.26, h); }
    tag(c, `Jammer ${signed(jam.hz)}`, x0 + fx(jam.hz) * span, top - 18);
    const age = (t - gapAt + N) % N, gy = split + age / N * fh;
    if (age > 6 && age < N - 8) tag(c, "Dropout 2.9 ms", x0 + span * (narrow ? 0.3 : 0.46), gy, { color: INK });
  }
  function tick(now) {
    if (!running || !seen) { then = 0; return; }
    const dt = then ? Math.min(0.05, (now - then) / 1000) : 0; then = now;
    t = (t + dt * 17) % N;
    const row = (t | 0) * N, k = 1 - Math.exp(-dt * 14);
    for (let i = 0; i < N; i++) level[i] += (db[row + i] - level[i]) * k;
    draw(); requestAnimationFrame(tick);
  }
  const go = () => { if (running && seen && !then) requestAnimationFrame(tick); };
  hold.hidden = still;
  hold.addEventListener("click", () => { running = !running; hold.textContent = running ? "Pause" : "Play"; go(); });
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; go(); }).observe(cv);
  addEventListener("resize", draw);
  draw(); go();
}

function constellation(cv, cap, { size = 2, count = cap.points.length } = {}) {
  const [c, w, h] = pen(cv), r = Math.min(w, h) / 2 - 20, x = w / 2, y = h / 2;
  const far = Math.max(1.25, ...cap.points.map(([a, b]) => Math.max(Math.abs(a), Math.abs(b))));
  c.strokeStyle = LINE; c.lineWidth = 1;
  c.beginPath(); c.moveTo(x - r, y); c.lineTo(x + r, y); c.moveTo(x, y - r); c.lineTo(x, y + r); c.stroke();
  c.fillStyle = BLUE; c.globalAlpha = 0.6;
  for (let i = 0; i < count; i++) { const [a, b] = cap.points[i]; c.beginPath(); c.arc(x + a / far * r, y - b / far * r, size, 0, 7); c.fill(); }
  c.globalAlpha = 1;
}

function spectrum(c, cap, x0, top, w, h) {
  const lo = Math.min(...cap.psd) - 2, hi = Math.max(...cap.psd) + 2, fx = (f) => x0 + (f - cap.freq[0]) / (cap.freq[1] - cap.freq[0]) * w, y = (v) => top + h - (v - lo) / (hi - lo) * h;
  c.fillStyle = BLUE; c.globalAlpha = 0.13; c.fillRect(fx(cap.band[0]), top, fx(cap.band[1]) - fx(cap.band[0]), h); c.globalAlpha = 1;
  curve(c, cap.psd, x0, w, y);
  return { fx, y, at: (f) => { const i = Math.round((f - cap.freq[0]) / (cap.freq[1] - cap.freq[0]) * 511); return y(Math.max(...cap.psd.slice(Math.max(0, i - 2), i + 3))); } };
}

async function plot(cap) {
  const cv = $("#plot"), { cv: water } = await fall(cap);
  if (cap !== chosen) return;
  const [c, w, h] = pen(cv), split = h * 0.42;
  const s = spectrum(c, cap, 0, 40, w, split - 48);
  c.imageSmoothingQuality = "high"; c.drawImage(water, 0, split, w, h - split - 30);
  for (const f of cap.faults) if (f.hz !== null && f.type !== "lo_leakage") tag(c, signed(f.hz), clamp(s.fx(f.hz), 60, w - 60), clamp(s.at(f.hz) - 18, 16, split));
  c.font = "15px Hyper, monospace"; c.fillStyle = DIM; c.textBaseline = "middle";
  [["left", 10, cap.freq[0]], ["center", w / 2, (cap.freq[0] + cap.freq[1]) / 2], ["right", w - 10, cap.freq[1]]].forEach(([a, x, f]) => { c.textAlign = a; c.fillText(hz(f), x, h - 14); });
  cv.setAttribute("aria-label", `Spectrum and waterfall of ${cap.title}, ${cap.ms} milliseconds from top to bottom`);
}

let chosen = null;
function choose(cap) {
  chosen = cap;
  document.querySelectorAll(".list button").forEach((b) => { const on = b.dataset.key === cap.key; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
  $("#r-label").textContent = cap.label;
  $("#r-rate-k").textContent = cap.spacing ? "Subcarriers" : "Symbol rate";
  $("#r-rate").textContent = cap.rate ? hz(cap.rate, "Bd") : cap.spacing ? hz(cap.spacing) : "None";
  $("#r-carrier-k").textContent = cap.absolute ? "Carrier" : "Carrier offset";
  $("#r-carrier").textContent = hz(cap.carrier); $("#r-obw").textContent = hz(cap.obw); $("#r-snr").textContent = `${cap.snr} dB`;
  const names = { spur: cap.key === "ofdm" ? "Jammer" : "Spur", lo_leakage: "Oscillator leakage", carrier_drift: "Carrier drift", dropout: "Dropout" };
  $("#faults").replaceChildren(...(cap.faults.length ? cap.faults : [null]).map((f) => {
    const li = document.createElement("li");
    if (!f) { li.textContent = "Nothing wrong found."; return li; }
    const b = document.createElement("b"); b.textContent = `${names[f.type] ?? f.type}. `; li.append(b, f.text); return li;
  }));
  $("#live-link").href = `https://phasor-lilac.vercel.app/?demo=${encodeURIComponent(cap.file)}`;
  plot(cap); constellation($("#dots"), cap, { size: 1.75 });
}

function picker(caps) {
  const list = $(".list");
  caps.forEach((cap) => {
    const b = document.createElement("button"), t = document.createElement("b"), n = document.createElement("span");
    b.type = "button"; b.role = "tab"; b.dataset.key = cap.key; b.setAttribute("aria-controls", "panel");
    t.textContent = cap.title; n.textContent = cap.note; b.append(t, n);
    b.addEventListener("click", () => choose(cap)); list.append(b);
  });
  list.addEventListener("keydown", (e) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault(); const i = (caps.indexOf(chosen) + step + caps.length) % caps.length; choose(caps[i]); list.children[i].focus();
  });
}

// QPSK: symbols land one by one while the bytes they carry are written out.
function bits(cap) {
  const cv = $("#qpsk"), hex = $("#hex"), pairs = cap.hex.match(/../g).slice(0, 112);
  let share = still ? 1 : 0;
  const draw = () => { constellation(cv, cap, { size: 4, count: Math.ceil(cap.points.length * share) }); hex.textContent = pairs.slice(0, Math.ceil(pairs.length * share)).join(" "); };
  draw(); addEventListener("resize", draw);
  if (still) return;
  new IntersectionObserver(([e], me) => {
    if (!e.isIntersecting) return;
    me.disconnect(); const start = performance.now();
    (function tick(now) { share = clamp((now - start) / 2600); draw(); if (share < 1) requestAnimationFrame(tick); })(start);
  }, { threshold: 0.35 }).observe(cv);
}

function faults(cap) {
  const draw = () => {
    const [c, w, h] = pen($("#bpsk")), s = spectrum(c, cap, 0, 44, w, h - 48);
    for (const f of cap.faults) if (f.hz !== null) {
      const x = s.fx(f.hz), y = s.at(f.hz);
      tag(c, f.type === "spur" ? "Spur" : "Leakage", x, Math.max(16, y - 20));
    }
  };
  draw(); addEventListener("resize", draw);
}

const copy = $("#copy");
copy.addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("#cmd").textContent); copy.textContent = "Copied"; } catch { getSelection().selectAllChildren($("#cmd")); copy.textContent = "Press ⌘C"; }
  setTimeout(() => { copy.textContent = "Copy"; }, 2000);
});
// The app's server sleeps when nobody uses it. Wake it as soon as someone reaches for the link.
let woken = false;
document.querySelectorAll("[data-app]").forEach((a) => ["pointerenter", "focus", "touchstart"].forEach((e) => a.addEventListener(e, () => {
  if (!woken) { woken = true; fetch("https://phasor-lilac.vercel.app/api/samples", { mode: "no-cors" }).catch(() => {}); }
}, { passive: true })));

(async () => {
  const caps = await (await fetch("data/captures.json")).json(), by = Object.fromEntries(caps.map((c) => [c.key, c]));
  await Promise.all([document.fonts.load("15px Hyper"), document.fonts.load("500 20px Host")]);
  picker(caps); choose(caps[0]); hero(by.ofdm); bits(by.clean); faults(by.drifting);
  addEventListener("resize", () => { plot(chosen); constellation($("#dots"), chosen, { size: 1.75 }); });
})();

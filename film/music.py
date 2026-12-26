"""Original score, synthesised to the cuts in film.html at 120 bpm:  python film/music.py out.wav"""
import json
import sys
import wave
from pathlib import Path

import numpy as np

RATE, SECONDS, BEAT = 48_000, 40, 0.5
N = RATE * SECONDS
mix, wet = np.zeros((N, 2)), np.zeros((N, 2))
rng = np.random.default_rng(7)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)  # noqa: E731


def ts(sec):
    return np.arange(int(sec * RATE)) / RATE


def add(x, at, gain, pan=0.0, send=0.25):
    i = int(at * RATE)
    x = x[: max(N - i, 0)]
    lr = np.stack([x * gain * min(1, 1 - pan), x * gain * min(1, 1 + pan)], 1)
    mix[i:i + len(x)] += lr
    wet[i:i + len(x)] += lr * send


def kick(deep=1.0):
    t = ts(0.5)
    return np.exp(-t * 9) * np.sin(2 * np.pi * (44 * t + 4.2 * deep * (1 - np.exp(-t * 34)))) + 0.4 * np.exp(-t * 300) * rng.normal(size=len(t))


def boom():
    t = ts(2.6)
    return np.exp(-t * 1.7) * np.tanh(2.2 * np.sin(2 * np.pi * (36 * t + 7 * (1 - np.exp(-t * 11)))))


def tick(decay=110):
    t = ts(0.08)
    return np.exp(-t * decay) * np.diff(rng.normal(size=len(t) + 1))


def bass(note, sec):
    t = ts(sec)
    x = sum(np.sin(2 * np.pi * hz(note) * k * t) / k * np.exp(-t * k * 1.6) for k in range(1, 7))
    return np.minimum(1, t / 0.005) * np.minimum(1, (sec - t) / 0.03) * x


def pluck(note, decay=6.0):
    t = ts(1.1)
    return np.minimum(1, t / 0.002) * sum(np.exp(-t * decay * k) * np.sin(2 * np.pi * hz(note) * k * t) / k for k in (1, 2, 3, 5))


def pad(notes, sec, attack=0.5, release=0.7):
    t = ts(sec)
    env = np.minimum(1, t / attack) * np.minimum(1, (sec - t) / release)
    return env * sum(np.sin(2 * np.pi * hz(n + d) * k * t + 3 * n * k) / k**2 for n in notes for d in (-0.06, 0.06) for k in (1, 2, 3)) / len(notes)


def static(sec):
    """Radio noise through a slowly moving band."""
    x = np.fft.rfft(rng.normal(size=int(sec * RATE)))
    f = np.fft.rfftfreq(int(sec * RATE), 1 / RATE)
    x = np.fft.irfft(x * np.exp(-((np.log2(np.maximum(f, 20) / 1500) / 1.3) ** 2)), int(sec * RATE))
    return x / np.abs(x).max()


def riser(sec):
    t = ts(sec)
    return (t / sec) ** 3 * (0.5 * static(sec) + 0.4 * np.sin(2 * np.pi * (110 * t + 220 * t**2 / sec)))


# 0-4 the carrier arrives, alone
add(boom(), 0.25, 0.55, send=0.5)
add(pad((38, 50), 4.2, 0.4, 0.3), 0.25, 0.22)
add(boom(), 1.0, 0.3), add(tick(40), 1.0, 0.2)
add(riser(1.6), 2.4, 0.2)
# 4-8 noise
t = ts(4)
add(static(4) * np.minimum(1, t / 0.02) * (0.35 + 0.65 * (t < 1.5)), 4, 0.34, send=0.1)
add(boom(), 4, 0.45), add(boom(), 6, 0.4)
add(riser(1.4), 6.6, 0.25)
# 8-18 measured: the groove
roots = [38, 38, 41, 36, 38, 38, 34, 36, 38, 38]
for beat in range(20):
    at = 8 + beat * BEAT
    add(kick(), at, 0.5, send=0.04)
    add(tick(), at + BEAT / 2, 0.07, 0.3)
    for s in (0, 0.25, 0.375):
        add(bass(roots[beat // 2], 0.12), at + s, 0.2, send=0.05)
for i in range(4):
    add(pluck(62 + (0, 3, 7, 12)[i]), 10 + i * BEAT, 0.2, (-0.6, -0.2, 0.2, 0.6)[i], 0.6)
# 13-15.1 a detuned cluster that comes into tune as the constellation locks
t = ts(3.6)
bend = np.clip(1 - (t - 0.7) / 1.4, 0, 1) ** 2
for k, note in enumerate((50, 57, 62, 65, 69)):
    phase = 2 * np.pi * np.cumsum(hz(note + bend * (-1) ** k * (1.5 + k))) / RATE
    add(np.minimum(1, t / 0.2) * np.minimum(1, (3.6 - t) / 1.2) * (np.sin(phase) + 0.3 * np.sin(2 * phase)), 13, 0.055, (k - 2) * 0.35, 0.5)
add(boom(), 15.1, 0.5), add(pluck(74), 15.1, 0.16, send=0.7), add(pluck(81), 15.5, 0.12, send=0.7)
# 18-21.5 ten names, one hit each
for i, note in enumerate((50, 53, 57, 62, 65, 69, 74, 77, 81, 86)):
    at = 18 + i * 0.25
    add(kick(0.7), at, 0.42, send=0.03), add(tick(60), at, 0.2, 0.4 * (-1) ** i), add(pluck(note, 11), at, 0.2, 0.5 * (-1) ** i, 0.3)
add(boom(), 20.5, 0.5), add(pad((50, 57, 62), 1.1, 0.05, 0.4), 20.5, 0.2)
# 21.5-26 something is wrong
add(pad((38, 44, 50), 4.6, 0.6, 0.3), 21.5, 0.2)
for i in range(18):
    add(tick(90), 21.5 + i * 0.25, 0.05 + 0.04 * (i % 2), 0.4 * (-1) ** i)
for i, at in enumerate((23, 24, 25)):
    add(boom(), at, 0.55), add(bass(32 + i, 0.4), at, 0.3), add(pluck(56 + 6 * i, 4), at, 0.22, 0.4 * (-1) ** i, 0.7)
# 26-29.5 the recovered bits, keyed as two tones
bits = json.loads((Path(__file__).parent / "data.json").read_text())["qpsk"]["bits"]
t = ts(0.05)
for i in range(68):
    tone = np.sin(2 * np.pi * (1318.5 if bits[i] == "1" else 880) * t) * np.minimum(1, t / 0.002) * np.minimum(1, (0.05 - t) / 0.004)
    add(tone, 26 + i * 0.025, 0.05 * min(1, i / 12 + 0.2), 0.6 * (-1) ** i, 0.3)
for beat in range(3):
    add(kick(), 26 + beat * BEAT, 0.45, send=0.03)
add(boom(), 27.6, 0.6), add(pad((41, 53, 57, 60), 2.2, 0.05, 0.5), 27.6, 0.24)
# 29.5-33 the product: open and warm
for at, chord in ((29.5, (34, 53, 58, 62, 65)), (31.25, (36, 52, 55, 60, 64))):
    add(pad(chord, 2.0, 0.15, 0.4), at, 0.3, send=0.5)
for i, note in enumerate((65, 70, 74, 77, 74, 70, 65, 67, 72, 76, 79, 76, 72, 67)):
    add(pluck(note), 29.5 + i * 0.25, 0.1, 0.5 * (-1) ** i, 0.6)
for beat in range(7):
    add(kick(), 29.5 + beat * BEAT, 0.36, send=0.03)
# 33-37 the four parts of the stack, one a beat, then a breath
for i, (note, root) in enumerate(((62, 38), (65, 38), (69, 41), (74, 43))):
    at = 33.1 + i * BEAT
    add(kick(), at, 0.42, send=0.03), add(tick(60), at, 0.12, 0.3 * (-1) ** i), add(pluck(note), at, 0.17, 0.4 * (-1) ** i, 0.6)
    add(bass(root, 0.4), at, 0.22, send=0.05)
add(pad((43, 55, 59, 62), 2.3, 0.1, 0.8), 34.6, 0.26, send=0.5), add(riser(1.2), 35.75, 0.12)
# 37-40 one carrier, and then its two sidebands
t = ts(3)
env = np.minimum(1, t / 0.01) * np.exp(-t * 0.9) * np.minimum(1, (3 - t) / 0.9)
depth = np.clip((t - 0.5) / 0.3, 0, 1)
add(env * np.sin(2 * np.pi * 293.66 * t) * (1 + depth * np.cos(2 * np.pi * 146.83 * t)), 37, 0.24, send=0.6)
add(boom(), 37.05, 0.6), add(pad((38, 50, 57, 62, 66), 2.5, 0.1, 1.2), 37.5, 0.3, send=0.6), add(pluck(86, 3), 38, 0.1, send=0.9)

# A dark room: convolution with decaying noise, rolled off above 2.5 kHz so the ticks do not hiss.
room = rng.normal(size=(int(1.8 * RATE), 2)) * np.exp(-ts(1.8) * 3.6)[:, None]
size = 1 << int(np.ceil(np.log2(N + len(room))))
dark = 1 / (1 + (np.fft.rfftfreq(size, 1 / RATE) / 2500) ** 2)[:, None]
tail = np.fft.irfft(dark * np.fft.rfft(wet, size, axis=0) * np.fft.rfft(room, size, axis=0), size, axis=0)[:N]
out = mix + tail * 0.02
out = np.tanh(1.5 * out / np.percentile(np.abs(out), 99.9)) * 0.89
out *= np.minimum(1, (SECONDS - np.arange(N) / RATE) / 0.4)[:, None]
with wave.open(sys.argv[1], "wb") as f:
    f.setnchannels(2), f.setsampwidth(2), f.setframerate(RATE)
    f.writeframes((out * 32767).astype("<i2").tobytes())

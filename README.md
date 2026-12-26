![Phasor. Give it a radio recording. It tells you what is in it.](docs/cover.webp)

# Phasor

Phasor reads a radio recording and tells you what is in it: the modulation, the symbol rate, the carrier, the bandwidth, the noise, what is wrong with the signal, and for simple digital modulations, the bits.

It takes `.iq` and `.wav` files, runs on a CPU, and serves its web interface and API on one port. Nothing is loaded from the internet at run time.

https://github.com/user-attachments/assets/17360426-cda3-4cb1-a8a0-af207e57fcf6

The full-quality film is [`film/phasor.mp4`](film/phasor.mp4).

## See it

**A clean QPSK signal.** The spectrum and waterfall, the measured figures, the constellation, and what the classifier thinks.

![Phasor analysing a clean QPSK recording](docs/app.webp)

**A jammed OFDM signal.** The red mark is the jammer. The dark stripe is a 3 ms dropout. Both are reported with their frequency or time.

![Phasor finding a jammer and a dropout in an OFDM recording](docs/jammed.webp)

**A faulty BPSK transmitter.** Carrier drift, a spur and oscillator leakage, all found in one recording, and the bits still recovered.

![Phasor finding three faults in a BPSK recording](docs/drifting.webp)

## Run it

```bash
bash setup.sh
.venv/bin/python -m backend.main
```

Open port 8000. In GitHub Codespaces the port is forwarded for you. Choose a demo capture or drop in a recording.

## What it reads

| File | Read as |
|---|---|
| `.iq`, `.bin` | Interleaved I/Q. The sample format is detected, or you choose it |
| `.cf32`, `.cs16`, `.cu8` | 32-bit float, 16-bit integer, or 8-bit RTL-SDR samples |
| `.wav`, 2 channels | I on the left, Q on the right |
| `.wav`, 1 channel | A real passband recording, turned into I/Q with a Hilbert transform |

A raw I/Q file does not carry its sample rate. Enter it, or 1 MHz is assumed and every figure in hertz scales with it. Captures need at least 2,048 samples, and only the first 1,048,576 are analysed.

## How it works

![Read, measure, recognise, inspect, demodulate](docs/how.webp)

Measurement and recognition are kept apart. Everything with a unit is measured by signal processing. The neural network only names the modulation.

| Stage | Code | Method |
|---|---|---|
| Read | [`backend/dsp/loader.py`](backend/dsp/loader.py) | Decodes the file, removes DC, finds the active burst |
| Measure | [`backend/dsp/parameters.py`](backend/dsp/parameters.py) | Welch spectrum, 99% and -3 dB bandwidth, SNR, carrier from the x² or x⁴ line, symbol rate from the cyclostationary line |
| Recognise | [`backend/ml/`](backend/ml) | 1D ResNet and bidirectional GRU on overlapping 1,024-sample windows, averaged over the capture |
| Inspect | [`backend/dsp/anomalies.py`](backend/dsp/anomalies.py) | LO leakage, I/Q imbalance, carrier drift, spurs and jamming, clipping, dropouts and impulses |
| Demodulate | [`backend/dsp/demodulator.py`](backend/dsp/demodulator.py) | Carrier, timing and phase recovery, constellation, EVM. Bits for BPSK, QPSK and GFSK |

The ten classes are BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, GFSK, AM-DSB, WBFM and OFDM.

## How accurate it is

![Accuracy against signal-to-noise ratio, and the confusion matrix](docs/results.webp)

<!-- results -->
Whole captures of 65,536 samples, 60 at each SNR, with random symbol rate, pulse shape, carrier offset and phase noise:

| SNR, dB | Modulation correct | Symbol rate within 0.2% | Carrier error, Hz | SNR error, dB | Bit errors, BPSK / QPSK / GFSK |
|---|---|---|---|---|---|
| 0 | 93% | 98% | 1.9 | 0.27 | 0 / 0.073% / 1.5% |
| 5 | 98% | 100% | 1.5 | 0.24 | 0 / 0 / 0 |
| 10 | 100% | 100% | 1.6 | 0.24 | 0 / 0 / 0 |
| 20 | 100% | 100% | 1.7 | 0.23 | 0 / 0 / 0 |

Errors are medians. 235 of 240 captures were named correctly, and 120 of 120 at 10 dB and above. The anomaly detectors raised no false alarms on these captures, none of which has a fault.

On single 1,024-sample frames, which also carry random hardware faults, the classifier scores **95.2% at 10 dB SNR and above**, and 82.0% over the full range from -10 to 20 dB.
<!-- /results -->

SNR here is signal power over noise power in the whole sampled bandwidth. Most of a capture's bandwidth is usually empty, so the SNR inside the signal's own band is higher.

Most of the remaining errors at 10 dB and above are 16QAM read as 64QAM or the reverse, about one frame in six. The application averages up to 256 frames of a capture, which settles most of these cases.

Both tests use synthetic signals. The full numbers are in [`models/metrics.json`](models/metrics.json) and [`models/benchmark.json`](models/benchmark.json).

## What it does not do

- **Error correction and interleaving are not analysed.** `BITSTREAM_ANALYZERS` in `demodulator.py` is the place to add them: a list of functions that receive the recovered bits.
- **Bits keep a phase ambiguity.** Without a known preamble, BPSK bits may be inverted and QPSK symbols may be rotated by a multiple of 90°.
- **Real recordings are much harder than the synthetic tests.** On 18 published off-air recordings (FM, GSM, LTE, satellites, tyre sensors) it named 7 modulations and found 2 of 13 symbol rates. Run `python -m tests.real_recordings` to repeat this. A modulation outside the ten classes is still labelled as one of them.
- **SNR of unfiltered OFDM tops out near 23 dB.** Its spectral skirts look like a noise floor, so cleaner signals are under-reported.
- **One signal at a time.** With several emissions in a capture, the strongest is analysed.

## API

| Request | Returns |
|---|---|
| `POST /api/analyze` with `file`, optional `sample_rate` and `dtype` | The full analysis as JSON |
| `GET /api/samples` | The six demo captures |
| `POST /api/samples/{filename}/analyze` | The analysis of a demo capture |
| `GET /api/report/{analysis_id}?format=html` | A standalone report, also as `md` or `json` |
| `GET /api/model` | The classifier's test results |

There is no sign-in and no rate limit. Run it on a trusted network. Reports are kept in memory, the latest 50, until the server restarts.

## Train and test

```bash
.venv/bin/python -m backend.ml.train --frames 40000 --epochs 25  # the shipped model, 73 minutes on 4 CPU cores
.venv/bin/python -m backend.data.rf_generator # rewrites demo_captures/
.venv/bin/python -m pytest                    # every check compares with the value the signal was made with
.venv/bin/python -m tests.benchmark           # random captures through the whole pipeline
```

Training writes `models/amc_best.pt` and `models/metrics.json`, and fails if accuracy at 10 dB SNR and above is under 85%.

![Phasor. Give it a radio recording. It tells you what is in it.](docs/cover.webp)

# Phasor

Phasor reads a radio recording and tells you what is in it: the modulation, the symbol rate, the carrier, the bandwidth, the noise, what is wrong with the signal, and for simple digital modulations, the bits.

It takes `.iq` and `.wav` files, runs on a CPU, and serves its web interface and API on one port. Nothing is loaded from the internet at run time.

https://github.com/user-attachments/assets/a015f64d-3455-4f9e-89d3-a09d38c57542

The full-quality film is [`film/phasor.mp4`](film/phasor.mp4).

**[Visit the website](https://phasor-rf.vercel.app)** or **[try it in your browser](https://phasor-lilac.vercel.app).** The hosted copy takes WAV files up to 4.2 MB, and reads the first 4.2 MB of other recordings. The first analysis after a quiet spell takes longer while the server starts.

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

To host your own copy on Vercel, run `vercel deploy --prod`. It builds [`Dockerfile.vercel`](Dockerfile.vercel).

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
| Read | [`backend/dsp/loader.py`](backend/dsp/loader.py) | Decodes the file, removes DC, finds the bursts |
| Measure | [`backend/dsp/parameters.py`](backend/dsp/parameters.py) | Welch spectrum, 99% and -3 dB bandwidth, SNR, carrier from the x² or x⁴ line, symbol rate from cyclostationary lines averaged over the bursts |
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
| 0 | 100% | 98% | 1.9 | 0.27 | 0 / 0.073% / 1.5% |
| 5 | 100% | 100% | 1.5 | 0.24 | 0 / 0 / 0 |
| 10 | 100% | 100% | 1.6 | 0.24 | 0 / 0 / 0 |
| 20 | 100% | 100% | 1.7 | 0.23 | 0 / 0 / 0 |

Errors are medians. 240 of 240 captures were named correctly, and 120 of 120 at 10 dB and above. The anomaly detectors raised no false alarms on these captures, none of which has a fault.

On single 1,024-sample frames, which also carry random hardware faults, the classifier scores **94.4% at 10 dB SNR and above**, and 80.5% over the full range from -10 to 20 dB.
<!-- /results -->

SNR here is signal power over noise power in the whole sampled bandwidth. Most of a capture's bandwidth is usually empty, so the SNR inside the signal's own band is higher.

Most of the remaining errors at 10 dB and above are 16QAM read as 64QAM or the reverse, about one frame in five. The application averages up to 256 frames of a capture, which settles these cases on the synthetic captures.

Both tests use synthetic signals. The full numbers are in [`models/metrics.json`](models/metrics.json) and [`models/benchmark.json`](models/benchmark.json).

### On real recordings

These are off-air recordings published by others: FM radio, GSM, LTE, satellites and wireless sensors.

| Recordings | Modulation correct | Symbol rate within 0.5% |
|---|---|---|
| **10 set aside before tuning, scored once** | **9 of 10** | **0 of 6** |
| 18 used for tuning | 15 of 18 | 8 of 13 |

The first row is the fair test. The code and the model were tuned on the second list only.

**Trust the modulation more than the symbol rate.** Over both lists, the rate was right for 7 of 9 BPSK satellite signals but only 1 of 10 FSK signals, where it is often two or four times too high, or half. Each result is in [`models/real_recordings.json`](models/real_recordings.json).

## What it does not do

- **Error correction and interleaving are not analysed.** `BITSTREAM_ANALYZERS` in `demodulator.py` is the place to add them: a list of functions that receive the recovered bits.
- **Bits keep a phase ambiguity.** Without a known preamble, BPSK bits may be inverted and QPSK symbols may be rotated by a multiple of 90°.
- **Symbol rates of real FSK signals are usually wrong.** See the table above.
- **LTE subcarrier spacing can be wrong or missing.** Two of the seven LTE recordings read 45.7 kHz instead of 15 kHz, and two give no spacing.
- **A modulation outside the ten classes is still labelled as one of them.**
- **SNR of unfiltered OFDM tops out near 23 dB.** Its spectral skirts look like a noise floor, so cleaner signals are under-reported.
- **One signal at a time.** With several emissions in a capture, the strongest is analysed.

## API

| Request | Returns |
|---|---|
| `POST /api/analyze` with `file`, optional `sample_rate` and `dtype` | The full analysis as JSON, with standalone reports in `reports.html` and `reports.md` |
| `GET /api/samples` | The six demo captures |
| `POST /api/samples/{filename}/analyze` | The analysis of a demo capture |
| `GET /api/model` | The classifier's test results |

There is no sign-in and no rate limit. Run it on a trusted network. The server keeps no recordings or results.

## Train and test

```bash
.venv/bin/python -m backend.ml.train --frames 60000 --epochs 20 --field 0.5  # the shipped model, 92 minutes on 4 CPU cores
.venv/bin/python -m backend.data.rf_generator # rewrites demo_captures/
.venv/bin/python -m pytest                    # every check compares with the value the signal was made with
.venv/bin/python -m tests.benchmark           # random captures through the whole pipeline
.venv/bin/python -m tests.real_recordings --all  # downloads about 80 MB of real recordings and scores them
```

`--field` is the share of training frames made to resemble off-air recordings. A new model replaces `models/amc_best.pt` only if it scores higher on synthetic and realistic frames together; otherwise it is left in `models/candidate/`, and `--replace` installs it anyway. Training fails if accuracy at 10 dB SNR and above is under 85%.

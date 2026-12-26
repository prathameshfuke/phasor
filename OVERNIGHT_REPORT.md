# Overnight report

All five stages work end to end, from an uploaded recording to an exported report, on one port. The classifier passes its quality gate. Every automated check is green on GitHub Actions.

Start it with `bash setup.sh`, then `.venv/bin/python -m backend.main`, and open port 8000. I ran exactly that in a codespace and opened the forwarded port in a browser.

## Results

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

F1 score for each class on single frames, over the full SNR range:

<!-- f1 -->
| BPSK | QPSK | 8PSK | 16QAM | 64QAM | PAM4 | GFSK | AM-DSB | WBFM | OFDM |
|---|---|---|---|---|---|---|---|---|---|
| 0.87 | 0.66 | 0.71 | 0.60 | 0.60 | 0.88 | 0.88 | 0.99 | 0.93 | 0.92 |
<!-- /f1 -->

The low scores come almost entirely from two pairs that look alike in one short frame: QPSK with 8PSK, and 16QAM with 64QAM. At 10 dB and above it is mostly the second pair: about one frame in five is read as the other. One QPSK frame in eleven is still read as 8PSK.

## Real recordings

I tried it on 28 off-air recordings published by others: FM radio, GSM, LTE, satellites and wireless sensors.

| Recordings | Modulation correct | Symbol rate within 0.5% |
|---|---|---|
| **10 set aside before tuning, scored once** | **9 of 10** | **0 of 6** |
| 18 used for tuning, now | 15 of 18 | 8 of 13 |
| The same 18, before tuning | 7 of 18 | 2 of 13 |

The modulation gain holds on recordings the code had never seen. The symbol-rate gain does not. Over both lists the rate is right for 7 of 9 BPSK satellite signals and 1 of 10 FSK signals. I have not tuned anything since scoring the ten.

Real signals needed changes in both halves. The signal code now measures noise between bursts, handles several bursts, and averages symbol-rate lines over them. The network was retrained with half its frames made to resemble off-air recordings.

## Training

Three runs, same synthetic test:

| Run | Time in the codespace | 10 dB and above | -10 to 20 dB | Whole captures |
|---|---|---|---|---|
| CPU default: 12,000 frames, 15 epochs | 14 minutes | 86.5% | 75.6% | 235 of 240 |
| 40,000 frames, 25 epochs | 73 minutes | 95.2% | 82.0% | 235 of 240 |
| **Shipped**: 60,000 frames, half realistic, 20 epochs | 92 minutes | 94.4% | 80.5% | 240 of 240 |

The shipped model gives up about one point on single synthetic frames. In return, with the same signal code, it names 15 of the 18 tuning recordings where the second model names 9, and 92.9% of realistic frames at 10 dB and above against 73.1%.

The CPU default passes the 85% gate inside your 15-minute limit, but only just. A repeat on GitHub Actions scored 85.9% and took about 18 minutes there. The longer second run does not improve the whole-capture count, because averaging many frames already hid most of the frame errors. It does help on short captures. I measured this for the first two models only:

| Capture length | First model, 0 / 5 / 10 / 20 dB | Second model, 0 / 5 / 10 / 20 dB |
|---|---|---|
| 2,048 samples | 73 / 72 / 73 / 83% | 75 / 90 / 87 / 93% |
| 4,096 samples | 68 / 73 / 78 / 87% | 78 / 92 / 88 / 92% |
| 8,192 samples | 87 / 88 / 88 / 98% | 92 / 98 / 100 / 100% |

Retraining no longer overwrites a better model. A new one is installed only if it scores higher on synthetic and realistic frames together, or with `--replace`.

## What was checked

| Check | Where | Result |
|---|---|---|
| 120 signal-processing tests against known synthetic values | GitHub Actions | Pass |
| 20 API tests: six demo captures against their ground truth, decoded bits, reports, bad uploads, the quality gate | GitHub Actions | Pass |
| The interface in Chromium: all demos, upload, export, a broken file, phone, tablet and wide screens, no request to another host | GitHub Actions | Pass |
| 240 random captures through the whole pipeline | GitHub Actions | See above |
| `setup.sh`, the server and the forwarded port | Codespace | Pass |
| A brand-new codespace built from the repository, with nothing done by hand | Codespace | Builds, tests pass, page served |

The six demo captures are all named correctly, and their planted faults are found with no extras.

## What went wrong, and the fixes

- **Four signal-processing tests failed at first.** An AM audio edge was read as a symbol rate, OFDM block timing was read as a symbol rate, a weak AM signal gave a meaningless SNR, and narrow GFSK fell outside the symbol-rate search. All four were fixed at the source.
- **Training was too slow for the 15-minute limit.** A stride of 2 in the first layer roughly halved the time. The slower version scored 88.2% where this one scored 86.5% at the same settings.
- **SNR of the jammed OFDM demo reads 18.1 dB instead of 20.** Unfiltered OFDM has spectral skirts near -23 dB even without noise, and a blind estimate counts them as noise. I measured this, widened that one test's tolerance to 2.5 dB, and listed the limit in the README.
- **The codespace's own PyTorch clashed with ours.** `setup.sh` now uses a separate `.venv`.

## Decisions I made for you

- The product is named **Phasor**, after the rotating I/Q vector it analyses. The repository is `prathameshfuke/phasor` and is **public**.
- SNR means signal power over noise power in the whole sampled bandwidth. The quality gate uses that definition.
- Raw I/Q files carry no sample rate. The interface asks for it and otherwise assumes 1 MHz, with a warning.
- Sound and picture in the film are generated by code in `film/`. All signals and figures in it come from the demo captures.

## Limits

- **Symbol rates of real FSK signals are usually wrong.** This is the first thing to improve, and it needs new recordings to test on: the ten set aside have now been used.
- LTE subcarrier spacing reads 45.7 kHz instead of 15 kHz on two of seven recordings, and is missing on two.
- **Error correction and interleaving are not analysed.** There is a hook for them, `BITSTREAM_ANALYZERS`, and the interface says they are not analysed.
- Bits are recovered for BPSK, QPSK and GFSK only, and keep a phase ambiguity.
- A modulation outside the ten classes is still labelled as one of them.
- There is no sign-in. Keep the port private.
- I could measure the film's loudness and look at its frames, but not listen to it.

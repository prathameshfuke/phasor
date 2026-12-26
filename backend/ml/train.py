"""Train the classifier in models/candidate/, then move it to models/ if it beats the one there.

    python -m backend.ml.train [--frames N] [--epochs N] [--replace]

Exits with status 1 when test accuracy at SNR >= 10 dB misses the 85% gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from backend.data.rf_generator import CLASSES, make_dataset

from .inference import MODEL_PATH
from .model import AMCNet, features

GATE_SNR_DB, GATE_ACCURACY = 10, 0.85
CANDIDATE = MODEL_PATH.parent / "candidate"


def augment(x: Tensor) -> Tensor:
    """Changes that never alter the class: carrier phase, spectral mirror, time reversal."""
    b = len(x)
    x = x * torch.exp(2j * torch.pi * torch.rand(b, 1, device=x.device))
    x = torch.where(torch.rand(b, 1, device=x.device) < 0.5, x.conj().resolve_conj(), x)
    return torch.where(torch.rand(b, 1, device=x.device) < 0.5, x.flip(1), x)


@torch.no_grad()
def predict(net: nn.Module, x: Tensor, device: torch.device) -> Tensor:
    net.eval()
    return torch.cat([net(features(b.to(device))).cpu() for b in x.split(512)])


def evaluate(logits: Tensor, y: np.ndarray, snr: np.ndarray) -> dict:
    pred = logits.argmax(1).numpy()
    k = len(CLASSES)
    confusion = np.zeros((k, k), int)
    np.add.at(confusion, (y, pred), 1)
    high = snr >= GATE_SNR_DB
    high_confusion = np.zeros((k, k), int)
    np.add.at(high_confusion, (y[high], pred[high]), 1)
    tp = np.diag(confusion)
    f1 = 2 * tp / np.maximum(confusion.sum(0) + confusion.sum(1), 1)
    curve = []
    for lo in range(-10, 20, 2):
        m = (snr >= lo) & (snr < lo + 2)
        curve.append({"snr_db": lo + 1, "accuracy": float((pred[m] == y[m]).mean()), "frames": int(m.sum())})
    accuracy = float((pred[high] == y[high]).mean())
    return {"overall_accuracy": float((pred == y).mean()), "accuracy_vs_snr": curve,
            "per_class_f1": dict(zip(CLASSES, f1.round(4).tolist())), "classes": list(CLASSES),
            "confusion_matrix": confusion.tolist(), "confusion_matrix_snr_ge_10db": high_confusion.tolist(),
            "gate": {"snr_db_min": GATE_SNR_DB, "required": GATE_ACCURACY, "accuracy": accuracy,
                     "passed": accuracy >= GATE_ACCURACY}}


def score(metrics: dict) -> float:
    """What decides whether a new model is installed: half synthetic test, half frames made to resemble off-air recordings."""
    return (metrics["overall_accuracy"] + metrics["field_accuracy_snr_ge_10db"]) / 2


def main() -> int:
    cuda = torch.cuda.is_available()
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40_000 if cuda else 12_000)
    ap.add_argument("--epochs", type=int, default=25 if cuda else 15)
    ap.add_argument("--field", type=float, default=0, help="share of training frames made to resemble off-air recordings")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--replace", action="store_true", help="install the new model even if the current one scores higher")
    args = ap.parse_args()
    device = torch.device("cuda" if cuda else "cpu")
    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 1)

    start = time.time()
    # Separate seeds: validation picks the checkpoint, test is only used for the reported numbers.
    x, y, _ = make_dataset(args.frames, seed=100, field=args.field)
    xv, yv, _ = make_dataset(2_000 if not args.field else 4_000, seed=200, field=args.field)
    xt, yt, st = make_dataset(6_000, seed=300)
    xf, yf, sf = make_dataset(3_000, seed=400, field=1)
    print(f"generated {len(x) + len(xv) + len(xt) + len(xf):,} frames in {time.time() - start:.0f}s on {device}", flush=True)

    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), args.batch, shuffle=True,
                        drop_last=True, num_workers=2, persistent_workers=True, pin_memory=cuda)
    net = AMCNet(len(CLASSES)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(loader))
    loss_fn, best, history = nn.CrossEntropyLoss(), 0.0, []
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    checkpoint = CANDIDATE / MODEL_PATH.name
    for epoch in range(1, args.epochs + 1):
        net.train()
        total, t0 = 0.0, time.time()
        for bx, by in loader:
            loss = loss_fn(net(features(augment(bx.to(device)))), by.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        val = float((predict(net, torch.from_numpy(xv), device).argmax(1).numpy() == yv).mean())
        history.append({"epoch": epoch, "loss": total / len(loader), "val_accuracy": val})
        print(f"epoch {epoch:2d}  loss {total / len(loader):.3f}  val {val:.3f}  {time.time() - t0:.0f}s", flush=True)
        if val > best:
            best = val
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "classes": list(CLASSES)}, checkpoint)

    net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    metrics = evaluate(predict(net, torch.from_numpy(xt), device), yt, st) | {
        "snr_definition": "signal power / noise power over the full sampled bandwidth",
        "field_accuracy_snr_ge_10db": float((predict(net, torch.from_numpy(xf), device).argmax(1).numpy() == yf)[sf >= GATE_SNR_DB].mean()),
        "train_frames": len(x), "field_share": args.field, "test_frames": len(xt), "epochs": args.epochs, "device": str(device),
        "parameters": sum(p.numel() for p in net.parameters()), "seconds": round(time.time() - start), "history": history}
    (CANDIDATE / "metrics.json").write_text(json.dumps(metrics, indent=1))
    g = metrics["gate"]
    print(f"test accuracy {metrics['overall_accuracy']:.3f}; at SNR >= {GATE_SNR_DB} dB {g['accuracy']:.3f} "
          f"({'PASS' if g['passed'] else 'FAIL'}, gate {GATE_ACCURACY})", flush=True)
    print("F1", metrics["per_class_f1"], flush=True)
    print(f"field frames at SNR >= {GATE_SNR_DB} dB {metrics['field_accuracy_snr_ge_10db']:.3f}", flush=True)
    installed = MODEL_PATH.parent / "metrics.json"
    current = score(json.loads(installed.read_text())) if installed.exists() and MODEL_PATH.exists() else 0.0
    if args.replace or score(metrics) > current:  # same test frames, so the two are comparable
        checkpoint.replace(MODEL_PATH)
        (CANDIDATE / "metrics.json").replace(installed)
        print(f"installed as {MODEL_PATH}", flush=True)
    else:
        print(f"kept the current model, which scores {current:.3f} against {score(metrics):.3f}; the new one is in {CANDIDATE} (--replace installs it)", flush=True)
    return 0 if g["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Make the demo CNN robust to real microphones (room echo, background noise, cheap mics).

The research CNN was trained on clean studio clips. Through a laptop mic its answers collapse:
reverb pushes them to 'disgust', noise to 'sad'/'fear'. This fine-tunes the exported CNN on
train-actor clips passed through a random microphone simulator, with early stopping on
validation actors (clean + simulated mic). Test actors are only used for the final report.
Inputs go through demo.features.prepare, exactly like the live demo.

Only the demo model changes; the research results (RESULTS.md) are untouched.

Usage:  python -m resona.robust_demo DIR_WITH_CREMA_D_WAVS [demo/model]
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

from demo.features import SR, prepare
from . import config as C
from .data import split_actors
from .export import max_onnx_diff, to_onnx
from .models import CNN
from .train import metrics, predict_proba, train_model

CODES = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
N_AUG = 2  # simulated-mic copies per training clip (plus the clean clip)


def coloured_noise(n, rng):
    """White, pink or brown noise (spectrum ~ 1/f^beta), unit RMS."""
    beta = rng.choice([0.0, 1.0, 2.0])
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.maximum(f, 20) ** (beta / 2)
    x = np.fft.irfft(spec, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def simulate_mic(y, rng):
    """Random laptop/phone recording: pauses, cheap-mic band limits, room echo, noise, level."""
    y = np.concatenate([np.zeros(int(rng.uniform(0, 0.8) * SR)), y, np.zeros(int(rng.uniform(0, 0.8) * SR))])
    lo, hi = rng.uniform(60, 300), rng.uniform(3500, 7600)
    y = sosfilt(butter(int(rng.integers(1, 5)), [lo, hi], "bandpass", fs=SR, output="sos"), y)
    if rng.random() < 0.8:  # room impulse response: direct sound + exponentially decaying tail
        rt60 = rng.uniform(0.15, 0.9)
        t = np.arange(int(rt60 * SR)) / SR
        ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
        ir *= rng.uniform(0.1, 1.0) / np.sqrt(np.sum(ir ** 2))  # direct-to-reverberant ratio
        ir[0] = 1.0
        y = fftconvolve(y, ir)[:len(y)]
    rms = np.sqrt(np.mean(y ** 2)) + 1e-12
    if rng.random() < 0.85:
        y = y + coloured_noise(len(y), rng) * rms / 10 ** (rng.uniform(5, 35) / 20)  # SNR 5-35 dB
    return (y / rms * 10 ** (rng.uniform(-40, -15) / 20)).astype(np.float32)


def read(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def featurise(files, stats, mel_fb, n_aug, seed, clean=True):
    """Clips -> (X, y). Each clip contributes all of its kept windows."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for f in files:
        audio, label = read(f), CODES[f.name.split("_")[2]]
        versions = ([audio] if clean else []) + [simulate_mic(audio, rng) for _ in range(n_aug)]
        for v in versions:
            x = prepare(v, mel_fb, stats)
            if x is not None:
                X.append(x)
                y += [label] * len(x)
    return np.concatenate(X), np.array(y)


def main(wav_dir, out_dir="demo/model"):
    out = Path(out_dir)
    stats, mel_fb = np.load(out / "norm_stats.npy"), np.load(out / "mel_fb.npy")
    split = split_actors(range(1001, 1092))  # all 91 CREMA-D actors -> same 64/13/14 split as training
    files = sorted(Path(wav_dir).glob("*.wav"))
    by = {k: [f for f in files if int(f.name[:4]) in set(v)] for k, v in split.items()}
    C.log(f"clips: train {len(by['train'])}, val {len(by['val'])}, test {len(by['test'])}")

    Xtr, ytr = featurise(by["train"], stats, mel_fb, N_AUG, seed=1)
    Xva, yva = featurise(by["val"], stats, mel_fb, 1, seed=2)  # clean + one mic copy
    sets = {name: featurise(by["test"], stats, mel_fb, n, seed=3, clean=c)
            for name, n, c in (("test clean", 0, True), ("test mic", 1, False))}
    C.log(f"windows: train {len(ytr)}, val {len(yva)}")

    model = CNN()
    model.load_state_dict(torch.load(out / "resona_cnn.pt", map_location="cpu"))

    def report(tag):
        r = {k: metrics(y, predict_proba(model, X).argmax(1))["uar"] for k, (X, y) in sets.items()}
        C.log(f"{tag}: " + ", ".join(f"{k} UAR {v:.3f}" for k, v in r.items()))
        return r

    before = report("before")
    model, hist = train_model(model, Xtr, ytr, Xva, yva, aug=True, epochs=12, patience=4, verbose=True)
    model.cpu().eval()
    after = report("after")

    torch.save(model.state_dict(), out / "resona_cnn.pt")
    to_onnx(model, out / "resona_cnn.onnx")
    diff = max_onnx_diff(model, out / "resona_cnn.onnx")
    assert diff < 1e-4, f"ONNX output differs from PyTorch by {diff}"
    info = json.loads((out / "labels.json").read_text())
    info["robust_finetune"] = {"val_uar": max(h["val_uar"] for h in hist), "before": before, "after": after,
                               "onnx_max_abs_diff": diff}
    (out / "labels.json").write_text(json.dumps(info, indent=1))
    C.log(f"saved robust model to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])

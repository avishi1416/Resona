"""Stage 5: quality control of GAN samples with classifier-confidence filtering.

For each data fraction:
  1. train a "filter" CNN on that fraction's REAL training data only,
  2. generate N synthetic samples per emotion (N = 50% of the real count of that emotion),
  3. keep a sample only if the filter CNN gives its intended emotion probability >= threshold.
The threshold (0.6 / 0.7 / 0.8) is chosen once, on the VALIDATION set, with a quick CNN run at
25% data. Test and RAVDESS are never used here.

Outputs: <DATA>/gan_f25_all.npz, gan_f25_filtered.npz, ... and results/filter_stats.json
"""
import json

import numpy as np

from . import config as C
from . import data
from .gan import generate, load_generator, tag
from .models import CNN, build_model
from .train import evaluate, fraction_indices, predict_proba, train_model

STATS = C.RESULTS / "filter_stats.json"


def synth_labels(y_real):
    """Labels for the synthetic set: 50% of the real count of each emotion."""
    counts = np.bincount(y_real, minlength=C.N_CLASSES)
    return np.repeat(np.arange(C.N_CLASSES), np.round(C.SYNTH_RATIO * counts).astype(int))


def prepare_fraction(frac):
    """Filter CNN + synthetic samples + their filter confidences for one fraction (cached)."""
    path = C.DATA / f"gan_{tag(frac)}_all.npz"
    if path.exists():
        z = np.load(path)
        return z["X"], z["y"], z["conf"]
    Xtr, ytr, _ = data.load("train")
    Xva, yva, _ = data.load("val")
    idx = fraction_indices(ytr, frac)
    C.log(f"filter CNN {tag(frac)}: training on {len(idx)} real samples")
    filt, _ = train_model(build_model("cnn"), Xtr[idx], ytr[idx], Xva, yva, aug=True, seed=0)
    G, minmax = load_generator(frac)
    y_syn = synth_labels(ytr[idx])
    X_syn = generate(G, y_syn, minmax, seed=1000 + int(round(frac * 100)))
    conf = predict_proba(filt, X_syn)[np.arange(len(y_syn)), y_syn]  # P(intended emotion)
    np.savez(path, X=X_syn, y=y_syn, conf=conf)
    return X_syn, y_syn, conf


def choose_threshold():
    """Pick the threshold with the best validation UAR (CNN, 25% data, 1 seed, short run)."""
    Xtr, ytr, _ = data.load("train")
    Xva, yva, _ = data.load("val")
    idx = fraction_indices(ytr, 0.25)
    X_syn, y_syn, conf = prepare_fraction(0.25)
    scores = {}
    for thr in C.THRESHOLDS:
        keep = conf >= thr
        X = np.concatenate([Xtr[idx], X_syn[keep]])
        y = np.concatenate([ytr[idx], y_syn[keep]])
        model, _ = train_model(build_model("cnn"), X, y, Xva, yva, aug=True, seed=0,
                               epochs=C.THRESHOLD_EPOCHS)
        scores[thr] = evaluate(model, Xva, yva)["uar"]
        C.log(f"threshold {thr}: kept {keep.sum()}/{len(keep)}, validation UAR {scores[thr]:.3f}")
    best = max(C.THRESHOLDS, key=lambda t: scores[t])  # ties -> the lower threshold
    return best, scores


def real_vs_fake_accuracy(X_real, X_fake, seed=0):
    """Train a small CNN to tell real from synthetic; report accuracy on held-out samples.

    ~50% means the fakes are hard to tell apart; ~100% means they are easy to spot.
    """
    n = min(len(X_real), len(X_fake))
    rng = np.random.default_rng(seed)
    X = np.concatenate([X_real[rng.permutation(len(X_real))[:n]], X_fake[rng.permutation(len(X_fake))[:n]]])
    y = np.concatenate([np.zeros(n, np.int64), np.ones(n, np.int64)])
    order = rng.permutation(len(y))
    a, b = int(0.7 * len(y)), int(0.85 * len(y))
    tr, va, te = order[:a], order[a:b], order[b:]  # 70% train / 15% early stopping / 15% report
    model, _ = train_model(CNN(n_classes=2), X[tr], y[tr], X[va], y[va],
                           seed=seed, epochs=min(C.EPOCHS, 10), n_classes=2)
    return float((predict_proba(model, X[te]).argmax(1) == y[te]).mean())


def run_filtering():
    stats = json.loads(STATS.read_text()) if STATS.exists() else {}
    if "threshold" not in stats:
        thr, scores = choose_threshold()
        stats = {"threshold": thr, "threshold_val_uar": {str(k): v for k, v in scores.items()},
                 "fractions": {}}
    thr = stats["threshold"]
    C.log(f"using confidence threshold {thr}")
    Xtr, ytr, _ = data.load("train")
    for frac in C.FRACTIONS:
        t = tag(frac)
        X_syn, y_syn, conf = prepare_fraction(frac)
        keep = conf >= thr
        np.savez(C.DATA / f"gan_{t}_filtered.npz", X=X_syn[keep], y=y_syn[keep])
        if t in stats["fractions"]:
            continue
        idx = fraction_indices(ytr, frac)
        share = {C.EMOTIONS[c]: float(keep[y_syn == c].mean()) if (y_syn == c).any() else 0.0
                 for c in range(C.N_CLASSES)}
        stats["fractions"][t] = {
            "n_real": int(len(idx)), "n_generated": int(len(y_syn)), "n_kept": int(keep.sum()),
            "kept_share": share,
            "real_vs_fake_acc": real_vs_fake_accuracy(Xtr[idx], X_syn),
        }
        C.log(f"{t}: kept {keep.sum()}/{len(keep)} synthetic samples, "
              f"real-vs-fake accuracy {stats['fractions'][t]['real_vs_fake_acc']:.3f}")
        STATS.write_text(json.dumps(stats, indent=1))
    STATS.write_text(json.dumps(stats, indent=1))
    return stats


def load_synthetic(frac, kind):
    """kind = 'all' or 'filtered' -> (X, y) synthetic training set for that fraction."""
    z = np.load(C.DATA / f"gan_{tag(frac)}_{kind}.npz")
    return z["X"], z["y"]

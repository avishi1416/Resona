"""Stage 2: the shared training / evaluation loop used by every experiment.

AdamW (lr 1e-3, wd 1e-4), cosine schedule, batch 32, up to 40 epochs, early stopping on
validation UAR (patience 8), class-weighted cross-entropy. Whole datasets live on the device
as tensors (they are small), which is much faster than a DataLoader.
"""
import copy
import random
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from . import config as C
from .augment import augment


def set_seed(seed):
    """Fix every random number generator we use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fraction_indices(y, frac, seed=C.FRACTION_SEED):
    """Indices of a class-stratified subset (e.g. 25%) of the training set.

    Deterministic: the same fraction always gives the same subset, for every model/GAN/filter.
    """
    if frac >= 1.0:
        return np.arange(len(y))
    keep = []
    for c in range(C.N_CLASSES):
        idx = np.flatnonzero(y == c)
        rng = np.random.default_rng(seed + c)
        keep.append(rng.permutation(idx)[:max(1, round(frac * len(idx)))])
    return np.sort(np.concatenate(keep))


def metrics(y_true, y_pred):
    """UAR (main metric), weighted accuracy, macro F1, per-emotion recall, confusion matrix."""
    labels = list(range(C.N_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    recall = np.where(support > 0, cm.diagonal() / np.maximum(support, 1), np.nan)
    return {
        "uar": float(np.nanmean(recall)),           # unweighted average recall
        "wa": float((y_true == y_pred).mean()),     # weighted accuracy = plain accuracy
        "f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": recall.tolist(),
        "cm": cm.tolist(),
    }


@torch.no_grad()
def predict_proba(model, X, batch=256):
    """Softmax probabilities for a numpy array X (N, 1, 64, 128)."""
    dev = next(model.parameters()).device
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch]).to(dev)), 1).cpu()
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def evaluate(model, X, y):
    return metrics(y, predict_proba(model, X).argmax(1))


def train_model(model, Xtr, ytr, Xva, yva, aug=False, seed=0, epochs=None, patience=None,
                verbose=False, n_classes=C.N_CLASSES):
    """Train with early stopping on validation UAR. Returns (best model, history list)."""
    epochs = epochs or C.EPOCHS
    patience = patience or C.PATIENCE
    set_seed(seed)
    dev = get_device()
    model.to(dev)
    Xt = torch.from_numpy(Xtr).to(dev)
    yt = torch.from_numpy(ytr).long().to(dev)

    counts = np.bincount(ytr, minlength=n_classes)
    weights = len(ytr) / (n_classes * np.maximum(counts, 1))  # rarer class -> larger weight
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)

    best_uar, best_state, bad, history = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(dev)
        total = 0.0
        for i in range(0, len(perm), C.BATCH):
            b = perm[i:i + C.BATCH]
            if len(b) < 2:  # BatchNorm cannot train on a single sample
                continue
            xb = augment(Xt[b]) if aug else Xt[b]
            loss = loss_fn(model(xb), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()

        val_uar = evaluate(model, Xva, yva)["uar"]
        history.append({"epoch": ep, "loss": total / len(Xt), "val_uar": val_uar})
        if verbose:
            C.log(f"  epoch {ep:2d} loss {total / len(Xt):.3f} val UAR {val_uar:.3f} ({time.time() - t0:.1f}s)")
        if val_uar > best_uar:
            best_uar, best_state, bad = val_uar, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, history

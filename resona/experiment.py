"""Stage 3 baseline (Table 1) and Stage 6 main experiment grid.

Every run trains one model, picks the best epoch on validation UAR, then evaluates on the
CREMA-D test actors and on RAVDESS (cross-corpus). One row per run goes into a CSV, so an
interrupted Kaggle session can resume and skip finished runs.
"""
import csv
import json
import time

import numpy as np
import torch

from . import config as C
from . import data
from .models import build_model, count_params
from .train import evaluate, fraction_indices, train_model

BASELINE_CSV = C.RESULTS / "baseline.csv"
RUNS_CSV = C.RESULTS / "runs.csv"
# (model, augmentation) pairs for Table 1, all at 100% data, seed 0
BASELINE_CONFIGS = [("mlp", True), ("cnn", False), ("cnn", True), ("crnn_lstm", True),
                    ("crnn_gru", True), ("transformer", True)]

_cache = {}


def splits():
    """Load train/val/test/ravdess once per process."""
    if not _cache:
        for name in ("train", "val", "test", "ravdess"):
            X, y, _ = data.load(name)
            _cache[name] = (X, y)
    return _cache


def run_id(model, frac, cond, seed):
    return f"{model}_f{int(round(frac * 100))}_{cond}_s{seed}"


def done_ids(path):
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def append_row(path, row):
    """Append one result row (write the header the first time). Flushed immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(rid, model_name, Xtr, ytr, aug, seed, extra=None, epochs=None):
    """Train + evaluate one configuration. extra = optional (X_syn, y_syn) added to training."""
    S = splits()
    if extra is not None:
        Xtr, ytr = np.concatenate([Xtr, extra[0]]), np.concatenate([ytr, extra[1]])
    t0 = time.time()
    model = build_model(model_name)
    model, hist = train_model(model, Xtr, ytr, *S["val"], aug=aug, seed=seed, epochs=epochs)
    val, test, rav = (evaluate(model, *S[k]) for k in ("val", "test", "ravdess"))

    (C.CKPT / "runs").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "histories").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), C.CKPT / "runs" / f"{rid}.pt")
    (C.RESULTS / "histories" / f"{rid}.json").write_text(json.dumps(hist))

    row = {"run_id": rid, "model": model_name, "n_train": len(ytr), "epochs": len(hist),
           "seconds": round(time.time() - t0, 1), "val_uar": val["uar"]}
    for prefix, m in (("test", test), ("rav", rav)):
        row.update({f"{prefix}_uar": m["uar"], f"{prefix}_wa": m["wa"], f"{prefix}_f1": m["f1"],
                    f"{prefix}_recall": json.dumps(m["recall"]), f"{prefix}_cm": json.dumps(m["cm"])})
    C.log(f"{rid}: val UAR {val['uar']:.3f} | test UAR {test['uar']:.3f} | "
          f"RAVDESS UAR {rav['uar']:.3f} | {len(hist)} epochs, {row['seconds']}s")
    return row


def run_baseline():
    """Table 1: every model at 100% data, 1 seed. Then pick the top 2 models by validation UAR."""
    Xtr, ytr = splits()["train"]
    done = done_ids(BASELINE_CSV)
    for name, aug in BASELINE_CONFIGS:
        cond = "aug" if aug else "none"
        rid = run_id(name, 1.0, cond, 0)
        if rid in done:
            continue
        C.log(f"baseline {rid} ({count_params(build_model(name)):,} parameters)")
        row = run_one(rid, name, Xtr, ytr, aug, seed=0)
        append_row(BASELINE_CSV, {"model": name, "condition": cond, **row})
    return select_top2()


def select_top2():
    """Top 2 distinct model types by validation UAR (augmented runs) -> results/selection.json."""
    with open(BASELINE_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["condition"] == "aug"]
    rows.sort(key=lambda r: float(r["val_uar"]), reverse=True)
    top2 = [r["model"] for r in rows][:2]
    (C.RESULTS / "selection.json").write_text(json.dumps({"top2": top2}, indent=1))
    C.log(f"top-2 models by validation UAR: {top2}")
    return top2

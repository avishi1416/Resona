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


# ---------------------------------------------------------------- Stage 6: main grid

def run_grid(deadline=None):
    """top-2 models x fractions x conditions x seeds. Resumable; stops before the time budget.

    Seeds are the OUTER loop, so if time runs out we still have every configuration for the
    earlier seeds. Returns True if the grid is complete.
    """
    from .filter_gan import load_synthetic
    top2 = json.loads((C.RESULTS / "selection.json").read_text())["top2"]
    deadline = deadline or C.START_TIME + C.TIME_BUDGET_H * 3600
    Xtr, ytr = splits()["train"]
    done = done_ids(RUNS_CSV)
    longest = 0.0
    for seed in C.SEEDS:
        for frac in C.FRACTIONS:
            idx = fraction_indices(ytr, frac)
            synthetic = {"aug+gan_all": load_synthetic(frac, "all"),
                         "aug+gan_filtered": load_synthetic(frac, "filtered")}
            for model in top2:
                for cond in C.CONDITIONS:
                    rid = run_id(model, frac, cond, seed)
                    if rid in done:
                        continue
                    if time.time() + 1.5 * longest > deadline:
                        C.log(f"time budget reached, stopping before {rid} (re-run to resume)")
                        return False
                    t0 = time.time()
                    row = run_one(rid, model, Xtr[idx], ytr[idx], aug=cond != "none", seed=seed,
                                  extra=synthetic.get(cond))
                    append_row(RUNS_CSV, {"model": model, "fraction": frac, "condition": cond,
                                          "seed": seed, **row})
                    longest = max(longest, time.time() - t0)
    return True


# ---------------------------------------------------------------- Stage 6: tables

HIGH_ENERGY = [0, 3, 2]  # anger, happy, fear
LOW_ENERGY = [5, 4]      # sad, neutral


def load_runs():
    import pandas as pd
    return pd.read_csv(RUNS_CSV)


def md_table(df):
    """Tiny DataFrame -> markdown table (avoids the optional 'tabulate' dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def table2(runs):
    """UAR mean ± std (over seeds, in %) per model / fraction / condition, test and RAVDESS."""
    g = runs.groupby(["model", "fraction", "condition"], sort=False)
    out = g.agg(test_mean=("test_uar", "mean"), test_std=("test_uar", "std"),
                rav_mean=("rav_uar", "mean"), rav_std=("rav_uar", "std"),
                seeds=("seed", "count")).reset_index().fillna(0.0)
    order = {c: i for i, c in enumerate(C.CONDITIONS)}
    out = out.sort_values(["model", "fraction", "condition"],
                          key=lambda s: s.map(order) if s.name == "condition" else s)
    fmt = lambda m, s: f"{100 * m:.1f} ± {100 * s:.1f}"
    return out.assign(**{"CREMA-D test UAR": [fmt(m, s) for m, s in zip(out.test_mean, out.test_std)],
                         "RAVDESS UAR": [fmt(m, s) for m, s in zip(out.rav_mean, out.rav_std)]})


def table3(runs, model, frac=0.25):
    """Per-emotion recall (%), aug vs aug+gan_filtered, averaged over seeds, and the change."""
    import pandas as pd
    rows = []
    for split in ("test", "rav"):
        rec = {}
        for cond in ("aug", "aug+gan_filtered"):
            sel = runs[(runs.model == model) & (runs.fraction == frac) & (runs.condition == cond)]
            rec[cond] = np.nanmean(np.array([json.loads(r) for r in sel[f"{split}_recall"]], float), axis=0) \
                if len(sel) else np.full(C.N_CLASSES, np.nan)
        for c, emo in enumerate(C.EMOTIONS):
            a, f = 100 * rec["aug"][c], 100 * rec["aug+gan_filtered"][c]
            rows.append({"set": "CREMA-D test" if split == "test" else "RAVDESS", "emotion": emo,
                         "aug": f"{a:.1f}", "aug+gan_filtered": f"{f:.1f}", "change": f"{f - a:+.1f}"})
    return pd.DataFrame(rows)


def energy_confusion(runs, model):
    """RAVDESS errors summed over seeds: confusions inside the same energy group vs across groups."""
    import pandas as pd
    rows = []
    for (frac, cond), sel in runs[runs.model == model].groupby(["fraction", "condition"], sort=False):
        cm = sum(np.array(json.loads(s)) for s in sel["rav_cm"])
        same = sum(cm[i, j] for grp in (HIGH_ENERGY, LOW_ENERGY) for i in grp for j in grp if i != j)
        cross = sum(cm[i, j] for i in HIGH_ENERGY for j in LOW_ENERGY) + \
            sum(cm[i, j] for i in LOW_ENERGY for j in HIGH_ENERGY)
        rows.append({"fraction": frac, "condition": cond, "same-energy errors": int(same),
                     "cross-energy errors": int(cross), "all errors": int(cm.sum() - np.trace(cm))})
    return pd.DataFrame(rows)


def write_tables():
    """Save Table 2, Table 3 and the energy-confusion table as CSV + markdown in results/."""
    runs = load_runs()
    best = json.loads((C.RESULTS / "selection.json").read_text())["top2"][0]
    t2 = table2(runs)
    tables = {"table2": t2[["model", "fraction", "condition", "seeds", "CREMA-D test UAR", "RAVDESS UAR"]],
              "table3": table3(runs, best), "energy_confusion": energy_confusion(runs, best)}
    for name, df in tables.items():
        df.to_csv(C.RESULTS / f"{name}.csv", index=False)
        (C.RESULTS / f"{name}.md").write_text(md_table(df))
    t2.to_csv(C.RESULTS / "table2_numeric.csv", index=False)
    return tables

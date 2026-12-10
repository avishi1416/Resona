"""Stage 7: figures and RESULTS.md, built from the CSVs written by earlier stages.

Figures (results/figures/): confusion matrices, training curves, GAN grids (from gan.py),
Grad-CAM on the CNN, CRNN attention weights, and a bar chart of Table 2.
"""
import json

import numpy as np
import torch

from . import config as C
from . import experiment
from .gradcam import gradcam
from .models import build_model

# Fixed colour per condition (validated categorical palette, slots 1-4), never re-ordered.
COND_COLORS = {"none": "#257de0", "aug": "#f47230", "aug+gan_all": "#00b894", "aug+gan_filtered": "#f2a600"}
TEXT, MUTED = "#191919", "#666666"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": TEXT})
    return plt


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / name, dpi=130)
    _plt().close(fig)
    return f"results/figures/{name}"


def _load_ckpt(rid, name):
    model = build_model(name)
    model.load_state_dict(torch.load(C.CKPT / "runs" / f"{rid}.pt", map_location="cpu"))
    return model.eval()


def fig_confusion(runs, model):
    """Row-normalised confusion matrices (CREMA-D test, RAVDESS) for the best run of `model`."""
    plt = _plt()
    best = runs[runs.model == model].sort_values("val_uar", ascending=False).iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, title in ((axes[0], "test_cm", "CREMA-D test"), (axes[1], "rav_cm", "RAVDESS")):
        cm = np.array(json.loads(best[key]), float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(C.N_CLASSES):
            for j in range(C.N_CLASSES):
                ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(C.N_CLASSES), C.EMOTIONS, rotation=40)
        ax.set_yticks(range(C.N_CLASSES), C.EMOTIONS)
        ax.set_xlabel("predicted"), ax.set_ylabel("true")
        ax.set_title(f"{title} (recall %)")
    fig.suptitle(f"{best.run_id}", color=MUTED, fontsize=8)
    return _save(fig, "confusion_best.png"), best.run_id


def fig_training_curves():
    """Validation UAR and training loss per epoch for the baseline runs."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (name, aug) in enumerate(experiment.BASELINE_CONFIGS):
        rid = experiment.run_id(name, 1.0, "aug" if aug else "none", 0)
        path = C.RESULTS / "histories" / f"{rid}.json"
        if not path.exists():
            continue
        h = json.loads(path.read_text())
        ep = [r["epoch"] for r in h]
        a.plot(ep, [r["val_uar"] for r in h], lw=2, label=rid.replace("_f100", "").replace("_s0", ""))
        b.plot(ep, [r["loss"] for r in h], lw=2)
    a.set_xlabel("epoch"), a.set_ylabel("validation UAR"), a.set_title("Baseline: validation UAR")
    b.set_xlabel("epoch"), b.set_ylabel("training loss"), b.set_title("Baseline: training loss")
    a.legend(fontsize=7, frameon=False)
    return _save(fig, "training_curves.png")


def fig_table2_bars(t2):
    """Grouped bars: UAR (mean ± std over seeds) per model and fraction, one colour per condition."""
    plt = _plt()
    models = list(dict.fromkeys(t2.model))
    fig, axes = plt.subplots(len(models), 2, figsize=(10, 3.2 * len(models)), squeeze=False)
    width = 0.2
    for r, model in enumerate(models):
        for c, (col, title) in enumerate((("test", "CREMA-D test"), ("rav", "RAVDESS"))):
            ax = axes[r, c]
            sub = t2[t2.model == model]
            fracs = sorted(sub.fraction.unique())
            for k, cond in enumerate(C.CONDITIONS):
                s = sub[sub.condition == cond].set_index("fraction").reindex(fracs)
                x = np.arange(len(fracs)) + (k - 1.5) * width
                ax.bar(x, 100 * s[f"{col}_mean"], width - 0.02, yerr=100 * s[f"{col}_std"],
                       color=COND_COLORS[cond], label=cond, capsize=2, error_kw={"lw": 1, "ecolor": MUTED})
            ax.set_xticks(range(len(fracs)), [f"{int(f * 100)}% data" for f in fracs])
            ax.set_ylabel("UAR (%)"), ax.set_title(f"{model}: {title}")
            ax.grid(axis="y", color="#e6e6e6", lw=0.8), ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    return _save(fig, "table2_bars.png")


def _examples(n_per_class=1):
    """First test example of each emotion (normalised log-mels)."""
    X, y = experiment.splits()["test"]
    idx = [np.flatnonzero(y == c)[:n_per_class] for c in range(C.N_CLASSES)]
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def fig_gradcam():
    """Grad-CAM heatmaps of the baseline CNN on one test clip per emotion."""
    plt = _plt()
    model = _load_ckpt(experiment.run_id("cnn", 1.0, "aug", 0), "cnn")
    X, y = _examples()
    cams, pred = gradcam(model, torch.from_numpy(X))
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6))
    for k, ax in enumerate(axes.flat[:len(X)]):
        ax.imshow(X[k, 0], origin="lower", aspect="auto", cmap="gray")
        ax.imshow(cams[k], origin="lower", aspect="auto", cmap="inferno", alpha=0.5)
        ax.set_title(f"true {C.EMOTIONS[y[k]]} / pred {C.EMOTIONS[pred[k]]}", fontsize=8)
        ax.set_xticks([0, 64, 127], ["0 s", "1.5 s", "3 s"]), ax.set_yticks([])
    return _save(fig, "gradcam_examples.png")


def fig_attention():
    """CRNN-LSTM attention weights over time on one test clip per emotion."""
    plt = _plt()
    model = _load_ckpt(experiment.run_id("crnn_lstm", 1.0, "aug", 0), "crnn_lstm")
    X, y = _examples()
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).argmax(1).numpy()
    w = model.attention.last_weights.numpy()
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6))
    for k, ax in enumerate(axes.flat[:len(X)]):
        ax.imshow(X[k, 0], origin="lower", aspect="auto", cmap="gray")
        ax2 = ax.twinx()
        ax2.plot(w[k], color="#f47230", lw=2)
        ax2.set_yticks([])
        ax.set_title(f"true {C.EMOTIONS[y[k]]} / pred {C.EMOTIONS[pred[k]]}", fontsize=8)
        ax.set_xticks([0, 64, 127], ["0 s", "1.5 s", "3 s"]), ax.set_yticks([])
    fig.suptitle("orange line = attention weight per time frame", color=MUTED, fontsize=8)
    return _save(fig, "attention_examples.png")


def write_results_md(path=None):
    """Make every figure and fill RESULTS.md (written next to results/, i.e. <WORK>/RESULTS.md)."""
    import pandas as pd
    path = path or C.WORK / "RESULTS.md"
    tables = experiment.write_tables()
    runs = experiment.load_runs()
    baseline = pd.read_csv(experiment.BASELINE_CSV)
    top2 = json.loads((C.RESULTS / "selection.json").read_text())["top2"]
    fstats = json.loads((C.RESULTS / "filter_stats.json").read_text())
    t2 = pd.read_csv(C.RESULTS / "table2_numeric.csv")

    figs = {"Confusion matrices (best model)": fig_confusion(runs, top2[0])[0],
            "Baseline training curves": fig_training_curves(),
            "Table 2 bar chart": fig_table2_bars(t2),
            "Grad-CAM on the CNN": fig_gradcam(),
            "CRNN attention weights": fig_attention()}
    for frac in C.FRACTIONS:
        figs[f"GAN samples, {int(frac * 100)}% data"] = f"results/figures/gan_samples_f{int(frac * 100)}.png"

    t1 = baseline.assign(**{k: (100 * baseline[k]).round(1) for k in ("val_uar", "test_uar", "rav_uar")})
    t1 = t1[["model", "condition", "val_uar", "test_uar", "rav_uar", "epochs"]]
    keep = pd.DataFrame([{"fraction": t, "threshold": fstats["threshold"], "generated": s["n_generated"],
                          "kept": s["n_kept"], **{e: f"{100 * v:.0f}%" for e, v in s["kept_share"].items()},
                          "real-vs-fake acc": f"{100 * s['real_vs_fake_acc']:.1f}%"}
                         for t, s in fstats["fractions"].items()])
    thr = ", ".join(f"{k}: {100 * v:.1f}" for k, v in fstats["threshold_val_uar"].items())
    complete = len(runs) == len(top2) * len(C.FRACTIONS) * len(C.CONDITIONS) * len(C.SEEDS)

    md = [
        "# Results", "",
        "Filled automatically by `resona/analysis.py` from the Kaggle run. All numbers are UAR in % "
        "(unweighted average recall). Model selection and the filter threshold used the validation "
        "actors only; CREMA-D test actors and RAVDESS were used only for the final numbers.", "",
        f"Grid runs finished: {len(runs)}{'' if complete else ' (incomplete: the time guard stopped the run)'}."
        f"{' FAST_DEBUG run: numbers are meaningless.' if C.FAST_DEBUG else ''}", "",
        "## Table 1 - Baseline (100% data, seed 0)", "", experiment.md_table(t1), "",
        f"Top-2 models by validation UAR (used in Table 2): **{top2[0]}**, **{top2[1]}**.", "",
        "## Confidence filter", "",
        f"Chosen threshold: **{fstats['threshold']}** (validation UAR per threshold, CNN at 25% data: {thr}).", "",
        "Share of GAN samples kept per emotion, and accuracy of a real-vs-synthetic classifier "
        "(50% = synthetic samples are indistinguishable; 100% = trivially spotted):", "",
        experiment.md_table(keep), "",
        "## Table 2 - UAR mean ± std over seeds", "", experiment.md_table(tables["table2"]), "",
        f"## Table 3 - Per-emotion recall, {top2[0]}, 25% data: aug vs aug+gan_filtered", "",
        experiment.md_table(tables["table3"]), "",
        f"## RAVDESS same-energy confusions ({top2[0]}, summed over seeds)", "",
        "High energy = anger, happy, fear; low energy = sad, neutral. Same-energy errors confuse "
        "emotions with similar loudness/arousal; cross-energy errors confuse high with low.", "",
        experiment.md_table(tables["energy_confusion"]), "",
        "## Figures", "",
    ]
    md += [f"### {title}\n\n![{title}]({link})\n" for title, link in figs.items()]
    path.write_text("\n".join(md), encoding="utf-8")
    C.log(f"wrote {path}")
    return path

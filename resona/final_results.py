"""Rebuild results/runs.csv and RESULTS.md from the executed Kaggle notebook's log.

The Kaggle session ended before runs.csv / per-emotion data were saved, but every run printed
"<run_id>: val UAR x | test UAR y | RAVDESS UAR z" (3 decimals). This recovers those numbers.

  python -m resona.final_results path/to/resona.ipynb      (run from the repo root)
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("RESONA_WORK", ".")  # results/ and RESULTS.md go in the repo root

import pandas as pd  # noqa: E402

from . import analysis, config as C, experiment  # noqa: E402

RUN_RE = re.compile(r"\] (\w+?)_f(\d+)_(none|aug|aug\+gan_all|aug\+gan_filtered)_s(\d): val UAR ([\d.]+) "
                    r"\| test UAR ([\d.]+) \| RAVDESS UAR ([\d.]+) \| (\d+) epochs")
THR_RE = re.compile(r"threshold ([\d.]+): kept (\d+)/(\d+), validation UAR ([\d.]+)")
KEPT_RE = re.compile(r"(f\d+): kept (\d+)/(\d+) synthetic samples, real-vs-fake accuracy ([\d.]+)")


def notebook_log(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain", "")
            out.append("".join(t) if isinstance(t, list) else t)
    return "\n".join(out)


def grid_runs(log):
    """The 72 grid runs (lines after the 6 baseline runs), as a runs.csv-style DataFrame."""
    rows = [m.groups() for m in RUN_RE.finditer(log)][len(experiment.BASELINE_CONFIGS):]
    df = pd.DataFrame(rows, columns=["model", "frac", "condition", "seed", "val_uar", "test_uar", "rav_uar", "epochs"])
    df = df.astype({"seed": int, "val_uar": float, "test_uar": float, "rav_uar": float, "epochs": int})
    df.insert(1, "fraction", df.pop("frac").astype(int) / 100)
    df.insert(0, "run_id", [experiment.run_id(m, f, c, s) for m, f, c, s in
                            zip(df.model, df.fraction, df.condition, df.seed)])
    assert len(df) == 72 and df.run_id.is_unique, f"expected 72 unique grid runs, got {len(df)}"
    return df


def hypothesis_table(t2):
    """Filtered minus unfiltered GAN, mean UAR in points, per model and fraction."""
    rows = []
    for (model, frac), g in t2.groupby(["model", "fraction"], sort=False):
        g = g.set_index("condition")
        for col, name in (("test_mean", "CREMA-D test"), ("rav_mean", "RAVDESS")):
            d = 100 * (g.loc["aug+gan_filtered", col] - g.loc["aug+gan_all", col])
            rows.append({"model": model, "fraction": f"{int(frac * 100)}%", "set": name,
                         "filtered − all (points)": f"{d:+.1f}", ">= +1 point?": "yes" if d >= 1 else "no"})
    return pd.DataFrame(rows)


def main(nb_path):
    log = notebook_log(nb_path)
    runs = grid_runs(log)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    runs.to_csv(experiment.RUNS_CSV, index=False)

    top2 = json.loads((C.RESULTS / "selection.json").read_text())["top2"]
    baseline = pd.read_csv(experiment.BASELINE_CSV)
    t2 = experiment.table2(runs)
    t2.to_csv(C.RESULTS / "table2_numeric.csv", index=False)
    t2_show = t2[["model", "fraction", "condition", "seeds", "CREMA-D test UAR", "RAVDESS UAR"]]
    hyp = hypothesis_table(t2)

    thr = [m.groups() for m in THR_RE.finditer(log)]
    kept = [m.groups() for m in KEPT_RE.finditer(log)]
    chosen = max(thr, key=lambda r: (float(r[3]), -float(r[0])))[0] if thr else "?"
    stats = {"threshold": float(chosen), "threshold_val_uar": {t: float(u) for t, _, _, u in thr},
             "fractions": {f: {"n_kept": int(k), "n_generated": int(n), "real_vs_fake_acc": float(a)}
                           for f, k, n, a in kept}}
    (C.RESULTS / "filter_stats.json").write_text(json.dumps(stats, indent=1))

    figs = {"Baseline training curves": analysis.fig_training_curves(),
            "Table 2 bar chart": analysis.fig_table2_bars(t2)}
    figs[f"Confusion matrices ({top2[0]} baseline run)"] = analysis.fig_confusion(baseline, top2[0])[0]

    t1 = baseline.assign(**{k: (100 * baseline[k]).round(1) for k in ("val_uar", "test_uar", "rav_uar")})
    t1 = t1[["model", "condition", "val_uar", "test_uar", "rav_uar", "epochs"]]
    thr_df = pd.DataFrame([{"threshold": t, "kept at 25%": f"{k}/{n}", "validation UAR": f"{100 * float(u):.1f}"}
                           for t, k, n, u in thr])
    kept_df = pd.DataFrame([{"fraction": f, "kept": f"{k}/{n}", "share kept": f"{100 * int(k) / int(n):.1f}%",
                             "real-vs-fake accuracy": f"{100 * float(a):.1f}%"} for f, k, n, a in kept])
    means = runs.groupby("condition")[["test_uar", "rav_uar"]].mean().reindex(C.CONDITIONS)
    mean_df = pd.DataFrame({"condition": means.index, "CREMA-D test": (100 * means.test_uar).round(1),
                            "RAVDESS": (100 * means.rav_uar).round(1)})

    md = [
        "# Results", "",
        "From the Kaggle run (Tesla T4, 6.0 h). All numbers are UAR in % (unweighted average recall). "
        "Model selection and the filter threshold used the validation actors only; the CREMA-D test "
        "actors and RAVDESS were used only for the final numbers.", "",
        "**Data recovery note.** The Kaggle session ended before `runs.csv` and the per-emotion data were "
        "saved. The 72 grid runs below were recovered from the notebook log by `resona/final_results.py` "
        "(UAR to 3 decimals). Per-emotion recall and confusion matrices of the grid runs were lost, so "
        "Table 3 (per-emotion recall change) and the RAVDESS same-energy confusion counts could not be "
        "produced. Table 1 comes from `results/baseline.csv` (a re-run of the baseline in a second session, "
        "identical to the logged run except the MLP, which differs by about 0.5 points).", "",
        "## Table 1 - Baseline (100% data, seed 0)", "", experiment.md_table(t1), "",
        f"Top-2 models by validation UAR (used in Table 2): **{top2[0]}**, **{top2[1]}**.", "",
        "## Confidence filter", "",
        f"Threshold chosen on validation: **{chosen}** (CNN, 25% data, 15 epochs).", "",
        experiment.md_table(thr_df), "",
        "GAN samples kept at that threshold, and accuracy of a real-vs-synthetic classifier "
        "(50% = indistinguishable, 100% = trivially spotted):", "",
        experiment.md_table(kept_df), "",
        "## Table 2 - UAR mean ± std over 3 seeds", "", experiment.md_table(t2_show), "",
        "Average over both models, all fractions and seeds:", "", experiment.md_table(mean_df), "",
        "## Hypothesis: filtered GAN beats unfiltered GAN by >= 1 UAR point, most clearly at 25%", "",
        experiment.md_table(hyp), "",
        # Interpretation written for this Kaggle run's numbers (see the tables above).
        "## Findings", "",
        "- **Standard augmentation helps.** Averaged over both models, fractions and seeds it adds "
        "about 1.7 UAR points on CREMA-D test and 2.9 on RAVDESS compared with no augmentation.",
        "- **The hypothesis is not supported at 25% data.** The threshold chosen on validation (0.8) "
        "kept only 2 of 656 GAN samples at 25%, so `aug+gan_filtered` there is effectively `aug` alone. "
        "The validation UARs of the three thresholds (48.2 / 48.3 / 48.9) are within noise of each other.",
        "- **It is partly supported with more data.** For CRNN-GRU, filtered beats unfiltered GAN data "
        "on CREMA-D test by +2.3 points at 50% and +1.4 at 100%, and CRNN-GRU with filtered GAN data at "
        "100% is the best configuration overall (67.8 ± 2.1). For CRNN-LSTM the CREMA-D differences are "
        "below 1 point. Most differences are about the size of the seed standard deviation, so they "
        "are suggestive, not conclusive.",
        "- **Filtering mainly protects cross-corpus performance.** Unfiltered GAN data lowers RAVDESS "
        "UAR (27.7 vs 32.0 for aug on average). Filtering removes most of that harm (29.9).",
        "- **GAN quality is the bottleneck.** A real-vs-synthetic classifier was 100% accurate at every "
        "fraction, and the filter kept only 0.3-10% of samples. Better generators (e.g. diffusion "
        "models) are the obvious next step.",
        "- **Cross-corpus drop.** UAR falls from about 60% on unseen CREMA-D actors to about 30% on "
        "RAVDESS (chance = 16.7%), showing strong domain shift between the two corpora. The baseline "
        "confusion matrix shows why: on RAVDESS the model predicts almost everything as happy or neutral "
        "(98% of neutral, but 79% of sad clips go to neutral and 61% of disgust too).", "",
        "## Figures", "",
    ]
    md += [f"### {title}\n\n![{title}]({link})\n" for title, link in figs.items()]
    (C.WORK / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {experiment.RUNS_CSV} ({len(runs)} runs) and {C.WORK / 'RESULTS.md'}")
    return runs, t2, hyp


if __name__ == "__main__":
    main(sys.argv[1])

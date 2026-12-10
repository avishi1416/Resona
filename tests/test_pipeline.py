"""Stage 7 + end-to-end: run_all over the (resumable) test work dir, then check the outputs."""
import json

import numpy as np
import torch

from resona import config as C, run_all
from resona.gradcam import gradcam, time_profile
from resona.models import build_model


def test_gradcam_values():
    cams, pred = gradcam(build_model("cnn"), torch.randn(2, 1, C.N_MELS, C.N_FRAMES))
    assert cams.shape == (2, C.N_MELS, C.N_FRAMES) and pred.shape == (2,)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    t = time_profile(cams[0])
    assert t.shape == (32,) and 0 <= t.min() and t.max() <= 1


def test_run_all_end_to_end(built_data):
    run_all.main(["--stages", "all"])  # data is rebuilt; finished training stages are skipped
    for name in ("resona_cnn.onnx", "resona_cnn.pt", "norm_stats.npy", "mel_fb.npy",
                 "gan_minmax.npy", "labels.json"):
        assert (C.EXPORT / name).exists(), name
    info = json.loads((C.EXPORT / "labels.json").read_text())
    assert info["emotions"] == C.EMOTIONS and info["onnx_max_abs_diff"] < 1e-4
    md = (C.WORK / "RESULTS.md").read_text(encoding="utf-8")
    assert "Table 2" in md and "Chosen threshold" in md
    for fig in ("confusion_best", "training_curves", "table2_bars", "gradcam_examples",
                "attention_examples", "gan_samples_f25"):
        assert (C.FIGURES / f"{fig}.png").exists(), fig

"""Stage 7: export the best CNN for the demo.

Writes to <WORK>/export:
  resona_cnn.onnx   ONNX, opset 17, dynamic batch (input "logmel" (B,1,64,128) -> "logits" (B,6))
  resona_cnn.pt     PyTorch state_dict (the demo uses it for Grad-CAM)
  norm_stats.npy, mel_fb.npy, gan_minmax.npy, labels.json
"""
import csv
import json
import shutil

import numpy as np
import torch

from . import config as C
from .models import CNN


def best_cnn_run():
    """The CNN run (baseline or grid) with the highest VALIDATION UAR."""
    rows = []
    for path in (C.RESULTS / "baseline.csv", C.RESULTS / "runs.csv"):
        if path.exists():
            with open(path, newline="") as f:
                rows += [r for r in csv.DictReader(f) if r["model"] == "cnn"]
    if not rows:
        raise RuntimeError("no CNN runs found; run the baseline stage first")
    return max(rows, key=lambda r: float(r["val_uar"]))


def to_onnx(model, path):
    x = torch.randn(2, 1, C.N_MELS, C.N_FRAMES)
    kwargs = dict(opset_version=17, input_names=["logmel"], output_names=["logits"],
                  dynamic_axes={"logmel": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, (x,), str(path), dynamo=False, **kwargs)  # classic exporter
    except TypeError:  # older torch has no "dynamo" argument
        torch.onnx.export(model, (x,), str(path), **kwargs)


def max_onnx_diff(model, path):
    """Largest |PyTorch - ONNX Runtime| logit difference on random inputs."""
    import onnxruntime as ort
    x = np.random.default_rng(0).standard_normal((5, 1, C.N_MELS, C.N_FRAMES)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    out = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"logmel": x})[0]
    return float(np.abs(ref - out).max())


def run_export():
    run = best_cnn_run()
    C.EXPORT.mkdir(parents=True, exist_ok=True)
    model = CNN()
    model.load_state_dict(torch.load(C.CKPT / "runs" / f"{run['run_id']}.pt", map_location="cpu"))
    model.eval()
    torch.save(model.state_dict(), C.EXPORT / "resona_cnn.pt")
    to_onnx(model, C.EXPORT / "resona_cnn.onnx")
    diff = max_onnx_diff(model, C.EXPORT / "resona_cnn.onnx")
    assert diff < 1e-4, f"ONNX output differs from PyTorch by {diff}"

    for name in ("norm_stats.npy", "mel_fb.npy"):
        shutil.copy(C.DATA / name, C.EXPORT / name)
    shutil.copy(C.DATA / "gan_minmax_f100.npy", C.EXPORT / "gan_minmax.npy")
    info = {"emotions": C.EMOTIONS, "source_run": run["run_id"], "val_uar": float(run["val_uar"]),
            "test_uar": float(run["test_uar"]), "onnx_max_abs_diff": diff,
            "sr": C.SR, "window_s": C.DURATION, "n_fft": C.N_FFT, "hop": C.HOP, "n_mels": C.N_MELS,
            "n_frames": C.N_FRAMES, "top_db": C.TOP_DB}
    (C.EXPORT / "labels.json").write_text(json.dumps(info, indent=1))
    C.log(f"exported {run['run_id']} (val UAR {float(run['val_uar']):.3f}); ONNX max diff {diff:.2e}")
    return info

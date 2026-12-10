"""Write an UNTRAINED CNN + matching files into demo/model/ so the page can be tried before the
Kaggle run finishes. Predictions are random. Needs torch, onnx and librosa (dev machine only).

  python -m demo.make_dummy_model
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from resona import config as C  # noqa: E402
from resona.export import max_onnx_diff, to_onnx  # noqa: E402
from resona.features import mel_filterbank  # noqa: E402
from resona.models import CNN  # noqa: E402


def make(out=Path(__file__).resolve().parent / "model"):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = CNN().eval()
    torch.save(model.state_dict(), out / "resona_cnn.pt")
    to_onnx(model, out / "resona_cnn.onnx")
    assert max_onnx_diff(model, out / "resona_cnn.onnx") < 1e-4
    # rough dB statistics of speech, so normalised inputs are in a sensible range
    np.save(out / "norm_stats.npy", np.stack([np.full(C.N_MELS, -45.0), np.full(C.N_MELS, 15.0)]).astype(np.float32))
    np.save(out / "mel_fb.npy", mel_filterbank())
    (out / "labels.json").write_text(json.dumps({"emotions": C.EMOTIONS, "source_run": "dummy (untrained)"}))
    print(f"dummy model written to {out}")
    return out


if __name__ == "__main__":
    make()

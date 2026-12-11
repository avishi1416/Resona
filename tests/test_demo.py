"""Demo: numpy features must equal librosa features; /predict must work with a dummy model."""
import importlib
import io
import os
import wave

import numpy as np
import pytest

from demo import features as D
from resona import features as F


@pytest.mark.parametrize("seconds", [3.0, 1.2])
def test_numpy_logmel_matches_librosa(seconds):
    rng = np.random.default_rng(0)
    t = np.arange(int(16000 * seconds)) / 16000
    y = F.fix_length((0.3 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(len(t))).astype(np.float32))
    assert np.abs(F.log_mel(y) - D.log_mel(y, F.mel_filterbank())).max() < 1e-3


def test_windows():
    assert len(D.windows(np.zeros(16000 * 7))) == 3
    assert all(len(w) == D.WINDOW for w in D.windows(np.zeros(100)))


def _wav(seconds, sr=16000):
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(sr * seconds)) / sr) * 32767).astype("<i2")
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(y.tobytes())
    return b.getvalue()


def test_predict_endpoint(tmp_path):
    from fastapi.testclient import TestClient
    from demo.make_dummy_model import make
    make(tmp_path)
    os.environ["RESONA_MODEL_DIR"] = str(tmp_path)
    import demo.server as server
    server = importlib.reload(server)  # pick up the model dir
    client = TestClient(server.app)
    assert client.get("/").status_code == 200
    r = client.post("/predict", content=_wav(7.0))
    assert r.status_code == 200, r.text
    out = r.json()
    assert set(out["probs"]) == set(server.EMOTIONS) and abs(sum(out["probs"].values()) - 1) < 1e-3
    assert out["windows"] == 3 and out["device"] in ("NPU", "CPU") and len(out["gradcam"]) == 32
    assert out["top"] == max(out["probs"], key=out["probs"].get)
    assert client.post("/predict", content=b"junk").status_code == 400
    assert client.post("/predict", content=_wav(2.0, sr=44100)).status_code == 400
    assert client.post("/predict", content=_wav(31.0)).status_code in (400, 413)


def test_calibration_volume_and_silence(tmp_path):
    """Same speech at different volumes -> same answer; silence -> 422 'no voice' instead of a guess."""
    from fastapi import HTTPException
    from demo.make_dummy_model import make
    from demo.server import Model
    m = Model(make(tmp_path))
    t = np.arange(16000 * 5) / 16000
    y = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    a, _, _ = m.predict(y)
    b, _, _ = m.predict(y * 0.1)
    assert np.allclose(a, b, atol=1e-3)
    _, n, _ = m.predict(np.concatenate([y, np.zeros(16000 * 6, np.float32)]))  # pauses are dropped
    assert n == 2
    with pytest.raises(HTTPException) as e:
        m.predict(np.zeros(16000 * 5, np.float32))
    assert e.value.status_code == 422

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


def test_simulate_mic_gives_valid_inputs():
    from resona.robust_demo import simulate_mic
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 2) / 16000
    speech = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    stats = np.stack([np.full(64, -40.0), np.full(64, 15.0)]).astype(np.float32)
    mel_fb = np.abs(np.random.default_rng(1).standard_normal((64, 513))).astype(np.float32) * 1e-3
    for _ in range(5):
        y = simulate_mic(speech, rng)
        assert y.dtype == np.float32 and np.isfinite(y).all() and len(y) >= len(speech)
        X = D.prepare(y, mel_fb, stats)
        assert X is not None and X.shape[1:] == (1, 64, 128) and np.isfinite(X).all()


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="node not installed")
def test_browser_features_match_python(tmp_path):
    """The static site's JavaScript prepare() must give the same model input as demo/features.prepare."""
    import json
    import subprocess
    rng = np.random.default_rng(0)
    t = np.arange(int(16000 * 4.2)) / 16000
    y = (0.2 * np.sin(2 * np.pi * 180 * t) * (t < 2.5) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    mel_fb = (np.abs(rng.standard_normal((64, 513))) * 1e-3).astype(np.float32)
    stats = np.stack([np.linspace(-30, -50, 64), np.linspace(20, 12, 64)]).astype(np.float32)
    (tmp_path / "in.json").write_text(json.dumps({"y": y.tolist(), "fb": mel_fb.ravel().tolist(), "st": stats.ravel().tolist()}))
    js = ("const m=require(process.argv[1]),d=require(process.argv[2]);"
          "const X=m.prepare(Float32Array.from(d.y),Float32Array.from(d.fb),Float32Array.from(d.st));"
          "console.log(JSON.stringify(X.map(x=>Array.from(x))))")
    out = subprocess.run(["node", "-e", js, str(D.__file__).replace("features.py", "static/browser_model.js"),
                          str(tmp_path / "in.json")], capture_output=True, text=True, check=True).stdout
    ref = D.prepare(y, mel_fb, stats)[:, 0].reshape(len(json.loads(out)), -1)
    assert np.abs(np.array(json.loads(out)) - ref).max() < 1e-3

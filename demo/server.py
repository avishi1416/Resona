"""Resona demo server (FastAPI).

  GET  /          the page (demo/static)
  GET  /api/info  which inference device is in use
  POST /predict   body = 16 kHz mono 16-bit PCM WAV (<= 30 s) -> emotion probabilities

Model files are read from demo/model/ (or RESONA_MODEL_DIR): resona_cnn.onnx, resona_cnn.pt,
norm_stats.npy, mel_fb.npy. Inference backend order: ONNX Runtime on the Snapdragon NPU (QNN)
-> ONNX Runtime CPU -> PyTorch CPU.

Run:  uvicorn demo.server:app --port 8000   (from the repo root)
"""
import io
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so "demo" and "resona" (for Grad-CAM) can be imported
from demo.features import SR, prepare  # noqa: E402

MODEL_DIR = Path(os.environ.get("RESONA_MODEL_DIR", HERE / "model"))
EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
MAX_SECONDS = 30

app = FastAPI(title="Resona")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


class Model:
    """Loads the model files once and picks the fastest available backend."""

    def __init__(self, d):
        self.stats = np.load(d / "norm_stats.npy")
        self.mel_fb = np.load(d / "mel_fb.npy")
        self.device, self.backend, self.run = self._backend(d)
        self.torch_cnn = self._torch_cnn(d)

    @staticmethod
    def _backend(d):
        onnx_path = d / "resona_cnn.onnx"
        try:
            import onnxruntime as ort
            if "QNNExecutionProvider" in ort.get_available_providers():
                try:
                    qnn = ("QNNExecutionProvider", {"backend_path": "QnnHtp.dll",
                                                    "enable_htp_fp16_precision": "1"})
                    sess = ort.InferenceSession(str(onnx_path), providers=[qnn, "CPUExecutionProvider"])
                    if sess.get_providers()[0] == "QNNExecutionProvider":
                        return "NPU", "onnxruntime-qnn", lambda x: sess.run(None, {"logmel": x})[0]
                except Exception as e:  # NPU driver missing or graph unsupported: fall back
                    print(f"QNN (NPU) unavailable, using CPU: {e}")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            return "CPU", "onnxruntime-cpu", lambda x: sess.run(None, {"logmel": x})[0]
        except Exception as e:
            print(f"ONNX Runtime unavailable ({e}); trying PyTorch")
        import torch
        from resona.models import CNN
        cnn = CNN()
        cnn.load_state_dict(torch.load(d / "resona_cnn.pt", map_location="cpu"))
        cnn.eval()

        def run(x):
            with torch.no_grad():
                return cnn(torch.from_numpy(x)).numpy()
        return "CPU", "pytorch-cpu", run

    @staticmethod
    def _torch_cnn(d):
        """PyTorch copy of the CNN for Grad-CAM, or None if torch is not installed."""
        try:
            import torch
            from resona.models import CNN
            cnn = CNN()
            cnn.load_state_dict(torch.load(d / "resona_cnn.pt", map_location="cpu"))
            return cnn.eval()
        except Exception:
            return None

    def predict(self, audio):
        """Calibrated prediction (see demo.features.prepare): no voice -> 422."""
        X = prepare(audio, self.mel_fb, self.stats)
        if X is None:
            raise HTTPException(422, "No voice detected. Speak closer to the microphone.")
        # one window at a time: the NPU prefers a fixed batch size of 1
        logits = np.concatenate([self.run(X[i:i + 1]) for i in range(len(X))])
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)  # average over windows
        return probs, len(X), self._gradcam(X[:1])

    def _gradcam(self, x):
        if self.torch_cnn is None:
            return None
        import torch
        from resona.gradcam import gradcam, time_profile
        cams, _ = gradcam(self.torch_cnn, torch.from_numpy(x))
        return [round(float(v), 3) for v in time_profile(cams[0])]


_model = None


def get_model():
    global _model
    if _model is None:
        if not (MODEL_DIR / "norm_stats.npy").exists():
            raise HTTPException(503, f"No model files in {MODEL_DIR}. Copy Kaggle's export/ folder there.")
        _model = Model(MODEL_DIR)
    return _model


def read_wav(data):
    """Validate and decode a 16 kHz mono 16-bit PCM WAV into float32 samples in [-1, 1]."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SR:
                raise HTTPException(400, "Expected 16 kHz mono 16-bit PCM WAV.")
            if w.getnframes() > (MAX_SECONDS + 0.5) * SR:
                raise HTTPException(400, f"Audio longer than {MAX_SECONDS} s.")
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise HTTPException(400, f"Not a valid WAV file: {e}")
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(audio) < SR // 4:
        raise HTTPException(400, "Recording too short (under 0.25 s).")
    return audio


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/info")
def info():
    try:
        m = get_model()
        return {"device": m.device, "backend": m.backend, "gradcam": m.torch_cnn is not None}
    except HTTPException as e:
        return {"device": None, "backend": None, "error": e.detail}


@app.post("/predict")
async def predict(request: Request):
    body = await request.body()
    if len(body) > (MAX_SECONDS + 1) * SR * 2 + 1024:  # reject huge uploads before decoding
        raise HTTPException(413, f"Audio longer than {MAX_SECONDS} s.")
    audio = read_wav(body)
    model = get_model()
    t0 = time.perf_counter()
    probs, n_windows, cam = model.predict(audio)
    top = int(np.argmax(probs))
    return {
        "probs": {e: round(float(p), 4) for e, p in zip(EMOTIONS, probs)},
        "top": EMOTIONS[top],
        "confidence": round(float(probs[top]), 4),
        "windows": n_windows,
        "gradcam": cam,
        "device": model.device,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }

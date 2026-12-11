# Resona demo

**Live (free, anyone can use it): https://avishimehrotra-resona.static.hf.space**
(Space page: https://huggingface.co/spaces/avishimehrotra/resona). In the live version the model
runs in the visitor's browser with ONNX Runtime Web (`static/browser_model.js`), so the audio
never leaves their device. Grad-CAM (panel 04) needs PyTorch, so it only appears in the local
server version.

A one-page web app: press the mic, speak for up to 30 s, and the trained CNN shows the emotion,
the probability of all six emotions, and (if PyTorch is installed) where in the first 3 s the
model listened (Grad-CAM). Audio is recorded in the browser, converted to 16 kHz WAV, and sent
to a small FastAPI server. Features are computed with numpy only.

## Run on your laptop

1. After the Kaggle run, download `resona_outputs.zip` and unzip it. Copy everything inside its
   `export/` folder into `demo/model/`:
   `resona_cnn.onnx, resona_cnn.pt, norm_stats.npy, mel_fb.npy, gan_minmax.npy, labels.json`.
   (No Kaggle results yet? `python -m demo.make_dummy_model` writes an untrained model so you can
   try the page. Its predictions are random.)
2. From the repo root:
   ```
   python -m venv .venv-demo
   .venv-demo\Scripts\activate
   pip install -r requirements-demo.txt
   uvicorn demo.server:app --port 8000
   ```
3. Open http://localhost:8000 and allow the microphone. Use Chrome or Edge.
   The browser only allows the microphone on `localhost` or `https://` pages.

**Snapdragon NPU:** ONNX Runtime's QNN provider runs the model on the Hexagon NPU. It needs
ARM64 Python 3.11 and `pip install onnxruntime-qnn` instead of `onnxruntime`. The header badge
shows `NPU` when it is used, and `CPU` otherwise (the server falls back automatically:
QNN NPU, then ONNX Runtime CPU, then PyTorch CPU). For the Grad-CAM panel also run `pip install torch`.

The page is tiny, so even on CPU a prediction takes well under a second.

**Calibration.** The model was trained on clean studio recordings at fixed levels. Each recording
is scaled to the training set's average loudness, windows that are mostly silence are ignored,
and near-silent input gets "No voice detected" (`prepare()` in `features.py`, ported 1:1 to
`static/browser_model.js`; a test checks they match).

**Robust to real microphones.** The research CNN collapsed on laptop-mic audio: room echo pushed
almost every answer to "disgust", background noise to "sad"/"fear". `python -m resona.robust_demo
<folder with CREMA-D wavs>` fine-tunes it on train-actor clips plus copies passed through a random
microphone simulator (pauses, cheap-mic band limits, room echo with RT60 0.15-0.9 s, white/pink/
brown noise at 5-35 dB SNR, random level), with early stopping on validation actors. Scores on the
14 unseen test actors (UAR, 6 classes, chance = 16.7%):

| Test audio | Research CNN | Demo CNN (fine-tuned) |
|---|---|---|
| Clean | 46.0% | 59.9% |
| Simulated laptop mic (training-style simulator) | 29.0% | 51.6% |
| Fixed mic simulation (band-limit + echo + noise) | 39.3% | 57.1% |
| Echo only | 35.3% | 56.7% |

All six emotions are now predicted through the simulated mic (the research CNN answered "disgust" for
104 of the 252 test clips through the fixed mic simulation; the demo CNN for 27). Tips: speak (rather than sing) close to the mic and act the emotion clearly; the
model listens to tone of voice, not words, and has only heard acted English sentences.

## Deploy to a Hugging Face static Space (free)

One command does it (public `https://` link, so the microphone works). Docker Spaces (which
would run `server.py`) need a paid PRO plan, so the script builds a static site instead and the
model runs in the browser:

1. Make a free account at https://huggingface.co and create a token with **write** access at
   https://huggingface.co/settings/tokens.
2. Log in once: `hf auth login` (paste the token).
3. From the repo root: `python demo/deploy_space.py` (optional argument: Space name, default `resona`).

The script creates or updates `https://huggingface.co/spaces/<you>/resona` with the page, the
browser model code and the model files (`resona_cnn.onnx` plus `mel_fb`/`norm_stats` as raw
float32). The model files go to the Space only, never to GitHub. Re-run it after retraining.
The `Dockerfile` is kept for anyone with a PRO plan or another Docker host.

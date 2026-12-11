# Resona demo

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

**Calibration.** The model was trained on clean studio recordings at fixed levels. The server
therefore scales each recording to the training set's average loudness, ignores windows that are
mostly silence, and answers "No voice detected" for near-silent input. The browser's noise
suppression is on. Speak (rather than sing) close to the mic in a quiet room: the model listens to
tone of voice, not to the words, and acted speech is all it has heard.

## Deploy to a Hugging Face Docker Space (free)

1. Sign in at https://huggingface.co, then **New → Space**. Pick a name, choose
   **Docker → Blank** as the SDK, hardware **CPU basic (free)**, then **Create Space**.
2. Clone the empty Space and copy files into it so it looks like this:
   ```
   git clone https://huggingface.co/spaces/<your-user>/<space-name>
   <space-name>/
     Dockerfile              <- copy of demo/Dockerfile
     requirements-demo.txt   <- from the repo root
     README.md               <- keep the one Hugging Face created (it holds the Space settings)
     demo/                   <- the whole demo folder, including demo/model/ with your export files
     resona/                 <- the whole resona package (used for Grad-CAM)
   ```
3. Add `app_port: 7860` to the settings block at the top of the Space's README.md (between the
   `---` lines). 7860 is also Hugging Face's default.
4. Model files are binary. Hugging Face only accepts them through Git LFS / Xet. Either run
   `git lfs install` and `git lfs track "*.onnx" "*.pt" "*.npy"` before `git add`, or upload the
   `demo/model/` files with the Space's web page (**Files → Add file → Upload files**), which
   handles this for you.
5. `git add . && git commit -m "Resona demo" && git push`. The Space builds the image (a few
   minutes, mostly installing torch) and then shows the page. Spaces use `https://`, so the
   microphone works. Spaces have no NPU, so the badge shows `CPU`.

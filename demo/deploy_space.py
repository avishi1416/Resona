"""Publish the demo as a public Hugging Face *static* Space (free), in one command.

The model runs in the visitor's browser with ONNX Runtime Web (demo/static/browser_model.js),
so no server is needed. (Docker Spaces, which would run demo/server.py, need a paid PRO plan.)

  1. Log in once:  hf auth login     (token with "write" access from
                                      https://huggingface.co/settings/tokens)
  2. Run:          python demo/deploy_space.py [space-name]      (default name: resona)

Uploads to https://huggingface.co/spaces/<you>/<space-name>. The model files go to the Space only;
they stay out of the GitHub repo.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

DEMO = Path(__file__).resolve().parent
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"
SPACE_README = """---
title: Resona
emoji: 🎙️
colorFrom: indigo
colorTo: pink
sdk: static
app_file: index.html
pinned: false
---

# Resona: speech emotion recognition

Record a few seconds of speech and the model guesses the emotion in your voice (anger, disgust,
fear, happy, neutral, sad). Everything runs in your browser; the audio never leaves your device.
"""


def build(stage):
    """Write the static site into stage/."""
    model = DEMO / "model"
    for f in ("resona_cnn.onnx", "norm_stats.npy", "mel_fb.npy"):
        if not (model / f).exists():
            sys.exit(f"demo/model/{f} is missing: copy the model files there first")
    for f in ("app.js", "style.css", "browser_model.js"):
        shutil.copy(DEMO / "static" / f, stage / f)
    html = (DEMO / "static" / "index.html").read_text(encoding="utf-8").replace("/static/", "")
    scripts = (f'<script src="{ORT}ort.min.js"></script>\n'
               f'  <script>ort.env.wasm.wasmPaths = "{ORT}";</script>\n'
               '  <script src="browser_model.js"></script>\n  <script src="app.js"></script>')
    assert '<script src="app.js"></script>' in html
    (stage / "index.html").write_text(html.replace('<script src="app.js"></script>', scripts), encoding="utf-8")
    (stage / "model").mkdir()
    shutil.copy(model / "resona_cnn.onnx", stage / "model")
    for f in ("norm_stats", "mel_fb"):  # raw float32 for the browser
        np.load(model / f"{f}.npy").astype("<f4").tofile(stage / "model" / f"{f}.bin")
    (stage / "README.md").write_text(SPACE_README, encoding="utf-8")


def main(name="resona"):
    api = HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=repo, repo_type="space", commit_message="Deploy Resona demo")
    print(f"Live in about a minute at:\n  https://huggingface.co/spaces/{repo}\n"
          f"  (full-page link: https://{repo.replace('/', '-').lower()}.static.hf.space)")


if __name__ == "__main__":
    main(*sys.argv[1:])

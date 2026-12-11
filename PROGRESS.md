# Progress

| Stage | What | Status |
|---|---|---|
| 1 | Data discovery, actor split, log-mel features (`resona/data.py`, `resona/features.py`) | done, tested on fake wavs |
| 2 | Training framework (`train.py`, `augment.py`) | done, tested |
| 3 | Classifiers (`models.py`) + baseline (`experiment.run_baseline`) | done, tested. Params: MLP 67k, CNN 242k, CRNN-LSTM 748k, CRNN-GRU 584k, Transformer 423k |
| 4 | Conditional DCGAN (`gan.py`), one GAN per fraction | done, tested |
| 5 | Confidence filtering, threshold on validation, real-vs-fake check (`filter_gan.py`) | done, tested |
| 6 | Main grid (72 runs, resumable, 11 h time guard) + Tables 2, 3, energy confusion (`experiment.py`) | done, tested |
| 7 | Figures + RESULTS.md (`analysis.py`), Grad-CAM (`gradcam.py`), ONNX export with parity check (`export.py`), `run_all.py` | done; FAST_DEBUG end-to-end on fake data: 4.5 min on this CPU |
| 8 | Kaggle notebook (`notebooks/resona_kaggle.ipynb`) | done; cells syntax-checked locally, needs the real Kaggle run |
| 9 | Demo: FastAPI + numpy features (match librosa to 4e-6 dB), QNN→ORT CPU→PyTorch backends, Grad-CAM, design per spec; Dockerfile for HF Spaces | done; tested with dummy model, screenshots checked dark/light/phone. design/ screenshots were not in the repo, so built from the written spec |
| 10 | README.md (mermaid diagram, Kaggle steps, limitations, future work), docs/VIVA_NOTES.md (25 questions) | done |

## Notes
- Local machine blocks the `soxr` DLL (Windows Application Control). Resampling uses scipy
  polyphase (`res_type="polyphase"`) and `features.py` registers a stand-in `soxr` module if the
  real one cannot load. No effect on Kaggle.
- Local tests: `python -m pytest -q tests` (fake CREMA-D/RAVDESS wavs, FAST_DEBUG).

## Kaggle run (2026-12-10, T4, 6.0 h): done
- Outputs unzipped; export/ copied to demo/model/; demo serves the real CNN (ONNX Runtime CPU).
- runs.csv was not saved by the session; 72 grid runs recovered from the notebook log (`resona/final_results.py`). Per-emotion grid data lost: no Table 3 / energy confusion.

## Demo robustness + public deployment (2026-12-11): done
- Bug: demo said "disgust" for almost everything. Cause: room echo (-> disgust) and noise (-> sad/fear) on laptop mics; model only saw studio audio.
- Fix: `resona/robust_demo.py` fine-tunes the demo CNN with a random mic simulator (train actors; early stop on val actors). Test actors: clean 46.0 -> 59.9 UAR, simulated mic 29.0 -> 51.6. Research results untouched.
- Deployed free as a Hugging Face static Space (Docker Spaces need PRO): https://avishimehrotra-resona.static.hf.space . Model runs in the browser (ONNX Runtime Web, `demo/static/browser_model.js`); JS features tested against Python.

## Old next steps (done)
1. Run `notebooks/resona_kaggle.ipynb` on Kaggle (see README "Run the experiments on Kaggle").
2. Unzip `resona_outputs.zip` into the repo root (fills RESULTS.md, results/, export/), commit RESULTS.md and results/.
3. Copy `export/*` into `demo/model/` and run the demo.

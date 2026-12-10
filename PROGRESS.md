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
| 10 | Documentation | todo |

## Notes
- Local machine blocks the `soxr` DLL (Windows Application Control). Resampling uses scipy
  polyphase (`res_type="polyphase"`) and `features.py` registers a stand-in `soxr` module if the
  real one cannot load. No effect on Kaggle.
- Local tests: `python -m pytest -q tests` (fake CREMA-D/RAVDESS wavs, FAST_DEBUG).

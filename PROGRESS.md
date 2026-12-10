# Progress

| Stage | What | Status |
|---|---|---|
| 1 | Data discovery, actor split, log-mel features (`resona/data.py`, `resona/features.py`) | done, tested on fake wavs |
| 2 | Training framework (`train.py`, `augment.py`) | done, tested |
| 3 | Classifiers (`models.py`) + baseline (`experiment.run_baseline`) | done, tested. Params: MLP 67k, CNN 242k, CRNN-LSTM 748k, CRNN-GRU 584k, Transformer 423k |
| 4 | Conditional DCGAN (`gan.py`), one GAN per fraction | done, tested |
| 5 | Confidence filtering, threshold on validation, real-vs-fake check (`filter_gan.py`) | done, tested |
| 6 | Main experiment (`experiment.py`) | todo |
| 7 | Analysis, Grad-CAM, ONNX export | todo |
| 8 | Kaggle notebook | todo |
| 9 | Demo | todo |
| 10 | Documentation | todo |

## Notes
- Local machine blocks the `soxr` DLL (Windows Application Control). Resampling uses scipy
  polyphase (`res_type="polyphase"`) and `features.py` registers a stand-in `soxr` module if the
  real one cannot load. No effect on Kaggle.
- Local tests: `python -m pytest -q tests` (fake CREMA-D/RAVDESS wavs, FAST_DEBUG).

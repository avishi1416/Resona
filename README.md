# Resona: GAN-Augmented Speech Emotion Recognition — CNN, CNN-BiLSTM/GRU-Attention and Transformer Models on Unseen Speakers

Resona recognises six emotions (anger, disgust, fear, happy, neutral, sad) from 3-second log-mel
spectrograms of speech. It tests whether synthetic spectrograms from a conditional GAN help when
real training data is scarce. The tests use speakers the models never heard in training
(CREMA-D, split by actor) and a second corpus they never saw at all (RAVDESS). Before GAN samples
are used for training, a classifier checks them, and only samples it recognises confidently as
their intended emotion are kept. The best CNN is exported to ONNX and runs in a small web demo,
on a Snapdragon laptop NPU when one is available.

**Try it live: https://avishimehrotra-resona.static.hf.space** (runs in your browser; the audio
never leaves your device).

## Research gap

Earlier conditional-GAN augmentation studies for speech emotion recognition usually:

- used one small dataset and one model,
- did not guarantee that test speakers were unseen (speaker-independent split),
- did not vary how much real data was available,
- did not test on a second corpus (cross-corpus), and
- did no quality control of the synthetic samples.

Resona tests all of these. It compares 4 conditions (no augmentation, standard augmentation,
+ all GAN samples, + confidence-filtered GAN samples) for the 2 best models, at 25%, 50% and 100%
of the real data, with 3 seeds each (72 runs).

**Hypothesis:** filtered GAN data beats unfiltered GAN data by at least 1 UAR point, most clearly
at 25% data.

## Pipeline

```mermaid
flowchart LR
    A[CREMA-D wavs] --> B[Split by actor<br/>64 / 13 / 14]
    R[RAVDESS wavs] --> F
    B --> F[3 s, 16 kHz<br/>log-mel 64x128]
    F --> T1[Baseline: MLP, CNN,<br/>CRNN-LSTM/GRU, Transformer]
    T1 --> S[Top-2 models<br/>by validation UAR]
    F --> SUB[Real subsets<br/>25% / 50% / 100%]
    SUB --> G[Conditional DCGAN<br/>one per subset]
    SUB --> FC[Filter CNN<br/>one per subset]
    G --> FC
    FC --> K["Keep samples with<br/>P(intended emotion) ≥ threshold"]
    S --> X[Main grid: 2 models x 3 fractions<br/>x 4 conditions x 3 seeds]
    SUB --> X
    K --> X
    X --> E[CREMA-D test actors<br/>+ RAVDESS cross-corpus]
    E --> O[Tables, figures, RESULTS.md]
    X --> ONNX[Best CNN -> ONNX] --> D[Web demo<br/>NPU / CPU]
```

The threshold (0.6 / 0.7 / 0.8) and the top-2 models are chosen on the **validation** actors
only. The CREMA-D test actors and RAVDESS are used once, for the final numbers.

## Run the experiments on Kaggle

Everything runs from one notebook, [`notebooks/resona_kaggle.ipynb`](notebooks/resona_kaggle.ipynb),
on Kaggle's free GPU. It takes about 5–8 hours on a T4 or P100. A time guard stops the run cleanly
before 11 h, and a re-run resumes where it stopped.

1. Create a new Kaggle notebook and import `notebooks/resona_kaggle.ipynb` (File → Import Notebook).
   Then **Add Input** and attach both datasets:
   - **CREMA-D**: `ejlok1/cremad` (search "cremad", by ejlok1)
   - **RAVDESS Emotional speech audio**: `uwrfkaggler/ravdess-emotional-speech-audio`
2. **Settings → Accelerator → GPU** (T4 x1 or P100).
3. **Settings → Internet → On**.
4. **Save Version → Save & Run All (Commit)**. When it finishes, download `resona_outputs.zip`
   from the Output tab and unzip it into this repo's folder. That adds `RESULTS.md`, `results/`
   and `export/`.

To check everything works before the long run, set `FAST_DEBUG = True` in the settings cell
(1 epoch and 1 seed everywhere, about 15 minutes).

## Run the demo

Live version: https://avishimehrotra-resona.static.hf.space (Hugging Face static Space,
deployed with `python demo/deploy_space.py`). The demo uses a copy of the CNN fine-tuned to be
robust to real microphones (room echo, noise): 59.9% UAR clean / 51.6% through a simulated laptop
mic on unseen test actors, versus 46.0% / 29.0% before (`resona/robust_demo.py`, details in
[`demo/README.md`](demo/README.md)). The research results below are unchanged.

Local version: see [`demo/README.md`](demo/README.md). In short: copy the files from `export/` into
`demo/model/`, then run `pip install -r requirements-demo.txt` and
`uvicorn demo.server:app --port 8000`, and open http://localhost:8000.
The same folder has steps for a free Hugging Face Docker Space.

## Results

Full tables and findings: [`RESULTS.md`](RESULTS.md). Headline numbers (UAR, mean of 3 seeds):

- Baseline at 100% data: CRNN-GRU 67.6, CRNN-LSTM 66.1, Transformer 60.9, CNN 57.5, MLP 42.3 (CREMA-D test).
- Best configuration: CRNN-GRU + augmentation + filtered GAN data at 100%, 67.8 ± 2.1.
- Filtered beats unfiltered GAN data by at least 1 point for CRNN-GRU at 50% (+2.3) and 100% (+1.4),
  but **not at 25%**, where the 0.8 threshold kept only 2 of 656 GAN samples. Filtering mainly
  protects RAVDESS performance, which unfiltered GAN data lowers.
- A real-vs-synthetic classifier spotted GAN samples 100% of the time: generator quality is the bottleneck.
- Cross-corpus: about 60% on unseen CREMA-D actors vs about 30% on RAVDESS.

The Kaggle run fills it automatically. (This run's grid results were recovered from the notebook
log with `python -m resona.final_results resona.ipynb`, because the session ended before
`runs.csv` was saved. Per-emotion recall for the grid runs was lost, so Table 3 and the RAVDESS
energy-confusion counts are missing from this run; the code produces them on a complete run.)

## Run locally (tests on fake data)

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests                                   # smoke tests on fake audio
$env:RESONA_FAST_DEBUG="1"; python -m resona.run_all --synthetic   # PowerShell; whole pipeline, ~5 min on CPU
```

## Repository layout

| Path | What it is |
|---|---|
| `resona/config.py` | every setting and path |
| `resona/data.py`, `features.py` | dataset discovery, actor split, log-mel features |
| `resona/models.py` | MLP, CNN, CRNN (BiLSTM/BiGRU + attention), Transformer |
| `resona/train.py`, `augment.py` | training loop, metrics, SpecAugment / noise / shift |
| `resona/gan.py`, `filter_gan.py` | conditional DCGAN, confidence filtering |
| `resona/experiment.py` | baseline, 72-run grid, tables |
| `resona/analysis.py`, `gradcam.py`, `export.py` | figures + RESULTS.md, Grad-CAM, ONNX export |
| `resona/run_all.py` | runs all stages |
| `notebooks/resona_kaggle.ipynb` | the Kaggle notebook |
| `demo/` | web demo (FastAPI + plain HTML/CSS/JS) |
| `docs/VIVA_NOTES.md` | plain-English explanations and likely viva questions |
| `tests/` | pytest smoke tests on fake data |

## Limitations

- **Acted speech.** CREMA-D and RAVDESS actors perform emotions on cue, with fixed sentences.
  Real conversations are subtler and noisier, so accuracy there will be lower.
- **3-second windows.** Each window is classified on its own and the probabilities are averaged.
  Emotion that changes within a recording, or depends on longer context, is not modelled.
- **GAN quality.** Spectrogram GANs at this size produce blurry, sometimes repetitive samples
  (mode collapse). Filtering keeps only samples a classifier accepts, but a confident classifier
  is not proof that a sample sounds natural. The real-vs-fake check measures how easy the samples
  are to spot.
- Six emotions in English only; two corpora; one train/val/test actor split (with 3 seeds).

## Future work

- **Diffusion models** instead of a GAN for more varied and realistic synthetic spectrograms.
- **Hindi and other Indian-language data**, to test whether augmentation helps across languages.
- **Emotion over time in long calls**: track emotion window by window instead of averaging, for
  example to flag when a customer-support call turns angry.

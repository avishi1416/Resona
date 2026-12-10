"""All settings for Resona in one place.

Paths default to Kaggle's folders when running on Kaggle, and to ./work locally.
Environment variables (set by the notebook or the tests) can override them:
  RESONA_WORK        output folder (data, results, checkpoints, export)
  RESONA_INPUT       folder scanned for .wav files (default /kaggle/input)
  RESONA_FAST_DEBUG  "1" = tiny epochs/seeds so the whole pipeline runs in minutes
"""
import os
import time
from pathlib import Path

# Needed for deterministic cuBLAS (LSTM/GRU) on GPU; harmless on CPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path(os.environ.get("RESONA_WORK", "/kaggle/working" if ON_KAGGLE else "work"))
INPUT = Path(os.environ.get("RESONA_INPUT", "/kaggle/input"))
FAST_DEBUG = os.environ.get("RESONA_FAST_DEBUG", "0") == "1"

DATA = WORK / "data"
RESULTS = WORK / "results"
FIGURES = RESULTS / "figures"
CKPT = WORK / "checkpoints"
EXPORT = WORK / "export"

# Labels used everywhere (index = class id)
EMOTIONS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
N_CLASSES = len(EMOTIONS)

# Audio + log-mel features
SR = 16000
DURATION = 3.0
N_SAMPLES = int(SR * DURATION)  # 48000
N_FFT = 1024
HOP = 375
N_MELS = 64
N_FRAMES = 128
TOP_DB = 80.0

# Speaker-independent CREMA-D split (91 actors)
SPLIT_SEED = 42
SPLIT_SIZES = (64, 13, 14)  # train / val / test actors

# Classifier training
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 32
EPOCHS = 1 if FAST_DEBUG else 40
PATIENCE = 1 if FAST_DEBUG else 8
FRACTIONS = (0.25, 0.5, 1.0)
FRACTION_SEED = 42

# Conditional DCGAN
LATENT = 100
GAN_LR = 2e-4
GAN_BETAS = (0.5, 0.999)
GAN_BATCH = 64
GAN_EPOCHS = 1 if FAST_DEBUG else 150

# Confidence filtering
THRESHOLDS = (0.6, 0.7, 0.8)
THRESHOLD_EPOCHS = 1 if FAST_DEBUG else 15
SYNTH_RATIO = 0.5  # synthetic samples per class = 50% of the real count of that class

# Main experiment
CONDITIONS = ("none", "aug", "aug+gan_all", "aug+gan_filtered")
SEEDS = (0,) if FAST_DEBUG else (0, 1, 2)
TIME_BUDGET_H = 11.0  # stop cleanly before Kaggle's 12 h limit

START_TIME = time.time()


def log(msg):
    """Print a message with a timestamp and elapsed time (useful in long Kaggle logs)."""
    elapsed = (time.time() - START_TIME) / 60
    print(f"[{time.strftime('%H:%M:%S')} | {elapsed:6.1f} min] {msg}", flush=True)

"""Audio loading and log-mel spectrogram features (librosa).

Every clip becomes exactly 3.0 s of 16 kHz mono audio, then a (64, 128) log-mel image.
The demo recomputes the same features with numpy only (demo/features.py); a test checks they match.
"""
import sys
import types

import numpy as np

try:
    import soxr  # noqa: F401  (librosa imports it at module level)
except ImportError:
    # shortcut: some Windows PCs block soxr's DLL (Smart App Control). We resample with scipy's
    # polyphase filter instead, so an empty stand-in module is enough for librosa to import.
    sys.modules["soxr"] = types.ModuleType("soxr")
import librosa

from . import config as C


def fix_length(y, n=C.N_SAMPLES):
    """Zero-pad (centred) or centre-crop a 1-D signal to exactly n samples."""
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    left = (n - len(y)) // 2
    return np.pad(y, (left, n - len(y) - left))


def load_audio(path):
    """Read any wav as 16 kHz mono float32, fixed to 3.0 s."""
    y, _ = librosa.load(path, sr=C.SR, mono=True, res_type="polyphase")  # scipy resampler: no soxr DLL needed
    return fix_length(y.astype(np.float32))


def mel_filterbank():
    """The librosa mel matrix (64, 513). Saved to mel_fb.npy so the demo can skip librosa."""
    return librosa.filters.mel(sr=C.SR, n_fft=C.N_FFT, n_mels=C.N_MELS).astype(np.float32)


def fix_frames(m, n=C.N_FRAMES):
    """Crop or pad (with the clip's minimum dB) the time axis to exactly n frames."""
    if m.shape[1] >= n:
        return m[:, :n]
    return np.pad(m, ((0, 0), (0, n - m.shape[1])), constant_values=m.min())


def log_mel(y):
    """3 s waveform -> (64, 128) log-mel in dB (power 2, ref 1.0, top_db 80)."""
    S = librosa.feature.melspectrogram(
        y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP, n_mels=C.N_MELS,
        power=2.0, center=True, pad_mode="constant")
    db = librosa.power_to_db(S, ref=1.0, top_db=C.TOP_DB)
    return fix_frames(db).astype(np.float32)


def file_to_logmel(path):
    return log_mel(load_audio(path))

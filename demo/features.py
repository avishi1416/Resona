"""Log-mel features with NUMPY ONLY, identical to resona/features.py (librosa).

STFT: periodic Hann window, center=True with constant (zero) padding, power 2, then the saved
librosa mel matrix (mel_fb.npy), then power_to_db(ref=1.0, amin=1e-10, top_db=80).
tests/test_demo.py checks this against librosa.
"""
import numpy as np

SR, N_FFT, HOP, N_FRAMES, TOP_DB = 16000, 1024, 375, 128, 80.0
WINDOW = int(SR * 3.0)  # 3-second windows, like training


def fix_length(y, n=WINDOW):
    """Zero-pad (centred) or centre-crop to n samples (same rule as training)."""
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    left = (n - len(y)) // 2
    return np.pad(y, (left, n - len(y) - left))


def power_spectrogram(y):
    """|STFT|^2, shape (513, frames). Matches librosa.stft(center=True, pad_mode='constant')."""
    y = np.pad(y.astype(np.float64), N_FFT // 2)
    n_frames = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann
    return (np.abs(np.fft.rfft(y[idx] * hann, axis=1)) ** 2).T


def log_mel(y, mel_fb):
    """3 s waveform -> (64, 128) log-mel in dB."""
    db = 10.0 * np.log10(np.maximum(1e-10, mel_fb @ power_spectrogram(y)))
    db = np.maximum(db, db.max() - TOP_DB)
    if db.shape[1] < N_FRAMES:
        db = np.pad(db, ((0, 0), (0, N_FRAMES - db.shape[1])), constant_values=db.min())
    return db[:, :N_FRAMES].astype(np.float32)


def windows(y):
    """Split audio into 3 s windows. The last partial window is padded (centred, as in training)."""
    n = max(1, int(np.ceil(len(y) / WINDOW)))
    return [fix_length(y[i * WINDOW:(i + 1) * WINDOW]) for i in range(n)]

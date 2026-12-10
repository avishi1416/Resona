"""Stage 1: find the datasets, split CREMA-D by actor, extract log-mels, save arrays.

Outputs in <WORK>/data:
  X_train.npy / y_train.npy / actor_train.npy   (same for val, test, ravdess)
  split.json      which CREMA-D actors are in train / val / test
  norm_stats.npy  (2, 64): per-mel-band mean and std, computed on TRAIN only
  mel_fb.npy      (64, 513) librosa mel filterbank (used by the demo)
"""
import json
import os
import re
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from . import config as C
from . import features

# CREMA-D: 1001_DFA_ANG_XX.wav -> actor 1001, emotion ANG
CREMA_RE = re.compile(r"^(\d{4})_[A-Z]{3}_(ANG|DIS|FEA|HAP|NEU|SAD)_[A-Z]+\.wav$", re.I)
CREMA_LABELS = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}

# RAVDESS: modality-channel-emotion-intensity-statement-repetition-actor.wav
RAV_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.wav$", re.I)
# 02 calm and 08 surprised are dropped (no CREMA-D equivalent)
RAV_LABELS = {"01": 4, "03": 3, "04": 5, "05": 0, "06": 2, "07": 1}


def parse_crema(name):
    """Return (actor, label) for a CREMA-D file name, else None."""
    m = CREMA_RE.match(name)
    return (int(m.group(1)), CREMA_LABELS[m.group(2).upper()]) if m else None


def parse_ravdess(name):
    """Return (actor, label) for a RAVDESS audio-only speech file, else None."""
    m = RAV_RE.match(name)
    if not m:
        return None
    modality, channel, emotion = m.group(1), m.group(2), m.group(3)
    if modality != "03" or channel != "01" or emotion not in RAV_LABELS:
        return None
    return int(m.group(7)), RAV_LABELS[emotion]


def discover(root=C.INPUT):
    """Scan root recursively for .wav files and sort them into CREMA-D and RAVDESS lists.

    Each list holds (path, actor, label). Files are de-duplicated by name because some Kaggle
    uploads contain the same audio twice (e.g. RAVDESS has two copies of every actor folder).
    """
    crema, rav, seen = [], [], set()
    for dirpath, _, files in os.walk(root, followlinks=True):
        for f in sorted(files):
            if not f.lower().endswith(".wav") or f.lower() in seen:
                continue
            for parser, out in ((parse_crema, crema), (parse_ravdess, rav)):
                hit = parser(f)
                if hit:
                    seen.add(f.lower())
                    out.append((os.path.join(dirpath, f), *hit))
                    break
    crema.sort(key=lambda t: os.path.basename(t[0]))
    rav.sort(key=lambda t: os.path.basename(t[0]))
    return crema, rav


def split_actors(actors, seed=C.SPLIT_SEED):
    """Shuffle unique actors with a fixed seed and cut them into train/val/test.

    With all 91 CREMA-D actors this gives exactly 64/13/14. With fewer actors (synthetic tests)
    the same proportions are used.
    """
    actors = sorted(set(int(a) for a in actors))
    n = len(actors)
    total = sum(C.SPLIT_SIZES)
    n_val = max(1, round(n * C.SPLIT_SIZES[1] / total))
    n_test = max(1, round(n * C.SPLIT_SIZES[2] / total))
    order = np.random.default_rng(seed).permutation(actors).tolist()
    split = {"test": sorted(order[:n_test]),
             "val": sorted(order[n_test:n_test + n_val]),
             "train": sorted(order[n_test + n_val:])}
    a, b, c = (set(split[k]) for k in ("train", "val", "test"))
    assert not (a & b or a & c or b & c), "an actor appears in two splits"
    return split


def _safe_logmel(path):
    try:
        return features.file_to_logmel(path)
    except Exception as e:  # a few public files are corrupt/empty: skip them, don't crash
        print(f"  skipping unreadable file {path}: {e}")
        return None


def extract(items, n_jobs=-1):
    """Compute log-mels for (path, actor, label) items in parallel. Returns X, y, actor."""
    mels = Parallel(n_jobs=n_jobs)(delayed(_safe_logmel)(p) for p, _, _ in items)
    keep = [i for i, m in enumerate(mels) if m is not None]
    X = np.stack([mels[i] for i in keep]).astype(np.float32)
    y = np.array([items[i][2] for i in keep], dtype=np.int64)
    actor = np.array([items[i][1] for i in keep], dtype=np.int64)
    return X, y, actor


def build(input_root=C.INPUT, out=C.DATA):
    """Run all of Stage 1 and save the arrays."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    crema, rav = discover(input_root)
    C.log(f"found {len(crema)} CREMA-D and {len(rav)} RAVDESS speech files under {input_root}")
    if not crema or not rav:
        raise RuntimeError(f"Need both CREMA-D and RAVDESS .wav files under {input_root} "
                           f"(found {len(crema)} CREMA-D, {len(rav)} RAVDESS). Attach both datasets.")

    split = split_actors([a for _, a, _ in crema])
    (out / "split.json").write_text(json.dumps(split, indent=1))
    C.log(f"actor split train/val/test = {[len(split[k]) for k in ('train', 'val', 'test')]}")

    sets = {k: [it for it in crema if it[1] in set(split[k])] for k in ("train", "val", "test")}
    sets["ravdess"] = rav
    for name, items in sets.items():
        X, y, actor = extract(items)
        np.save(out / f"X_{name}.npy", X)
        np.save(out / f"y_{name}.npy", y)
        np.save(out / f"actor_{name}.npy", actor)
        C.log(f"{name}: X {X.shape}, class counts {np.bincount(y, minlength=C.N_CLASSES).tolist()}")

    Xtr = np.load(out / "X_train.npy")
    stats = np.stack([Xtr.mean(axis=(0, 2)), Xtr.std(axis=(0, 2)) + 1e-6]).astype(np.float32)
    np.save(out / "norm_stats.npy", stats)
    np.save(out / "mel_fb.npy", features.mel_filterbank())
    return split


# ---------- loading helpers used by every later stage ----------

def load(name, data=C.DATA, normalised=True):
    """Load one split as (X[N,1,64,128] float32, y, actor). Normalised with train stats."""
    data = Path(data)
    X = np.load(data / f"X_{name}.npy")
    if normalised:
        X = normalise(X, np.load(data / "norm_stats.npy"))
    return X[:, None], np.load(data / f"y_{name}.npy"), np.load(data / f"actor_{name}.npy")


def normalise(X, stats):
    """Per-mel-band standardisation: (x - mean_band) / std_band."""
    return ((X - stats[0][:, None]) / stats[1][:, None]).astype(np.float32)


# ---------- fake datasets so the pipeline can be tested without the real audio ----------

def make_fake_dataset(root, n_crema_actors=14, n_rav_actors=4, seed=0):
    """Write tiny fake CREMA-D and RAVDESS wav files with real-looking names.

    Each emotion gets a different tone pitch plus noise, so models can learn something.
    Includes files that must be ignored (calm, surprised, video modality, duplicates).
    """
    import soundfile as sf
    rng = np.random.default_rng(seed)
    root = Path(root)

    def tone(label, sr, seconds):
        t = np.arange(int(sr * seconds)) / sr
        f0 = 150 + 60 * label
        y = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(2 * np.pi * 2.5 * f0 * t)
        return (y + 0.05 * rng.standard_normal(len(t))).astype(np.float32)

    codes = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
    crema_dir = root / "cremad" / "AudioWAV"
    crema_dir.mkdir(parents=True, exist_ok=True)
    for a in range(1001, 1001 + n_crema_actors):
        for label, code in enumerate(codes):
            for sent in ("DFA", "IEO", "TIE"):
                sf.write(crema_dir / f"{a}_{sent}_{code}_XX.wav",
                         tone(label, 16000, rng.uniform(1.5, 3.5)), 16000)

    rav_codes = {"01": 4, "02": 4, "03": 3, "04": 5, "05": 0, "06": 2, "07": 1, "08": 3}
    for copy in ("Actor_dir", "audio_speech_actors_01-24"):  # duplicate copy must be de-duplicated
        for a in range(1, n_rav_actors + 1):
            d = root / "ravdess" / copy / f"Actor_{a:02d}"
            d.mkdir(parents=True, exist_ok=True)
            for emo, label in rav_codes.items():
                for rep in ("01", "02"):
                    sf.write(d / f"03-01-{emo}-01-01-{rep}-{a:02d}.wav",
                             tone(label, 48000, rng.uniform(2.5, 4.0)), 48000)
            sf.write(d / f"01-01-05-01-01-01-{a:02d}.wav", tone(0, 48000, 1.0), 48000)  # video: ignored
    return root

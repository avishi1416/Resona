import json

import numpy as np

from resona import config as C, data


def test_parse_names():
    assert data.parse_crema("1001_DFA_ANG_XX.wav") == (1001, 0)
    assert data.parse_crema("1091_IEO_SAD_HI.wav") == (1091, 5)
    assert data.parse_crema("03-01-05-01-01-01-12.wav") is None
    assert data.parse_ravdess("03-01-05-01-01-01-12.wav") == (12, 0)   # angry
    assert data.parse_ravdess("03-01-07-01-01-01-12.wav") == (12, 1)   # disgust
    assert data.parse_ravdess("03-01-02-01-01-01-12.wav") is None      # calm dropped
    assert data.parse_ravdess("03-01-08-01-01-01-12.wav") is None      # surprised dropped
    assert data.parse_ravdess("01-01-05-01-01-01-12.wav") is None      # video modality
    assert data.parse_ravdess("03-02-05-01-01-01-12.wav") is None      # song channel


def test_split_91_actors():
    split = data.split_actors(range(1001, 1092))
    assert [len(split[k]) for k in ("train", "val", "test")] == [64, 13, 14]
    assert split == data.split_actors(range(1001, 1092))  # deterministic


def test_build_outputs(built_data):
    out, split = built_data
    assert json.loads((out / "split.json").read_text()) == split
    actors = {}
    for name in ("train", "val", "test", "ravdess"):
        X, y, a = data.load(name, normalised=False)
        assert X.shape[1:] == (1, C.N_MELS, C.N_FRAMES) and X.dtype == np.float32
        assert len(X) == len(y) == len(a)
        actors[name] = set(a.tolist())
    assert not (actors["train"] & actors["val"] or actors["train"] & actors["test"]
                or actors["val"] & actors["test"])
    # 4 fake RAVDESS actors x 6 kept emotions x 2 reps; calm/surprised/video/duplicates dropped
    assert len(data.load("ravdess")[1]) == 48
    stats = np.load(out / "norm_stats.npy")
    assert stats.shape == (2, C.N_MELS)
    Xn = data.load("train")[0]
    assert abs(Xn.mean()) < 1e-3 and abs(Xn.std() - 1) < 0.05
    assert np.load(out / "mel_fb.npy").shape == (C.N_MELS, C.N_FFT // 2 + 1)

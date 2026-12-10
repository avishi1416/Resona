import numpy as np
import torch

from resona import config as C, data, train
from resona.augment import augment, spec_augment, time_shift


def test_augment_shapes_and_masks():
    x = torch.ones(8, 1, C.N_MELS, C.N_FRAMES)
    assert augment(x).shape == x.shape
    m = spec_augment(x)
    assert m.min() == 0 and m.max() == 1          # some cells masked, the rest untouched
    s = time_shift(torch.arange(C.N_FRAMES).float().expand(4, 1, C.N_MELS, C.N_FRAMES))
    assert s.shape == (4, 1, C.N_MELS, C.N_FRAMES)


def test_fraction_indices_stratified_and_fixed():
    y = np.repeat(np.arange(6), 40)
    a, b = train.fraction_indices(y, 0.25), train.fraction_indices(y, 0.25)
    assert np.array_equal(a, b)
    assert np.bincount(y[a]).tolist() == [10] * 6
    assert len(train.fraction_indices(y, 1.0)) == len(y)


def test_metrics_known_case():
    m = train.metrics(np.array([0, 0, 1, 1, 2, 3, 4, 5]), np.array([0, 1, 1, 1, 2, 3, 4, 5]))
    assert abs(m["uar"] - (0.5 + 5) / 6) < 1e-9 and m["wa"] == 7 / 8
    assert len(m["recall"]) == 6 and np.array(m["cm"]).shape == (6, 6)


def test_train_loop_runs(built_data):
    Xtr, ytr, _ = data.load("train")
    Xva, yva, _ = data.load("val")
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(C.N_MELS * C.N_FRAMES, 6))
    model, hist = train.train_model(model, Xtr, ytr, Xva, yva, aug=True, seed=0, epochs=2)
    assert 1 <= len(hist) <= 2
    assert 0 <= train.evaluate(model, Xva, yva)["uar"] <= 1

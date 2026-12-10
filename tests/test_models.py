import json

import pytest
import torch

from resona import config as C, experiment
from resona.models import MODEL_NAMES, build_model, count_params


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_and_size(name):
    model = build_model(name).eval()
    assert count_params(model) < 2_000_000
    assert model(torch.randn(3, 1, C.N_MELS, C.N_FRAMES)).shape == (3, C.N_CLASSES)


def test_hooks_for_figures():
    assert isinstance(build_model("cnn").last_conv, torch.nn.Conv2d)
    crnn = build_model("crnn_gru").eval()
    crnn(torch.randn(2, 1, C.N_MELS, C.N_FRAMES))
    assert crnn.attention.last_weights.shape == (2, C.N_FRAMES)


def test_baseline_and_selection(built_data):
    top2 = experiment.run_baseline()
    assert len(top2) == 2 and len(set(top2)) == 2
    assert json.loads((C.RESULTS / "selection.json").read_text())["top2"] == top2
    assert len(experiment.done_ids(experiment.BASELINE_CSV)) == len(experiment.BASELINE_CONFIGS)
    experiment.run_baseline()  # resuming must not add rows
    assert len(experiment.done_ids(experiment.BASELINE_CSV)) == len(experiment.BASELINE_CONFIGS)

import numpy as np
import torch

from resona import config as C, gan


def test_shapes():
    G, D = gan.Generator().eval(), gan.Discriminator()
    y = torch.arange(6)
    x = G(torch.randn(6, C.LATENT), y)
    assert x.shape == (6, 1, C.N_MELS, C.N_FRAMES) and x.abs().max() <= 1
    assert D(x, y).shape == (6,)


def test_scaling_roundtrip():
    X = np.random.randn(10, 1, 4, 4).astype(np.float32)
    mm = np.array([X.min(), X.max()])
    assert np.allclose(gan.from_unit(gan.to_unit(X, mm), mm), X, atol=1e-5)


def test_run_gans(built_data):
    gan.run_gans()
    for frac in C.FRACTIONS:
        assert (C.FIGURES / f"gan_samples_{gan.tag(frac)}.png").exists()
        G, mm = gan.load_generator(frac)
        X = gan.generate(G, np.array([0, 3, 5]), mm)
        assert X.shape == (3, 1, C.N_MELS, C.N_FRAMES) and X.dtype == np.float32
        assert mm[0] - 1e-4 <= X.min() and X.max() <= mm[1] + 1e-4

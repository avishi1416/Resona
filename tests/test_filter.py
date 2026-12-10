import numpy as np

from resona import config as C, filter_gan, gan


def test_synth_labels_half_of_real():
    y = np.repeat(np.arange(6), [10, 20, 10, 10, 10, 4])
    assert np.bincount(filter_gan.synth_labels(y)).tolist() == [5, 10, 5, 5, 5, 2]


def test_run_filtering(built_data):
    gan.run_gans()  # reuses checkpoints from test_gan if present
    stats = filter_gan.run_filtering()
    assert stats["threshold"] in C.THRESHOLDS
    assert set(stats["threshold_val_uar"]) == {str(t) for t in C.THRESHOLDS}
    for frac in C.FRACTIONS:
        s = stats["fractions"][gan.tag(frac)]
        assert 0 <= s["n_kept"] <= s["n_generated"] and 0 <= s["real_vs_fake_acc"] <= 1
        Xa, ya = filter_gan.load_synthetic(frac, "all")
        Xf, yf = filter_gan.load_synthetic(frac, "filtered")
        assert len(Xa) == s["n_generated"] and len(Xf) == s["n_kept"]
        assert Xa.shape[1:] == (1, C.N_MELS, C.N_FRAMES)

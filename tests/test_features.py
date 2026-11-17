import numpy as np

from zipfa.features import compute_fbank


def test_shape_is_one_frame_per_10_ms():
    feats = compute_fbank(np.zeros(16000, dtype=np.float32) + 1e-4)
    assert feats.shape == (100, 80)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

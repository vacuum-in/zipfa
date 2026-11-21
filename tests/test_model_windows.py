"""Windowed encoding of long audio (zipfa.model.window_plan) on a real packaged model."""
import os

import numpy as np
import pytest

from zipfa.model import ZipfaModel

MODEL_DIR = os.environ.get("ZIPFA_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="set ZIPFA_MODEL_DIR to a packaged model folder")


def noise(seconds, seed=0):
    return (np.random.RandomState(seed).randn(int(seconds * 16000)) * 0.01).astype(np.float32)


def test_audio_within_one_window_is_unchanged():
    x = noise(12.0)
    whole = ZipfaModel(MODEL_DIR, window_seconds=None).log_probs(x)
    assert np.array_equal(ZipfaModel(MODEL_DIR, window_seconds=30.0).log_probs(x), whole)


@pytest.mark.parametrize("window,context", [(10.0, 2.0), (30.0, 4.0)])
def test_windowed_output_has_the_whole_clip_frame_count(window, context):
    x = noise(65.3, seed=1)
    whole = ZipfaModel(MODEL_DIR, window_seconds=None).log_probs(x)
    lp = ZipfaModel(MODEL_DIR, window_seconds=window, context_seconds=context).log_probs(x)
    assert lp.shape == whole.shape
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-3)


def test_window_must_be_longer_than_both_contexts():
    with pytest.raises(ValueError, match="twice"):
        ZipfaModel(MODEL_DIR, window_seconds=6.0, context_seconds=4.0)


def test_memory_arena_can_be_turned_off():
    x = noise(3.0)
    assert np.array_equal(ZipfaModel(MODEL_DIR, memory_arena=False).log_probs(x), ZipfaModel(MODEL_DIR).log_probs(x))

"""Audio between 40 s and the 120 s limit must align.

The exported ONNX graph stores Zipformer's relative position tables as constants. Exported
with icefall's defaults they cover only ~40 s, and longer audio crashed inside onnxruntime
(Reshape error). tools/patch_icefall.py extends the tables to 121 s before export.
"""
import os

import numpy as np
import pytest

from zipfa.model import MAX_SECONDS, ZipfaModel

MODEL_DIR = os.environ.get("ZIPFA_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="set ZIPFA_MODEL_DIR to a packaged model folder")


@pytest.mark.parametrize("int8", [False, True])
def test_audio_just_under_the_limit_aligns(int8):
    seconds = MAX_SECONDS - 0.5
    samples = (np.random.RandomState(0).randn(int(seconds * 16000)) * 0.01).astype(np.float32)
    model = ZipfaModel(MODEL_DIR, int8=int8)
    assert model.log_probs(samples).shape[0] >= int(seconds / model.frame_shift) - 5
    words = model.align(samples, "a b")
    assert len(words) == 2 and all(0.0 <= w.start <= w.end <= seconds for w in words)

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from zipfa.model import MAX_SECONDS, ZipfaModel

MODEL_DIR = os.environ.get("ZIPFA_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="set ZIPFA_MODEL_DIR to a packaged model folder")


def test_log_probs_shape_and_normalisation():
    lp = ZipfaModel(MODEL_DIR).log_probs(np.zeros(16000, dtype=np.float32))
    assert lp.ndim == 2 and lp.shape[1] in (31, 52)
    assert 44 <= lp.shape[0] <= 50  # one second at 20 ms per frame
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-3)


def test_audio_longer_than_limit_is_rejected():
    samples = np.zeros(int((MAX_SECONDS + 1) * 16000), dtype=np.float32)
    with pytest.raises(ValueError, match="longer than"):
        ZipfaModel(MODEL_DIR).align(samples, "hello")


def test_audio_too_short_for_text_is_rejected():
    with pytest.raises(ValueError):
        ZipfaModel(MODEL_DIR).align(np.zeros(8000, dtype=np.float32), "hello " * 30)


def test_cli_prints_word_timings_and_reports_errors(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(48000, dtype=np.float32), 16000)
    cmd = [sys.executable, "-m", "zipfa.cli", "--model-dir", MODEL_DIR, "--audio", str(path)]
    ok = subprocess.run(cmd + ["--text", "hello world"], capture_output=True, text=True)
    assert ok.returncode == 0
    words = json.loads(ok.stdout)
    assert [w["word"] for w in words] == ["hello", "world"]
    assert set(words[0]) == {"word", "start", "end", "score", "star"}
    assert 0.0 <= words[0]["start"] <= words[0]["end"] <= words[1]["start"] <= words[1]["end"] <= 3.0
    bad = subprocess.run(cmd + ["--text", "..."], capture_output=True, text=True)
    assert bad.returncode == 2
    assert "error" in json.loads(bad.stderr)

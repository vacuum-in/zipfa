import numpy as np
import soundfile as sf

from zipfa.audio import load_audio


def test_resamples_to_16k_and_mixes_to_mono(tmp_path):
    sr = 8000
    t = np.arange(sr) / sr
    stereo = np.stack([0.8 * np.sin(2 * np.pi * 220 * t), np.zeros(sr)], axis=1).astype(np.float32)
    path = tmp_path / "a.wav"
    sf.write(path, stereo, sr)
    x = load_audio(str(path))
    assert x.dtype == np.float32 and x.ndim == 1
    assert abs(len(x) - 16000) <= 2
    assert 0.3 < np.abs(x).max() < 0.5  # mean of a 0.8 sine and silence

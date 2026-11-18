"""Audio loading: any file soundfile can read -> mono float32 at 16 kHz."""
import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE = 16000


def load_audio(path: str) -> np.ndarray:
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != SAMPLE_RATE:
        x = soxr.resample(x, rate, SAMPLE_RATE)
    return np.ascontiguousarray(x, dtype=np.float32)

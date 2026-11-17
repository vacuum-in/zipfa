"""80-dim log-mel filterbank features, same settings as icefall's deployment code."""
import kaldi_native_fbank as knf
import numpy as np

SAMPLE_RATE = 16000


def compute_fbank(samples: np.ndarray) -> np.ndarray:
    """samples: mono float32 in [-1, 1] at 16 kHz. Returns (num_frames, 80) float32,
    one frame per 10 ms."""
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(SAMPLE_RATE, samples.tolist())
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]).astype(np.float32)

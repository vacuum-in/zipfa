import numpy as np

from zipfa.align import forced_align


def test_long_token_sequence_does_not_overflow():
    # More than 127 extended states: the back-pointer walk must not overflow int8.
    rng = np.random.default_rng(0)
    tokens = [int(t) for t in rng.integers(4, 30, size=120)]
    T = 400
    scores = np.log(np.full((T, 31), 1.0 / 31))
    spans = forced_align(scores, tokens, blank=0)
    assert len(spans) == len(tokens)
    assert all(a.end <= b.start for a, b in zip(spans, spans[1:]))

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import numpy as np  # noqa: E402

from concat_cuts import group_durations, speech_span  # noqa: E402


def test_speech_span_trims_quiet_edges_with_margin():
    feats = np.full((300, 80), -15.0, dtype=np.float32)
    feats[100:200] = 0.0  # speech
    assert speech_span(feats, margin=30) == (70, 230)


def test_speech_span_keeps_everything_when_margin_exceeds_edges():
    feats = np.full((50, 80), -15.0, dtype=np.float32)
    feats[10:40] = 0.0
    assert speech_span(feats, margin=30) == (0, 50)


def test_groups_respect_limit_and_keep_order():
    durs = [4.0, 5.0, 6.0, 3.0, 9.0, 2.0, 17.0, 1.0]
    groups = group_durations(durs, max_seconds=16.0)
    assert [i for g in groups for i in g] == list(range(len(durs)))
    for g in groups:
        assert len(g) == 1 or sum(durs[i] for i in g) <= 16.0
    assert groups[0] == [0, 1, 2]


def test_single_long_cut_gets_own_group():
    assert group_durations([20.0, 3.0], max_seconds=16.0) == [[0], [1]]

import numpy as np
import pytest

from zipfa.align import Unit, add_star_scores, forced_align, words_from_units

BLANK, STAR, A, B, C = 0, 2, 4, 5, 6


def scores_for(frames, n_classes=8, hi=-0.01, lo=-9.0):
    s = np.full((len(frames), n_classes), lo)
    for t, tok in enumerate(frames):
        s[t, tok] = hi
    return s


def test_simple_path():
    s = scores_for([BLANK, A, A, BLANK, B, C, C, BLANK])
    spans = forced_align(s, [A, B, C], blank=BLANK)
    assert [(x.token, x.start, x.end) for x in spans] == [(A, 1, 3), (B, 4, 5), (C, 5, 7)]


def test_repeated_token_needs_blank_between():
    s = scores_for([A, A, BLANK, A, BLANK])
    spans = forced_align(s, [A, A], blank=BLANK)
    assert [(x.start, x.end) for x in spans] == [(0, 2), (3, 4)]


def test_too_short_raises():
    with pytest.raises(ValueError):
        forced_align(scores_for([A, B]), [A, B, C], blank=BLANK)
    with pytest.raises(ValueError):
        forced_align(scores_for([A, A]), [A, A], blank=BLANK)


def test_star_takes_unknown_speech_but_not_silence():
    # frames: sil, A, sil, <3 frames of speech that is not in the text: B>, sil, C, sil
    s = scores_for([BLANK, A, BLANK, B, B, B, BLANK, C, BLANK])
    s = add_star_scores(s, blank=BLANK, star=STAR)
    spans = forced_align(s, [A, STAR, C], blank=BLANK)
    assert [(x.token, x.start, x.end) for x in spans] == [(A, 1, 2), (STAR, 3, 6), (C, 7, 8)]


def test_words_from_units():
    WB = 3
    s = scores_for([BLANK, WB, A, B, BLANK, WB, C, C])
    spans = forced_align(s, [WB, A, B, WB, C], blank=BLANK)
    units = [Unit([0], 3, False), Unit([2], 2, False)]
    words = words_from_units(["Ab,", "--", "c"], units, spans, 0.02, 0.01)
    assert (words[0].word, round(words[0].start, 3), round(words[0].end, 3)) == ("Ab,", 0.05, 0.09)
    assert words[1].start is None and words[1].end is None
    assert (round(words[2].start, 3), round(words[2].end, 3)) == (0.13, 0.17)

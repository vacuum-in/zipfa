import subprocess
import sys

import numpy as np
import pytest
import sentencepiece as spm

from zipfa.aligner import align_text, build_units


@pytest.fixture(scope="module")
def sp_cyr(tmp_path_factory):
    d = tmp_path_factory.mktemp("lang")
    subprocess.run([sys.executable, "tools/make_lang.py", "--script", "cyrillic", "--lang-dir", str(d)], check=True)
    sp = spm.SentencePieceProcessor()
    sp.load(str(d / "bpe.model"))
    assert sp.get_piece_size() == 52
    return sp


def test_build_units(sp_cyr):
    words, units, tokens = build_units("Так, iPhone — це", "cyrillic", sp_cyr)
    assert words == ["Так,", "iPhone", "—", "це"]
    assert [(u.words, u.n_tokens, u.star) for u in units] == [([0], 4, False), ([1], 2, True), ([3], 3, False)]
    assert tokens[4:6] == [3, 2]


def test_consecutive_unspellable_words_share_one_wildcard(sp_cyr):
    _, units, tokens = build_units("купив MacBook Pro, 2024 — вчора", "cyrillic", sp_cyr)
    assert [(u.words, u.star) for u in units] == [([0], False), ([1, 2, 3], True), ([5], False)]
    assert tokens.count(2) == 1


def frames_to_scores(frames, vocab=52):
    lp = np.full((len(frames), vocab), -9.0)
    for t, tok in enumerate(frames):
        lp[t, tok] = -0.01
    return lp


def test_align_text_end_to_end(sp_cyr):
    _, _, tokens = build_units("так iPhone це", "cyrillic", sp_cyr)
    yu = sp_cyr.piece_to_id("ю")
    frames = [0] + tokens[:4] + [0, 3, yu, yu, yu, 0] + tokens[6:] + [0]
    out = align_text(frames_to_scores(frames), "так iPhone це", "cyrillic", sp_cyr, frame_shift=0.02, offset=0.0)
    assert [w.word for w in out] == ["так", "iPhone", "це"]
    assert [w.star for w in out] == [False, True, False]
    assert [w.run for w in out] == [None, 0, None]
    assert (round(out[0].start, 2), round(out[0].end, 2)) == (0.04, 0.10)
    assert (round(out[1].start, 2), round(out[1].end, 2)) == (0.14, 0.20)
    assert (round(out[2].start, 2), round(out[2].end, 2)) == (0.24, 0.28)


def test_run_words_get_the_whole_span(sp_cyr):
    text = "так Mac Book це"
    _, _, tokens = build_units(text, "cyrillic", sp_cyr)
    yu = sp_cyr.piece_to_id("ю")
    frames = [0] + tokens[:4] + [0, 3] + [yu] * 6 + [0] + tokens[6:] + [0]
    out = align_text(frames_to_scores(frames), text, "cyrillic", sp_cyr, frame_shift=0.02)
    assert [w.run for w in out] == [None, 0, 0, None]
    assert (out[1].start, out[1].end) == (out[2].start, out[2].end)
    assert (round(out[1].start, 2), round(out[1].end, 2)) == (0.14, 0.26)


def test_nothing_to_align_raises(sp_cyr):
    with pytest.raises(ValueError):
        align_text(np.zeros((10, 52)), "— ...", "cyrillic", sp_cyr)

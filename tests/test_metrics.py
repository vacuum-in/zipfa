import pytest

from zipfa.metrics import cer, edit_distance, signed_errors, utterance_wbe


def test_utterance_wbe():
    ref = [(0.0, 1.0), (1.0, 2.0)]
    hyp = [(0.1, 1.0), (1.0, 2.3)]
    assert utterance_wbe(ref, hyp) == pytest.approx(0.1)


def test_signed_errors_are_hyp_minus_ref():
    assert signed_errors([(0.0, 1.0)], [(0.1, 0.8)]) == pytest.approx([0.1, -0.2])


def test_edit_distance_and_cer():
    assert edit_distance("abcd", "abxd") == 1
    assert edit_distance("ab", "abcd") == 2
    assert cer("abcd", "abxd") == pytest.approx(0.25)
    assert cer("abc", "abc") == 0.0

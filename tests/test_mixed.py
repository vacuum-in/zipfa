import pytest

from zipfa.align import WordTiming
from zipfa.mixed import apply_refined, refine_run, run_window, split_by_letters, star_runs


def flat(pairs):
    return [x for pair in pairs for x in pair]


def wt(word, start, end, run=None):
    return WordTiming(word, start, end, -0.1, run is not None, run)


TIMINGS = [wt("купив", 0.1, 0.5), wt("MacBook", 0.7, 1.5, 0), wt("Pro", 0.7, 1.5, 0),
           wt("—", None, None), wt("і", 1.6, 1.7), wt("iPad", 1.9, 2.3, 1)]


def test_star_runs():
    assert star_runs(TIMINGS) == [[1, 2], [5]]


def test_run_window_is_padded_but_stays_between_neighbours():
    assert run_window(TIMINGS, [1, 2], 3.0) == pytest.approx((0.55, 1.6))
    assert run_window(TIMINGS, [5], 2.4) == pytest.approx((1.75, 2.4))


def test_split_by_letters():
    assert flat(split_by_letters(["ab", "abcd", "!!"], 1.0, 2.4)) == pytest.approx(flat([(1.0, 1.4), (1.4, 2.2), (2.2, 2.4)]))


def test_refine_run_uses_second_model_and_clamps():
    def fake(text):
        assert text == "MacBook Pro"
        return [wt("MacBook", 0.6, 1.2), wt("Pro", 1.25, 1.6)]
    assert flat(refine_run(fake, ["MacBook", "Pro"], (0.7, 1.5))) == pytest.approx(flat([(0.7, 1.2), (1.25, 1.5)]))


def test_refine_run_falls_back_on_error_short_span_or_missing_time():
    def raises(text):
        raise ValueError("too short")
    def missing(text):
        return [wt("A", None, None), wt("bc", 1.0, 1.2)]
    expected = [(1.0, 1.1), (1.1, 1.3)]
    assert flat(refine_run(raises, ["A", "bc"], (1.0, 1.3))) == pytest.approx(flat(expected))
    assert flat(refine_run(missing, ["A", "bc"], (1.0, 1.3))) == pytest.approx(flat(expected))
    def never(text):
        raise AssertionError("must not be called for a 0.1 s span")
    assert flat(refine_run(never, ["A", "bc"], (1.0, 1.1))) == pytest.approx([1.0, 1.0333, 1.0333, 1.1], abs=1e-3)


def test_apply_refined_keeps_star():
    t = [wt("x", 0.0, 1.0, 0), wt("y", 0.0, 1.0, 0)]
    apply_refined(t, [0, 1], [(0.0, 0.4), (0.5, 1.0)])
    assert [(w.start, w.end, w.star) for w in t] == [(0.0, 0.4, True), (0.5, 1.0, True)]

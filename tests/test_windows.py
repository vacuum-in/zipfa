"""The encoder runs over overlapping windows of long audio, so memory grows linearly, not
quadratically, with length. window_plan decides the windows; these tests need no model."""
import pytest

from zipfa.model import window_plan


def out_frames(n_feat):
    return (n_feat - 7) // 2


@pytest.mark.parametrize("n_feat", [7217, 12000, 11999, 3001, 4000])
def test_kept_parts_tile_the_output_exactly(n_feat):
    plan = window_plan(n_feat, window_out=1504, context_out=192)
    assert plan[0][2] == 0 and plan[-1][3] == out_frames(n_feat)
    for (_, _, _, k1), (_, _, k0, _) in zip(plan, plan[1:]):
        assert k0 == k1


@pytest.mark.parametrize("n_feat", [7217, 12000, 11999])
def test_each_window_produces_its_kept_part_with_context(n_feat):
    for f0, f1, k0, k1 in window_plan(n_feat, window_out=1504, context_out=192):
        o0 = f0 // 2
        assert f0 % 2 == 0 and 0 <= f0 < f1 <= n_feat
        n_win = out_frames(f1 - f0)
        assert o0 <= k0 and k1 <= o0 + n_win      # the window covers what it keeps
        assert n_win <= 1504                        # and is no longer than the window
        if k0 > 0:
            assert k0 - o0 == 192                   # full left context
        if k1 < out_frames(n_feat):
            assert o0 + n_win - k1 == 192           # full right context


def test_window_starts_stay_in_phase_with_the_encoder_downsampling():
    for f0, _, _, _ in window_plan(12000, window_out=1504, context_out=192):
        assert (f0 // 2) % 16 == 0


def test_short_input_is_one_window():
    assert window_plan(1000, window_out=1504, context_out=192) == [(0, 1000, 0, out_frames(1000))]

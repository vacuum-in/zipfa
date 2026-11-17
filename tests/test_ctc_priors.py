import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "icefall_extra"))
from ctc_priors import CtcPriors  # noqa: E402


def test_scale_zero_is_a_no_op():
    p = CtcPriors(4, 0.0)
    x = torch.randn(2, 5, 4).log_softmax(-1)
    assert p.adjust(x) is x
    p.accumulate(x, torch.tensor([5, 3]))
    assert p.acc_frames.item() == 0
    p.update()
    assert torch.allclose(p.log_priors, torch.full((4,), -math.log(4)))


def test_accumulate_masks_padding_and_update_normalises():
    p = CtcPriors(2, 0.3)
    lp = torch.tensor([[[0.9, 0.1], [0.9, 0.1], [0.5, 0.5]], [[0.1, 0.9], [0.5, 0.5], [0.5, 0.5]]]).log()
    p.accumulate(lp, torch.tensor([2, 1]))  # valid frames: 2 of utterance 0, 1 of utterance 1
    assert p.acc_frames.item() == 3
    p.update()
    expected = torch.tensor([(0.9 + 0.9 + 0.1) / 3, (0.1 + 0.1 + 0.9) / 3])
    assert torch.allclose(p.log_priors.exp(), expected, atol=1e-6)
    assert p.acc_frames.item() == 0
    adjusted = p.adjust(lp)
    assert torch.allclose(adjusted, lp - 0.3 * expected.log(), atol=1e-6)


def test_saved_state_holds_scale_and_priors_only():
    state = CtcPriors(3, 0.3).state_dict()
    assert sorted(state.keys()) == ["log_priors", "saved_scale"]
    assert abs(float(state["saved_scale"]) - 0.3) < 1e-6

"""Regression test for the cuDNN CTC gradient bug (PROGRESS.md, Task 11).

With int32 CPU targets and all targets <= 256 tokens, torch 2.15 + cuDNN 9.26 sends F.ctc_loss
to cuDNN, which returns the right loss but a wrong gradient. tools/patch_icefall.py casts the
targets to int64 so icefall's CTC losses use the native kernel.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL_PY = (Path(__file__).resolve().parent.parent
            / "third_party/icefall/egs/librispeech/ASR/zipformer/model.py")


def _ctc_grad(device, targets_dtype):
    torch.manual_seed(0)
    T, N, C = 120, 6, 12
    il = torch.tensor([120, 100, 90, 70, 60, 40])
    tl = torch.tensor([20, 18, 15, 12, 10, 6])
    tg = torch.randint(1, C, (int(tl.sum()),))
    logits = torch.randn(N, T, C).to(device).requires_grad_(True)
    loss = F.ctc_loss(logits.log_softmax(-1).permute(1, 0, 2), tg.to(targets_dtype),
                      il.to(targets_dtype), tl.to(targets_dtype), reduction="sum")
    loss.backward()
    return loss.item(), logits.grad.cpu(), il


def test_patched_model_uses_int64_ctc_targets():
    src = MODEL_PY.read_text(encoding="utf8")
    assert src.count("targets=targets.cpu().long(),") == 2
    assert "targets=targets.cpu()," not in src


def test_int64_targets_give_exact_ctc_gradient():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_ref, g_ref, il = _ctc_grad("cpu", torch.int64)
    loss, g, _ = _ctc_grad(device, torch.int64)
    assert abs(loss - loss_ref) < 1e-2 * abs(loss_ref)
    assert torch.allclose(g, g_ref, atol=1e-4)
    for n, L in enumerate(il.tolist()):
        assert float(g[n, L:].abs().sum()) == 0.0  # padded frames get no gradient

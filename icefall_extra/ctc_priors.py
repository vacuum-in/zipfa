"""Label priors for CTC training and alignment.

Method: Huang et al., "Less peaky and more accurate CTC forced alignment by
label priors" (2024). During training the CTC loss is computed on
`log_probs - scale * log_priors`. Priors start uniform and are re-estimated
at the end of every epoch from the model's own average posteriors.
scale == 0.0 turns every method into a no-op (standard CTC).
"""
import math

import torch
import torch.nn as nn


class CtcPriors(nn.Module):
    def __init__(self, vocab_size: int, scale: float = 0.0):
        super().__init__()
        self.scale = float(scale)
        # Saved in checkpoints so that export can read the scale used in training.
        self.register_buffer("saved_scale", torch.tensor(float(scale)))
        self.register_buffer(
            "log_priors", torch.full((vocab_size,), -math.log(vocab_size))
        )
        self.register_buffer(
            "acc_sum", torch.zeros(vocab_size, dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "acc_frames", torch.zeros((), dtype=torch.float64), persistent=False
        )

    def adjust(self, log_probs: torch.Tensor) -> torch.Tensor:
        """(N, T, C) log-probs -> (N, T, C) scores used by the CTC loss."""
        if self.scale == 0.0:
            return log_probs
        return log_probs - self.scale * self.log_priors.to(log_probs.dtype)

    @torch.no_grad()
    def accumulate(self, log_probs: torch.Tensor, lens: torch.Tensor) -> None:
        """Add the posteriors of the valid frames of one batch to the statistics."""
        if self.scale == 0.0:
            return
        T = log_probs.size(1)
        mask = torch.arange(T, device=log_probs.device)[None, :] < lens.to(
            log_probs.device
        )[:, None]
        probs = log_probs.detach().float().exp() * mask.unsqueeze(-1)
        self.acc_sum += probs.sum(dim=(0, 1)).double()
        self.acc_frames += mask.sum().double()

    @torch.no_grad()
    def update(self) -> None:
        """Replace log_priors by the statistics gathered so far, then reset them."""
        if self.scale == 0.0 or self.acc_frames.item() == 0:
            return
        priors = (self.acc_sum / self.acc_frames).clamp(min=1e-8)
        priors = priors / priors.sum()
        self.log_priors.copy_(priors.log().to(self.log_priors.dtype))
        self.acc_sum.zero_()
        self.acc_frames.zero_()

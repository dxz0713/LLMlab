"""One-step training helpers and token-level evaluation metrics."""

from __future__ import annotations

import torch
from torch import nn

from .data import gpt_inputs_and_labels


def token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy only at positions whose label is not -100."""

    # TODO: compute argmax accuracy only where labels != -100.
    raise NotImplementedError


def bert_train_step(
    model: nn.Module,
    corrupted_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run one masked-language-model update."""

    # TODO: zero grad, MLM forward/loss/backward, clip, step, return metrics.
    raise NotImplementedError


def gpt_train_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run one causal next-token-prediction update."""

    # TODO: shift targets, causal forward/loss/backward, clip, step, metrics.
    raise NotImplementedError

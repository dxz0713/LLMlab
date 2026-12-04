"""Multi-head self-attention with explicit padding and causal masks."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def causal_mask(sequence_length: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return a lower-triangular boolean mask of shape ``(1, 1, T, T)``."""

    # TODO: return a (1,1,T,T) lower-triangular boolean mask.
    raise NotImplementedError


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax(QK^T/sqrt(d))V; True mask entries are visible."""

    # TODO: compute masked softmax(QK^T/sqrt(d))V without all-mask NaNs.
    raise NotImplementedError


class MultiHeadSelfAttention(nn.Module):
    """Self-attention used by both the bidirectional and causal models."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        # TODO: validate dimensions and define joint QKV plus output projections.
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # TODO: split heads, combine padding/causal masks, attend, merge heads.
        raise NotImplementedError

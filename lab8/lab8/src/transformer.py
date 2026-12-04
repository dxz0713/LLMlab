"""Shared Transformer block for the tiny BERT and GPT models."""

from __future__ import annotations

import torch
from torch import nn

from .attention import MultiHeadSelfAttention


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with attention and feed-forward sublayers."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # TODO: define two LayerNorms, self-attention, and GELU feed-forward net.
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # TODO: implement pre-norm residual attention and feed-forward sublayers.
        raise NotImplementedError

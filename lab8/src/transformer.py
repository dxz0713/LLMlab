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
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attended = self.attention(
            self.norm1(x), attention_mask, causal=causal, need_weights=need_weights
        )
        if isinstance(attended, tuple):
            attn_out, weights = attended
        else:
            attn_out, weights = attended, None

        x = x + attn_out
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)  # keep padding positions at zero

        x = x + self.feed_forward(self.norm2(x))
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)

        if need_weights:
            return x, weights
        return x

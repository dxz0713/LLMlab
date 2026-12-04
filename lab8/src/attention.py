"""Multi-head self-attention with explicit padding and causal masks."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def causal_mask(sequence_length: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Return a lower-triangular boolean mask of shape ``(1, 1, T, T)``."""

    if not isinstance(sequence_length, int) or sequence_length <= 0:
        raise ValueError("sequence_length must be a positive integer")
    # Lab5's additive -inf mask becomes True=visible here.
    return torch.tril(torch.ones((1, 1, sequence_length, sequence_length), device=device)).bool()


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax(QK^T/sqrt(d))V; True mask entries are visible."""

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key and value must be 4-D (N, H, T, d)")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query/key depth mismatch")
    if key.shape[-2] != value.shape[-2] or key.shape[:-2] != value.shape[:-2]:
        raise ValueError("key/value sequence or batch/head shape mismatch")
    if query.shape[:-2] != key.shape[:-2]:
        raise ValueError("query/key batch/head shape mismatch")

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if attention_mask is not None:
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be boolean")
        try:
            scores = scores.masked_fill(~attention_mask, float("-inf"))
        except RuntimeError as exc:  # non-broadcastable mask
            raise ValueError("attention_mask is not broadcastable to the score shape") from exc
        # A fully masked query must produce exactly zero, not NaN.
        has_key = attention_mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~has_key, 0.0)
    else:
        has_key = None

    weights = F.softmax(scores, dim=-1)
    if has_key is not None:
        weights = weights * has_key
    if dropout_p > 0.0 and training:
        weights = F.dropout(weights, p=dropout_p, training=True)
    output = torch.matmul(weights, value)

    return output, weights


class MultiHeadSelfAttention(nn.Module):
    """Self-attention used by both the bidirectional and causal models."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model and num_heads must be positive and divisible")

        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = d_model // num_heads
        # Joint QKV projection, as required by the lab interface.
        self.qkv = nn.Linear(d_model, 3 * d_model)
        # No bias: a fully masked (padding) query must give an exactly zero output.
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must be (N, T, d_model)")
        batch, seq_len, _ = x.shape

        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each: (N, H, T, head_dim)

        mask: torch.Tensor | None = None
        if causal:
            mask = causal_mask(seq_len, device=x.device)
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != (batch, seq_len):
                raise ValueError("attention_mask must be (N, T)")
            if attention_mask.dtype != torch.bool:
                raise ValueError("attention_mask must be boolean")
            # Hide padded keys, and make padded queries fully masked so their
            # weights, context and output are exactly zero.
            key_mask = attention_mask[:, None, None, :]  # (N, 1, 1, T)
            query_mask = attention_mask[:, None, :, None]  # (N, 1, T, 1)
            pad_mask = key_mask & query_mask  # (N, 1, T, T)
            mask = pad_mask if mask is None else (mask & pad_mask)

        context, weights = scaled_dot_product_attention(
            q,
            k,
            v,
            mask,
            dropout_p=self.dropout,
            training=self.training,
        )
        merged = context.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        output = self.out_proj(merged)
        if need_weights:
            return output, weights
        return output

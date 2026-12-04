"""Tiny BERT-style encoder and GPT-style causal decoder."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .data import gpt_inputs_and_labels
from .transformer import TransformerBlock


def init_transformer_weights(module: nn.Module) -> None:
    """Small-normal initialization used by BERT/GPT-style Transformers."""

    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class TokenPositionEmbedding(nn.Module):
    """Learned token plus absolute-position embeddings."""

    def __init__(self, vocab_size: int, d_model: int, max_length: int, pad_id: int):
        super().__init__()
        # TODO: validate dimensions and create token/position embeddings.
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # TODO: validate length and add learned token and position embeddings.
        raise NotImplementedError


class TinyBERT(nn.Module):
    """Bidirectional Transformer encoder trained with masked-language modeling."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        max_length: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        # TODO: build embeddings, bidirectional blocks, final norm, tied MLM head.
        raise NotImplementedError

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # TODO: infer padding mask and run blocks with causal=False.
        raise NotImplementedError

    def loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # TODO: validate labels and compute MLM cross-entropy at non--100 targets.
        raise NotImplementedError


class TinyGPT(nn.Module):
    """Causal Transformer decoder trained to predict the next token."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        max_length: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        # TODO: build embeddings, causal blocks, final norm, tied LM head.
        raise NotImplementedError

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # TODO: infer padding mask and run blocks with causal=True.
        raise NotImplementedError

    def loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        # TODO: shift labels and compute causal language-model cross-entropy.
        raise NotImplementedError

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        do_sample: bool = True,
    ) -> torch.Tensor:
        # TODO: autoregressively append sampled/greedy tokens with temperature/top-k.
        raise NotImplementedError

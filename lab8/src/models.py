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
        if vocab_size <= 0 or d_model <= 0 or max_length <= 0:
            raise ValueError("vocab_size, d_model and max_length must be positive")
        if not 0 <= pad_id < vocab_size:
            raise ValueError("pad_id out of range")

        self.max_length = max_length
        self.token = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position = nn.Embedding(max_length, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be (N, T)")
        if input_ids.size(-1) > self.max_length:
            raise ValueError("sequence length exceeds max_length")

        positions = torch.arange(input_ids.size(-1), device=input_ids.device)
        return self.token(input_ids) + self.position(positions)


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
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.pad_id = pad_id
        self.max_length = max_length
        self.embedding = TokenPositionEmbedding(vocab_size, d_model, max_length, pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.mlm_head = nn.Linear(d_model, vocab_size, bias=True)
        self.mlm_head.weight = self.embedding.token.weight  # tied weights

        self.apply(init_transformer_weights)
        with torch.no_grad():
            self.embedding.token.weight[pad_id].zero_()

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask, causal=False)
        return self.mlm_head(self.final_norm(x))

    def loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        if not (labels != -100).any():
            raise ValueError("labels contain no valid MLM target")

        logits = self.forward(input_ids, attention_mask)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
        )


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
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.pad_id = pad_id
        self.max_length = max_length
        self.embedding = TokenPositionEmbedding(vocab_size, d_model, max_length, pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.token.weight  # tied weights

        self.apply(init_transformer_weights)
        with torch.no_grad():
            self.embedding.token.weight[pad_id].zero_()

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_id)
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, attention_mask, causal=True)
        return self.lm_head(self.final_norm(x))

    def loss(self, input_ids: torch.Tensor) -> torch.Tensor:
        inputs, labels, attention_mask = gpt_inputs_and_labels(input_ids, self.pad_id)
        if not (labels != -100).any():
            raise ValueError("input_ids contain no valid next-token target")

        logits = self.forward(inputs, attention_mask)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
        )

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
        if prompt_ids.ndim != 2 or prompt_ids.size(-1) == 0:
            raise ValueError("prompt_ids must be (N, T) with T > 0")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")

        was_training = self.training
        self.eval()
        try:
            sequence = prompt_ids.clone()
            for _ in range(max_new_tokens):
                context = sequence[:, -self.max_length :]
                logits = self.forward(context)[:, -1, :] / temperature

                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))

                probabilities = F.softmax(logits, dim=-1)
                if do_sample:
                    next_token = torch.multinomial(probabilities, num_samples=1)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)

                sequence = torch.cat((sequence, next_token), dim=-1)
                if eos_id is not None and bool((next_token == eos_id).all()):
                    break
        finally:
            self.train(was_training)

        return sequence

"""Objective-specific batch construction for BERT and GPT."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def mask_tokens(
    input_ids: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    special_token_ids: Iterable[int],
    mlm_probability: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply BERT's 80/10/10 masking rule.

    Returns corrupted IDs, labels with -100 at unselected positions, and the
    boolean selected-position mask.
    """

    # TODO: exclude special tokens, sample MLM targets, and apply 80/10/10.
    raise NotImplementedError


def gpt_inputs_and_labels(
    input_ids: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift one token to create causal-LM inputs, labels, and valid mask."""

    # TODO: shift labels one token left and ignore padding targets.
    raise NotImplementedError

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

    if input_ids.ndim != 2:
        raise ValueError("input_ids must be (N, T)")
    if not 0.0 <= mlm_probability <= 1.0:
        raise ValueError("mlm_probability must be in [0, 1]")
    if vocab_size <= 0 or not 0 <= mask_token_id < vocab_size:
        raise ValueError("invalid vocab_size or mask_token_id")

    special = set(special_token_ids)
    if special:
        eligible = ~torch.isin(
            input_ids, torch.tensor(sorted(special), dtype=input_ids.dtype, device=input_ids.device)
        )
    else:
        eligible = torch.ones_like(input_ids, dtype=torch.bool)

    choose = torch.rand(input_ids.shape, generator=generator, device=input_ids.device) < mlm_probability
    selected = eligible & choose

    labels = torch.full_like(input_ids, -100)
    labels[selected] = input_ids[selected]
    corrupted = input_ids.clone()

    rows, cols = selected.nonzero(as_tuple=True)
    if rows.numel():
        draw = torch.rand(rows.numel(), generator=generator, device=input_ids.device)
        to_mask = draw < 0.8
        to_random = (draw >= 0.8) & (draw < 0.9)

        corrupted[rows[to_mask], cols[to_mask]] = mask_token_id
        random_ids = torch.randint(
            0, vocab_size, (int(to_random.sum()),), generator=generator, device=input_ids.device
        )
        corrupted[rows[to_random], cols[to_random]] = random_ids

    return corrupted, labels, selected


def gpt_inputs_and_labels(
    input_ids: torch.Tensor,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift one token to create causal-LM inputs, labels, and valid mask."""

    if input_ids.ndim != 2:
        raise ValueError("input_ids must be (N, T)")
    if input_ids.size(-1) < 2:
        raise ValueError("input_ids needs T >= 2 for next-token targets")

    inputs = input_ids[:, :-1].clone()
    labels = input_ids[:, 1:].clone()
    labels = labels.masked_fill(labels == pad_id, -100)
    valid = inputs.ne(pad_id)
    return inputs, labels, valid

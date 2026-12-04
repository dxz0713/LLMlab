"""One-step training helpers and token-level evaluation metrics."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .data import gpt_inputs_and_labels


def token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy only at positions whose label is not -100."""

    if logits.ndim < 2 or logits.shape[:-1] != labels.shape:
        raise ValueError("logits.shape[:-1] must equal labels.shape")
    valid = labels != -100
    if not valid.any():
        raise ValueError("labels contain no valid target")

    predictions = logits.argmax(dim=-1)
    correct = (predictions == labels) & valid
    return float(correct.sum()) / float(valid.sum())


def bert_train_step(
    model: nn.Module,
    corrupted_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run one masked-language-model update."""

    model.train()
    optimizer.zero_grad()

    logits = model(corrupted_ids, attention_mask)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
    )
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "accuracy": token_accuracy(logits.detach(), labels),
        "grad_norm": float(grad_norm),
    }


def gpt_train_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run one causal next-token-prediction update."""

    model.train()
    optimizer.zero_grad()

    inputs, labels, attention_mask = gpt_inputs_and_labels(
        input_ids, getattr(model, "pad_id", 0)
    )
    logits = model(inputs, attention_mask)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
    )
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "accuracy": token_accuracy(logits.detach(), labels),
        "grad_norm": float(grad_norm),
    }

import pytest
import torch

from src.models import TinyBERT, TinyGPT
from src.training import bert_train_step, gpt_train_step, token_accuracy


def changed(before, model):
    return any(not torch.allclose(old, new) for old, new in zip(before, model.parameters()))


def snapshot(model):
    return [parameter.detach().clone() for parameter in model.parameters()]


def test_token_accuracy_ignores_minus_100_positions():
    logits = torch.tensor([[[0.0, 3.0], [5.0, 0.0], [1.0, 2.0]]])
    labels = torch.tensor([[1, -100, 0]])
    assert token_accuracy(logits, labels) == 0.5


def test_token_accuracy_validates_inputs():
    with pytest.raises(ValueError):
        token_accuracy(torch.randn(1, 2, 3), torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        token_accuracy(torch.randn(1, 2, 3), torch.full((1, 2), -100))


def test_bert_train_step_updates_model_and_returns_metrics():
    torch.manual_seed(0)
    model = TinyBERT(20, 0, d_model=8, num_heads=2, num_layers=1, d_ff=16, max_length=8, dropout=0.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = snapshot(model)
    ids = torch.tensor([[2, 4, 8, 3], [2, 7, 4, 3]])
    labels = torch.tensor([[-100, 7, -100, -100], [-100, -100, 9, -100]])
    stats = bert_train_step(model, ids, labels, ids.ne(0), optimizer)
    assert changed(before, model)
    assert set(stats) == {"loss", "accuracy", "grad_norm"}
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())


def test_gpt_train_step_updates_model_and_returns_metrics():
    torch.manual_seed(0)
    model = TinyGPT(20, 0, d_model=8, num_heads=2, num_layers=1, d_ff=16, max_length=8, dropout=0.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    before = snapshot(model)
    stats = gpt_train_step(model, torch.tensor([[5, 7, 8, 6], [5, 9, 6, 0]]), optimizer)
    assert changed(before, model)
    assert set(stats) == {"loss", "accuracy", "grad_norm"}
    assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())


import pytest
import torch

from src.models import TinyBERT, TinyGPT, TokenPositionEmbedding


def make_bert(dropout=0.0):
    return TinyBERT(20, pad_id=0, d_model=8, num_heads=2, num_layers=1, d_ff=16, max_length=8, dropout=dropout)


def make_gpt(dropout=0.0):
    return TinyGPT(20, pad_id=0, d_model=8, num_heads=2, num_layers=1, d_ff=16, max_length=8, dropout=dropout)


def test_token_position_embedding_shape():
    layer = TokenPositionEmbedding(20, 8, 6, pad_id=0)
    assert layer(torch.tensor([[1, 2, 3], [4, 5, 0]])).shape == (2, 3, 8)


def test_token_position_embedding_rejects_long_or_bad_shape():
    layer = TokenPositionEmbedding(20, 8, 2, pad_id=0)
    with pytest.raises(ValueError):
        layer(torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        layer(torch.ones(3, dtype=torch.long))


def test_bert_output_shape_and_weight_tying():
    model = make_bert()
    logits = model(torch.tensor([[2, 7, 8, 3]]))
    assert logits.shape == (1, 4, 20)
    assert model.mlm_head.weight.data_ptr() == model.embedding.token.weight.data_ptr()


def test_bert_loss_is_finite_and_backpropagates():
    model = make_bert()
    ids = torch.tensor([[2, 4, 8, 3]])
    labels = torch.tensor([[-100, 7, -100, -100]])
    loss = model.loss(ids, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding.token.weight.grad is not None


def test_bert_loss_requires_targets_and_matching_shape():
    model = make_bert()
    ids = torch.tensor([[2, 7, 3]])
    with pytest.raises(ValueError):
        model.loss(ids, torch.full_like(ids, -100))
    with pytest.raises(ValueError):
        model.loss(ids, torch.tensor([[-100, 7]]))


def test_bert_can_use_future_context():
    torch.manual_seed(4)
    model = make_bert().eval()
    first = model(torch.tensor([[2, 7, 8, 9, 3]]))
    second = model(torch.tensor([[2, 7, 8, 10, 3]]))
    assert not torch.allclose(first[:, 1], second[:, 1])


def test_gpt_output_shape_and_weight_tying():
    model = make_gpt()
    logits = model(torch.tensor([[5, 7, 8, 6]]))
    assert logits.shape == (1, 4, 20)
    assert model.lm_head.weight.data_ptr() == model.embedding.token.weight.data_ptr()


def test_gpt_loss_is_finite_and_backpropagates():
    model = make_gpt()
    loss = model.loss(torch.tensor([[5, 7, 8, 6], [5, 9, 6, 0]]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embedding.token.weight.grad is not None


def test_gpt_causal_prefix_is_invariant_to_future_token():
    torch.manual_seed(5)
    model = make_gpt().eval()
    first = model(torch.tensor([[5, 7, 8, 9]]))
    second = model(torch.tensor([[5, 7, 8, 10]]))
    assert torch.allclose(first[:, :3], second[:, :3], atol=1e-6)


def test_generate_greedy_adds_requested_tokens_and_restores_mode():
    model = make_gpt()
    model.train()
    prompt = torch.tensor([[5, 7]])
    generated = model.generate(prompt, 3, do_sample=False)
    assert generated.shape == (1, 5)
    assert torch.equal(generated[:, :2], prompt)
    assert model.training


def test_generate_zero_tokens_returns_prompt():
    model = make_gpt()
    prompt = torch.tensor([[5, 7]])
    assert torch.equal(model.generate(prompt, 0), prompt)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": -1},
        {"max_new_tokens": 1, "temperature": 0.0},
        {"max_new_tokens": 1, "top_k": 0},
    ],
)
def test_generate_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        make_gpt().generate(torch.tensor([[5]]), **kwargs)


def test_models_require_positive_layer_count():
    with pytest.raises(ValueError):
        TinyBERT(20, 0, num_layers=0)
    with pytest.raises(ValueError):
        TinyGPT(20, 0, num_layers=0)


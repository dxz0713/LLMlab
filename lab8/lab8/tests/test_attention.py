import math

import pytest
import torch

from src.attention import MultiHeadSelfAttention, causal_mask, scaled_dot_product_attention
from src.transformer import TransformerBlock


def test_causal_mask_shape_and_values():
    mask = causal_mask(4)
    expected = torch.tensor(
        [[[[True, False, False, False], [True, True, False, False], [True, True, True, False], [True, True, True, True]]]]
    )
    assert mask.shape == (1, 1, 4, 4)
    assert torch.equal(mask, expected)


def test_causal_mask_rejects_non_positive_length():
    with pytest.raises(ValueError):
        causal_mask(0)


def test_scaled_attention_uniform_scores_average_values():
    query = torch.zeros(1, 1, 1, 2)
    key = torch.zeros(1, 1, 2, 2)
    value = torch.tensor([[[[2.0, 4.0], [6.0, 8.0]]]])
    output, weights = scaled_dot_product_attention(query, key, value)
    assert torch.allclose(weights, torch.tensor([[[[0.5, 0.5]]]]))
    assert torch.allclose(output, torch.tensor([[[[4.0, 6.0]]]]))


def test_scaled_attention_mask_hides_keys():
    q = torch.ones(1, 1, 1, 2)
    k = torch.ones(1, 1, 2, 2)
    v = torch.tensor([[[[3.0, 5.0], [100.0, 200.0]]]])
    output, weights = scaled_dot_product_attention(q, k, v, torch.tensor([[[[True, False]]]]))
    assert torch.equal(weights, torch.tensor([[[[1.0, 0.0]]]]))
    assert torch.equal(output, torch.tensor([[[[3.0, 5.0]]]]))


def test_scaled_attention_all_masked_returns_zero_not_nan():
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)
    output, weights = scaled_dot_product_attention(q, k, v, torch.zeros(1, 1, 3, 3, dtype=torch.bool))
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(weights) == 0
    assert torch.isfinite(output).all()


def test_scaled_attention_validates_shapes():
    with pytest.raises(ValueError):
        scaled_dot_product_attention(torch.randn(1, 2, 3), torch.randn(1, 2, 4), torch.randn(1, 2, 4))


def test_multihead_output_and_weight_shapes():
    layer = MultiHeadSelfAttention(12, 3)
    output, weights = layer(torch.randn(2, 5, 12), need_weights=True)
    assert output.shape == (2, 5, 12)
    assert weights.shape == (2, 3, 5, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 3, 5), atol=1e-6)


def test_multihead_causal_weights_are_zero_above_diagonal():
    layer = MultiHeadSelfAttention(8, 2)
    _, weights = layer(torch.randn(1, 4, 8), causal=True, need_weights=True)
    forbidden = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(weights[0, :, forbidden]) == 0


def test_multihead_zeros_padded_query_outputs():
    layer = MultiHeadSelfAttention(8, 2)
    mask = torch.tensor([[True, True, False]])
    output = layer(torch.randn(1, 3, 8), mask)
    assert torch.count_nonzero(output[:, 2]) == 0


@pytest.mark.parametrize("d_model,heads", [(0, 1), (8, 0), (10, 3)])
def test_multihead_rejects_invalid_dimensions(d_model, heads):
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(d_model, heads)


def test_transformer_block_preserves_shape_and_zeros_padding():
    block = TransformerBlock(8, 2, 16, dropout=0.0)
    mask = torch.tensor([[True, True, False]])
    output = block(torch.randn(1, 3, 8), mask)
    assert output.shape == (1, 3, 8)
    assert torch.count_nonzero(output[:, 2]) == 0


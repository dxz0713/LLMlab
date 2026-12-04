import pytest
import torch

from src.data import gpt_inputs_and_labels, mask_tokens


def test_mask_tokens_probability_zero_changes_nothing():
    ids = torch.tensor([[2, 7, 8, 3]])
    corrupted, labels, selected = mask_tokens(ids, 4, 10, [0, 2, 3, 4], 0.0)
    assert torch.equal(corrupted, ids)
    assert torch.equal(labels, torch.full_like(ids, -100))
    assert not selected.any()


def test_mask_tokens_never_selects_special_tokens():
    ids = torch.tensor([[2, 7, 8, 3, 0]])
    _, labels, selected = mask_tokens(
        ids, 4, 12, [0, 1, 2, 3, 4, 5, 6], 1.0, torch.Generator().manual_seed(1)
    )
    assert torch.equal(selected, torch.tensor([[False, True, True, False, False]]))
    assert labels[0, 1] == 7 and labels[0, 2] == 8
    assert (labels[~selected] == -100).all()


def test_mask_tokens_is_reproducible():
    ids = torch.arange(100).reshape(10, 10) % 20
    kwargs = dict(mask_token_id=4, vocab_size=20, special_token_ids=[0, 1, 2, 3, 4], mlm_probability=0.4)
    first = mask_tokens(ids, generator=torch.Generator().manual_seed(8), **kwargs)
    second = mask_tokens(ids, generator=torch.Generator().manual_seed(8), **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_mask_tokens_approximately_follows_80_10_10_rule():
    ids = torch.full((200, 100), 7, dtype=torch.long)
    corrupted, _, selected = mask_tokens(
        ids, 4, 10_000, [], 1.0, torch.Generator().manual_seed(3)
    )
    mask_fraction = float(corrupted.eq(4).sum()) / selected.numel()
    unchanged_fraction = float(corrupted.eq(7).sum()) / selected.numel()
    random_fraction = 1.0 - mask_fraction - unchanged_fraction
    assert 0.77 < mask_fraction < 0.83
    assert 0.07 < unchanged_fraction < 0.13
    assert 0.07 < random_fraction < 0.13


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_mask_tokens_rejects_bad_probability(probability):
    with pytest.raises(ValueError):
        mask_tokens(torch.ones(2, 3, dtype=torch.long), 4, 10, [], probability)


def test_mask_tokens_rejects_shape_and_vocabulary_errors():
    with pytest.raises(ValueError):
        mask_tokens(torch.ones(3, dtype=torch.long), 4, 10, [], 0.1)
    with pytest.raises(ValueError):
        mask_tokens(torch.ones(2, 3, dtype=torch.long), 10, 10, [], 0.1)


def test_gpt_shift_creates_inputs_labels_and_mask():
    ids = torch.tensor([[5, 8, 9, 6], [5, 7, 6, 0]])
    x, labels, mask = gpt_inputs_and_labels(ids, pad_id=0)
    assert torch.equal(x, torch.tensor([[5, 8, 9], [5, 7, 6]]))
    assert torch.equal(labels, torch.tensor([[8, 9, 6], [7, 6, -100]]))
    assert torch.equal(mask, torch.ones_like(x, dtype=torch.bool))


def test_gpt_mask_marks_padding_in_model_inputs():
    ids = torch.tensor([[5, 8, 0, 0]])
    _, labels, mask = gpt_inputs_and_labels(ids, pad_id=0)
    assert torch.equal(mask, torch.tensor([[True, True, False]]))
    assert torch.equal(labels, torch.tensor([[8, -100, -100]]))


def test_gpt_shift_rejects_short_input():
    with pytest.raises(ValueError):
        gpt_inputs_and_labels(torch.ones(2, 1, dtype=torch.long), pad_id=0)


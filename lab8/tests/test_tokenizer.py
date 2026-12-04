import pytest
import torch

from src.tokenizer import SPECIAL_TOKENS, Vocabulary, pad_sequences, simple_tokenize


def test_simple_tokenize_lowercases_and_splits_punctuation():
    assert simple_tokenize("Hello, BERT!") == ["hello", ",", "bert", "!"]


def test_special_token_ids_are_stable():
    vocab = Vocabulary(["small corpus"])
    assert vocab.itos[: len(SPECIAL_TOKENS)] == list(SPECIAL_TOKENS)
    assert (vocab.pad_id, vocab.unk_id, vocab.cls_id, vocab.sep_id, vocab.mask_id) == (0, 1, 2, 3, 4)


def test_vocabulary_order_is_frequency_then_alphabetical():
    vocab = Vocabulary(["b a b", "c a"])
    assert vocab.itos[len(SPECIAL_TOKENS) :] == ["a", "b", "c"]


def test_min_frequency_filters_rare_tokens():
    vocab = Vocabulary(["common rare", "common"], min_frequency=2)
    assert "common" in vocab.stoi and "rare" not in vocab.stoi


def test_unknown_token_uses_unk_id():
    vocab = Vocabulary(["known"])
    assert vocab.encode("missing") == [vocab.unk_id]


def test_bert_encoding_adds_cls_and_sep():
    vocab = Vocabulary(["hello world"])
    ids = vocab.encode("hello world", add_bert_special_tokens=True)
    assert ids[0] == vocab.cls_id and ids[-1] == vocab.sep_id


def test_gpt_encoding_adds_bos_and_eos():
    vocab = Vocabulary(["hello world"])
    ids = vocab.encode("hello", add_gpt_special_tokens=True)
    assert ids == [vocab.bos_id, vocab.token_id("hello"), vocab.eos_id]


def test_cannot_add_two_special_token_conventions():
    vocab = Vocabulary(["text"])
    with pytest.raises(ValueError):
        vocab.encode("text", add_bert_special_tokens=True, add_gpt_special_tokens=True)


def test_decode_skips_special_tokens_and_repairs_punctuation_spacing():
    vocab = Vocabulary(["hello, world!"])
    ids = [vocab.cls_id, *vocab.encode("hello, world!"), vocab.sep_id]
    assert vocab.decode(ids) == "hello, world!"


def test_pad_sequences_returns_ids_and_boolean_mask():
    ids, mask = pad_sequences([[4, 5, 6], [7]], pad_id=0)
    assert torch.equal(ids, torch.tensor([[4, 5, 6], [7, 0, 0]]))
    assert mask.dtype == torch.bool
    assert torch.equal(mask, torch.tensor([[True, True, True], [True, False, False]]))


def test_pad_sequences_truncates_to_max_length():
    ids, mask = pad_sequences([[1, 2, 3], [4, 5]], pad_id=0, max_length=2)
    assert torch.equal(ids, torch.tensor([[1, 2], [4, 5]]))
    assert mask.all()


@pytest.mark.parametrize("sequences,max_length", [([], None), ([[]], None), ([[1]], 0)])
def test_pad_sequences_rejects_invalid_input(sequences, max_length):
    with pytest.raises(ValueError):
        pad_sequences(sequences, pad_id=0, max_length=max_length)


def test_invalid_min_frequency_and_token_index():
    with pytest.raises(ValueError):
        Vocabulary(["text"], min_frequency=0)
    vocab = Vocabulary(["text"])
    with pytest.raises(IndexError):
        vocab.token(len(vocab))


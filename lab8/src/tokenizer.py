"""A small deterministic tokenizer and vocabulary for the bundled corpus."""

from __future__ import annotations

from collections import Counter
import re
from collections.abc import Iterable, Sequence

import torch


SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<bos>", "<eos>")
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def simple_tokenize(text: str) -> list[str]:
    """Lowercase text and separate words/numbers from punctuation."""

    # TODO: lowercase and apply _TOKEN_PATTERN.
    raise NotImplementedError


class Vocabulary:
    """Vocabulary with stable special-token IDs and deterministic ordering."""

    def __init__(self, texts: Iterable[str], min_frequency: int = 1):
        # TODO: count tokens; keep fixed special IDs; sort by (-frequency, token).
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.itos)

    def token_id(self, token: str) -> int:
        # TODO: return the token ID or unk_id.
        raise NotImplementedError

    def token(self, index: int) -> str:
        # TODO: validate and map an ID back to a token.
        raise NotImplementedError

    @property
    def pad_id(self) -> int:
        return self.stoi["[PAD]"]

    @property
    def unk_id(self) -> int:
        return self.stoi["[UNK]"]

    @property
    def cls_id(self) -> int:
        return self.stoi["[CLS]"]

    @property
    def sep_id(self) -> int:
        return self.stoi["[SEP]"]

    @property
    def mask_id(self) -> int:
        return self.stoi["[MASK]"]

    @property
    def bos_id(self) -> int:
        return self.stoi["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.stoi["<eos>"]

    @property
    def special_ids(self) -> tuple[int, ...]:
        return tuple(self.stoi[token] for token in SPECIAL_TOKENS)

    def encode(
        self,
        text: str,
        *,
        add_bert_special_tokens: bool = False,
        add_gpt_special_tokens: bool = False,
    ) -> list[int]:
        # TODO: tokenize, map IDs, and add one selected special-token convention.
        raise NotImplementedError

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        # TODO: map IDs to text, optionally skip special tokens, repair punctuation.
        raise NotImplementedError


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    max_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad/truncate ID sequences and return ``(input_ids, attention_mask)``.

    ``attention_mask`` is boolean and uses True for real tokens.
    """

    # TODO: validate, right-pad/truncate, and return IDs plus True-for-real mask.
    raise NotImplementedError

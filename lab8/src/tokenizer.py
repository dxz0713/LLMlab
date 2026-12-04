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

    return _TOKEN_PATTERN.findall(text.lower())


class Vocabulary:
    """Vocabulary with stable special-token IDs and deterministic ordering."""

    def __init__(self, texts: Iterable[str], min_frequency: int = 1):
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")

        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(simple_tokenize(text))
        regular = sorted(
            (token for token, freq in counts.items() if freq >= min_frequency),
            key=lambda token: (-counts[token], token),
        )
        self.itos = list(SPECIAL_TOKENS) + regular
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def token_id(self, token: str) -> int:
        return self.stoi.get(token, self.unk_id)

    def token(self, index: int) -> str:
        if index < 0 or index >= len(self.itos):
            raise IndexError(f"token id {index} out of range")
        return self.itos[index]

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
        if add_bert_special_tokens and add_gpt_special_tokens:
            raise ValueError("choose at most one special-token convention")

        ids = [self.token_id(token) for token in simple_tokenize(text)]
        if add_bert_special_tokens:
            ids = [self.cls_id, *ids, self.sep_id]
        elif add_gpt_special_tokens:
            ids = [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        tokens = [self.token(index) for index in ids]
        if skip_special_tokens:
            tokens = [token for token in tokens if token not in SPECIAL_TOKENS]
        text = " ".join(tokens)
        for punctuation in ".,!?;:":
            text = text.replace(" " + punctuation, punctuation)
        return text.strip()


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    max_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad/truncate ID sequences and return ``(input_ids, attention_mask)``.

    ``attention_mask`` is boolean and uses True for real tokens.
    """

    if not sequences:
        raise ValueError("sequences must not be empty")
    if max_length is not None and max_length <= 0:
        raise ValueError("max_length must be positive")
    if any(len(sequence) == 0 for sequence in sequences):
        raise ValueError("empty sequences are not allowed")

    length = max_length if max_length is not None else max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), length), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        kept = len(sequence[:length])
        input_ids[row, :kept] = torch.tensor(sequence[:length], dtype=torch.long)
        attention_mask[row, :kept] = True
    return input_ids, attention_mask

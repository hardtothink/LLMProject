"""
词表管理
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Iterable


PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"


@dataclass
class Vocab:
    idx2tok: List[str]
    tok2idx: Dict[str, int]

    @classmethod
    def build(
        cls,
        token_seqs: Iterable[Iterable[str]],
        min_freq: int = 2,
        max_size: int | None = 30000,
    ) -> "Vocab":
        from collections import Counter

        counter: Counter[str] = Counter()
        for seq in token_seqs:
            counter.update(seq)

        specials = [PAD, UNK, BOS, EOS]
        idx2tok = list(specials)
        tok2idx = {t: i for i, t in enumerate(idx2tok)}

        sorted_tokens = sorted(
            [t for t, c in counter.items() if c >= min_freq],
            key=lambda x: (-counter[x], x),
        )

        if max_size is not None:
            sorted_tokens = sorted_tokens[: max(0, max_size - len(idx2tok))]

        for t in sorted_tokens:
            if t not in tok2idx:
                tok2idx[t] = len(idx2tok)
                idx2tok.append(t)

        return cls(idx2tok=idx2tok, tok2idx=tok2idx)

    def __len__(self) -> int:
        return len(self.idx2tok)

    @property
    def pad_id(self) -> int:
        return self.tok2idx[PAD]

    @property
    def unk_id(self) -> int:
        return self.tok2idx[UNK]

    @property
    def bos_id(self) -> int:
        return self.tok2idx[BOS]

    @property
    def eos_id(self) -> int:
        return self.tok2idx[EOS]

    def encode(self, tokens: List[str], add_bos_eos: bool = True) -> List[int]:
        ids = [self.tok2idx.get(t, self.unk_id) for t in tokens]
        if add_bos_eos:
            return [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], remove_special: bool = True) -> List[str]:
        tokens = [self.idx2tok[i] if 0 <= i < len(self.idx2tok) else UNK for i in ids]
        if remove_special:
            tokens = [t for t in tokens if t not in {PAD, BOS, EOS}]
        return tokens


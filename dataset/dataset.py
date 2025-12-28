"""
数据集加载和处理
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Optional

import torch
from torch.utils.data import Dataset, DataLoader

from .vocab import Vocab
from .tokenizer import tokenize_zh, tokenize_en, _get_wordpiece_tokenizer


@dataclass
class NMTExample:
    src_tokens: List[str]
    tgt_tokens: List[str]


class JsonlNMTDataset(Dataset):
    """读取 jsonl 文件，格式：{"zh": "中文", "en": "English", "index": 0}"""

    def __init__(
        self, 
        path: str, 
        max_len: int = 128,
        wordpiece_tokenizer_path: Optional[str] = None,
    ):
        self.examples: List[NMTExample] = []
        
        if wordpiece_tokenizer_path:
            _get_wordpiece_tokenizer(wordpiece_tokenizer_path)
        
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                
                if "zh" not in obj or "en" not in obj:
                    continue
                
                zh_text = str(obj.get("zh", "")).strip()
                en_text = str(obj.get("en", "")).strip()
                
                if not zh_text or not en_text:
                    continue
                
                src_tok = tokenize_zh(zh_text)
                tgt_tok = tokenize_en(en_text, tokenizer_path=wordpiece_tokenizer_path)
                
                if len(src_tok) > max_len or len(tgt_tok) > max_len:
                    continue
                
                self.examples.append(NMTExample(src_tok, tgt_tok))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> NMTExample:
        return self.examples[idx]


def build_vocabs(
    datasets: Iterable[JsonlNMTDataset],
    min_freq: int = 2,
    max_size: int = 30000,
    train_wordpiece: bool = True,
    wordpiece_output_path: Optional[str] = None,
    wordpiece_vocab_size: int = 30000,
    jsonl_paths_for_wordpiece: Optional[List[str]] = None,
) -> Tuple[Vocab, Vocab]:
    """构建词表"""
    from .tokenizer import train_wordpiece_tokenizer, extract_en_texts
    
    def src_iter():
        for ds in datasets:
            for ex in ds.examples:
                yield ex.src_tokens

    src_vocab = Vocab.build(src_iter(), min_freq=min_freq, max_size=max_size)
    
    if train_wordpiece and wordpiece_output_path and jsonl_paths_for_wordpiece:
        print("Training WordPiece tokenizer for English...")
        train_wordpiece_tokenizer(
            extract_en_texts(jsonl_paths_for_wordpiece),
            wordpiece_output_path,
            vocab_size=wordpiece_vocab_size,
        )
    
    def tgt_iter():
        for ds in datasets:
            for ex in ds.examples:
                yield ex.tgt_tokens
    
    tgt_vocab = Vocab.build(tgt_iter(), min_freq=1, max_size=None)
    return src_vocab, tgt_vocab


def collate_fn(
    batch: List[NMTExample],
    src_vocab: Vocab,
    tgt_vocab: Vocab,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (src_ids, src_mask, tgt_ids, tgt_mask)，均为 [B, T]"""

    def pad_and_convert(
        seqs: List[List[int]], pad_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        padded = []
        mask = []
        for s in seqs:
            cur = s + [pad_id] * (max_len - len(s))
            padded.append(cur)
            mask.append([1] * len(s) + [0] * (max_len - len(s)))
        return torch.tensor(padded, dtype=torch.long), torch.tensor(mask, dtype=torch.float32)

    src_ids = [src_vocab.encode(ex.src_tokens, add_bos_eos=True) for ex in batch]
    tgt_ids = [tgt_vocab.encode(ex.tgt_tokens, add_bos_eos=True) for ex in batch]

    src_ids, src_mask = pad_and_convert(src_ids, src_vocab.pad_id)
    tgt_ids, tgt_mask = pad_and_convert(tgt_ids, tgt_vocab.pad_id)
    return src_ids, src_mask, tgt_ids, tgt_mask


def create_dataloader(
    dataset: JsonlNMTDataset,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    batch_size: int = 64,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, src_vocab, tgt_vocab),
    )


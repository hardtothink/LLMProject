"""
分词工具
"""
from __future__ import annotations

import os
from typing import List, Optional, Iterable
from pathlib import Path

import jieba

# WordPiece tokenizer（全局单例）
_wordpiece_tokenizer = None


def tokenize_zh(text: str) -> List[str]:
    """使用 jieba 对中文进行分词"""
    return list(jieba.cut(text.strip()))


def _get_wordpiece_tokenizer(vocab_path: Optional[str] = None):
    """获取或创建 WordPiece tokenizer"""
    global _wordpiece_tokenizer
    
    if _wordpiece_tokenizer is not None:
        return _wordpiece_tokenizer
    
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import BertProcessing
    except ImportError:
        raise ImportError("tokenizers library is required. Install with: pip install tokenizers")
    
    if vocab_path and os.path.exists(vocab_path):
        _wordpiece_tokenizer = Tokenizer.from_file(vocab_path)
    else:
        _wordpiece_tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
        _wordpiece_tokenizer.pre_tokenizer = Whitespace()
        _wordpiece_tokenizer.post_processor = BertProcessing(("[SEP]", 1), ("[CLS]", 2))
    
    return _wordpiece_tokenizer


def tokenize_en(text: str, tokenizer_path: Optional[str] = None) -> List[str]:
    """使用 WordPiece 对英文进行分词"""
    global _wordpiece_tokenizer
    
    if _wordpiece_tokenizer is None:
        if tokenizer_path and os.path.exists(tokenizer_path):
            _wordpiece_tokenizer = _get_wordpiece_tokenizer(tokenizer_path)
        else:
            return text.strip().split()  # 回退到简单空格切分
    
    encoded = _wordpiece_tokenizer.encode(text.strip())
    tokens = [t for t in encoded.tokens if t not in ["[CLS]", "[SEP]", "[PAD]", "[MASK]"]]
    return tokens


def train_wordpiece_tokenizer(
    text_iter: Iterable[str],
    output_path: str,
    vocab_size: int = 30000,
) -> None:
    """训练 WordPiece tokenizer"""
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.trainers import WordPieceTrainer
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import BertProcessing
    except ImportError:
        raise ImportError("tokenizers library is required. Install with: pip install tokenizers")
    
    tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = WordPieceTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        show_progress=True,
    )
    
    tokenizer.train_from_iterator(text_iter, trainer=trainer)
    tokenizer.post_processor = BertProcessing(
        ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ("[CLS]", tokenizer.token_to_id("[CLS]")),
    )
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    print(f"WordPiece tokenizer saved to {output_path}")


def extract_en_texts(jsonl_paths: List[str]) -> Iterable[str]:
    """从 jsonl 文件中提取所有英文文本（用于训练 WordPiece）"""
    import json
    
    for path in jsonl_paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "en" in obj:
                    en_text = str(obj.get("en", "")).strip()
                    if en_text:
                        yield en_text


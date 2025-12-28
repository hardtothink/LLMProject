#!/usr/bin/env python
"""
一键推理脚本 - 支持 T5、Transformer 和 RNN 模型的中英翻译
默认使用 T5 微调模型
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from dataset import JsonlNMTDataset, build_vocabs, create_dataloader, Vocab
from src.models.rnn_nmt import RNNAttentionNMT
from src.models.transformer_nmt import TransformerNMT


def load_t5_model(model_dir: str, device: torch.device):
    """加载 T5 模型"""
    print(f"Loading T5 model from {model_dir}...")
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    print("T5 model loaded successfully!")
    return model, tokenizer


def load_rnn_model(ckpt_path: str, device: torch.device):
    """加载 RNN 模型"""
    print(f"Loading RNN model from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_vocab: Vocab = ckpt["src_vocab"]
    tgt_vocab: Vocab = ckpt["tgt_vocab"]
    args = ckpt["args"]
    model = RNNAttentionNMT(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        attn_method=args.get("attn_method", "dot"),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print("RNN model loaded successfully!")
    return model, src_vocab, tgt_vocab


def load_transformer_model(ckpt_path: str, device: torch.device):
    """加载 Transformer 模型"""
    print(f"Loading Transformer model from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_vocab: Vocab = ckpt["src_vocab"]
    tgt_vocab: Vocab = ckpt["tgt_vocab"]
    args = ckpt["args"]
    model = TransformerNMT(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=args.get("d_model", 256),
        nhead=args.get("nhead", 4),
        num_encoder_layers=args.get("num_encoder_layers", 4),
        num_decoder_layers=args.get("num_decoder_layers", 4),
        dim_feedforward=args.get("dim_ff", 512),
        pos_encoding=args.get("pos_encoding", "absolute"),
        norm_type=args.get("norm_type", "layernorm"),
        pad_id=src_vocab.pad_id,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print("Transformer model loaded successfully!")
    return model, src_vocab, tgt_vocab


def translate_t5(
    model: T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    chinese_text: str,
    device: torch.device,
    max_length: int = 128,
    num_beams: int = 4,
) -> str:
    """使用 T5 模型翻译中文到英文"""
    prefix = "translate Chinese to English: "
    input_text = prefix + chinese_text.strip()
    
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding=True,
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=2,
        )
    
    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return translated


def translate_rnn(
    model: RNNAttentionNMT,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    chinese_text: str,
    device: torch.device,
    max_len: int = 64,
    beam_size: int = 4,
) -> str:
    """使用 RNN 模型翻译中文到英文"""
    import jieba
    from dataset.tokenizer import tokenize_en
    
    # 分词
    src_tokens = list(jieba.cut(chinese_text.strip()))
    
    # 编码
    src_ids = torch.tensor(
        [src_vocab.encode(src_tokens, add_bos_eos=True)], dtype=torch.long, device=device
    )
    src_mask = torch.ones((1, src_ids.size(1)), dtype=torch.float32, device=device)
    
    # 解码
    with torch.no_grad():
        if beam_size and beam_size > 1:
            pred_ids = model.beam_search_decode(
                src_ids,
                src_mask,
                bos_id=tgt_vocab.bos_id,
                eos_id=tgt_vocab.eos_id,
                max_len=max_len,
                beam_size=beam_size,
            )
        else:
            pred_ids = model.greedy_decode(
                src_ids,
                src_mask,
                bos_id=tgt_vocab.bos_id,
                eos_id=tgt_vocab.eos_id,
                max_len=max_len,
            )
    
    # 解码为文本
    pred_tokens = tgt_vocab.decode(pred_ids[0].tolist(), remove_special=True)
    
    # 如果是 WordPiece tokenizer，需要合并子词
    # 这里简单处理：直接拼接
    translated = " ".join(pred_tokens).replace(" ##", "").replace("##", "")
    return translated


def translate_transformer(
    model: TransformerNMT,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    chinese_text: str,
    device: torch.device,
    max_len: int = 64,
) -> str:
    """使用 Transformer 模型翻译中文到英文"""
    import jieba
    
    # 分词
    src_tokens = list(jieba.cut(chinese_text.strip()))
    
    # 编码
    src_ids = torch.tensor(
        [src_vocab.encode(src_tokens, add_bos_eos=True)], dtype=torch.long, device=device
    )
    src_mask = torch.ones((1, src_ids.size(1)), dtype=torch.float32, device=device)
    
    # 解码
    with torch.no_grad():
        pred_ids = model.greedy_decode(
            src_ids,
            src_mask,
            bos_id=tgt_vocab.bos_id,
            eos_id=tgt_vocab.eos_id,
            max_len=max_len,
        )
    
    # 解码为文本
    pred_tokens = tgt_vocab.decode(pred_ids[0].tolist(), remove_special=True)
    
    # 合并子词
    translated = " ".join(pred_tokens).replace(" ##", "").replace("##", "")
    return translated


def main():
    parser = argparse.ArgumentParser(
        description="一键推理脚本 - 中英翻译",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认 T5 模型进行交互式翻译
  python inference.py

  # 使用 T5 模型翻译单个句子
  python inference.py --text "你好，世界"

  # 从文件批量翻译
  python inference.py --input_file input.txt --output_file output.txt

  # 使用 RNN 模型
  python inference.py --model_type rnn --model_path checkpoints/rnn/best.pt --text "你好"

  # 使用 Transformer 模型
  python inference.py --model_type transformer --model_path checkpoints/transformer/best.pt --text "你好"
        """,
    )
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    default_t5_dir = os.path.join(project_root, "src", "checkpoints", "t5")
    
    parser.add_argument(
        "--model_type",
        type=str,
        default="t5",
        choices=["t5", "rnn", "transformer"],
        help="模型类型 (默认: t5)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=default_t5_dir,
        help=f"模型路径 (默认: {default_t5_dir})",
    )
    parser.add_argument(
        "--text",
        type=str,
        help="要翻译的中文文本",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        help="输入文件路径（每行一个中文句子）",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="输出文件路径（保存翻译结果）",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="最大生成长度 (默认: 128)",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=4,
        help="Beam search 束宽 (仅 RNN 有效, 默认: 4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="计算设备 (默认: cuda if available else cpu)",
    )
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    # 加载模型
    if args.model_type == "t5":
        if not os.path.exists(args.model_path):
            print(f"错误: T5 模型路径不存在: {args.model_path}")
            print(f"请先训练 T5 模型或指定正确的模型路径")
            sys.exit(1)
        model, tokenizer = load_t5_model(args.model_path, device)
        translate_fn = lambda text: translate_t5(
            model, tokenizer, text, device, max_length=args.max_length, num_beams=args.beam_size
        )
    elif args.model_type == "rnn":
        if not os.path.exists(args.model_path):
            print(f"错误: RNN 模型路径不存在: {args.model_path}")
            sys.exit(1)
        model, src_vocab, tgt_vocab = load_rnn_model(args.model_path, device)
        translate_fn = lambda text: translate_rnn(
            model, src_vocab, tgt_vocab, text, device, max_len=args.max_length, beam_size=args.beam_size
        )
    elif args.model_type == "transformer":
        if not os.path.exists(args.model_path):
            print(f"错误: Transformer 模型路径不存在: {args.model_path}")
            sys.exit(1)
        model, src_vocab, tgt_vocab = load_transformer_model(args.model_path, device)
        translate_fn = lambda text: translate_transformer(
            model, src_vocab, tgt_vocab, text, device, max_len=args.max_length
        )
    
    # 翻译
    if args.text:
        # 单句翻译
        print(f"\n中文: {args.text}")
        translated = translate_fn(args.text)
        print(f"英文: {translated}\n")
    elif args.input_file:
        # 批量翻译
        if not os.path.exists(args.input_file):
            print(f"错误: 输入文件不存在: {args.input_file}")
            sys.exit(1)
        
        results = []
        with open(args.input_file, "r", encoding="utf-8") as f:
            for line in f:
                chinese_text = line.strip()
                if not chinese_text:
                    continue
                translated = translate_fn(chinese_text)
                results.append(f"{chinese_text}\t{translated}\n")
                print(f"中文: {chinese_text}")
                print(f"英文: {translated}\n")
        
        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                f.writelines(results)
            print(f"翻译结果已保存到: {args.output_file}")
    else:
        # 交互式翻译
        print("\n=== 中英翻译工具 ===")
        print(f"模型类型: {args.model_type}")
        print(f"模型路径: {args.model_path}")
        print("输入中文进行翻译，输入 'quit' 或 'exit' 退出\n")
        
        while True:
            try:
                chinese_text = input("中文: ").strip()
                if not chinese_text or chinese_text.lower() in ["quit", "exit", "退出"]:
                    print("再见！")
                    break
                
                translated = translate_fn(chinese_text)
                print(f"英文: {translated}\n")
            except KeyboardInterrupt:
                print("\n\n再见！")
                break
            except Exception as e:
                print(f"错误: {e}\n")


if __name__ == "__main__":
    main()


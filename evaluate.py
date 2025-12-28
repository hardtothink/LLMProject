from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm

from dataset import JsonlNMTDataset, build_vocabs, create_dataloader, Vocab
from src.models.rnn_nmt import RNNAttentionNMT
from src.models.transformer_nmt import TransformerNMT
from src.utils import compute_bleu_corpus


def load_rnn_model(ckpt_path: str, device: torch.device):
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
    return model, src_vocab, tgt_vocab


def load_transformer_model(ckpt_path: str, device: torch.device):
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
    return model, src_vocab, tgt_vocab


def evaluate_rnn(
    model: RNNAttentionNMT,
    test_loader,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    device: torch.device,
    beam_size: int | None = None,
) -> float:
    """在测试集上评估 RNN 模型，返回 BLEU 分数"""
    all_references = []
    all_predictions = []
    example_count = 0
    
    with torch.no_grad():
        for src_ids, src_mask, tgt_ids, tgt_mask in tqdm(test_loader, desc="Evaluating"):
            src_ids = src_ids.to(device)
            src_mask = src_mask.to(device)
            tgt_ids = tgt_ids.to(device)
            
            if beam_size is None or beam_size <= 1:
                pred_ids = model.greedy_decode(
                    src_ids, src_mask,
                    bos_id=tgt_vocab.bos_id,
                    eos_id=tgt_vocab.eos_id
                )
            else:
                pred_ids = model.beam_search_decode(
                    src_ids, src_mask,
                    bos_id=tgt_vocab.bos_id,
                    eos_id=tgt_vocab.eos_id,
                    beam_size=beam_size,
                )
            
            # 解码预测和参考
            for i in range(pred_ids.size(0)):
                src_tokens = src_vocab.decode(src_ids[i].tolist(), remove_special=True)
                pred_tokens = tgt_vocab.decode(pred_ids[i].tolist(), remove_special=True)
                ref_tokens = tgt_vocab.decode(tgt_ids[i].tolist(), remove_special=True)
                all_predictions.append(pred_tokens)
                all_references.append(ref_tokens)
                
                # 输出前两个例子
                if example_count < 2:
                    print(f"\n示例 {example_count + 1}:")
                    print(f"  源文: {' '.join(src_tokens)}")
                    print(f"  参考: {' '.join(ref_tokens)}")
                    print(f"  预测: {' '.join(pred_tokens)}")
                    example_count += 1
    
    print("\nBLEU计算调试信息:")
    print("="*60)
    bleu_score = compute_bleu_corpus(all_references, all_predictions, debug=True) * 100
    print("="*60)
    return bleu_score


def evaluate_transformer(
    model: TransformerNMT,
    test_loader,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    device: torch.device,
) -> float:
    """在测试集上评估 Transformer 模型，返回 BLEU 分数"""
    all_references = []
    all_predictions = []
    example_count = 0
    
    with torch.no_grad():
        for src_ids, src_mask, tgt_ids, tgt_mask in tqdm(test_loader, desc="Evaluating"):
            src_ids = src_ids.to(device)
            src_mask = src_mask.to(device)
            tgt_ids = tgt_ids.to(device)
            
            pred_ids = model.greedy_decode(
                src_ids,
                bos_id=tgt_vocab.bos_id,
                eos_id=tgt_vocab.eos_id
            )
            
            # 解码预测和参考
            for i in range(pred_ids.size(0)):
                src_tokens = src_vocab.decode(src_ids[i].tolist(), remove_special=True)
                pred_tokens = tgt_vocab.decode(pred_ids[i].tolist(), remove_special=True)
                ref_tokens = tgt_vocab.decode(tgt_ids[i].tolist(), remove_special=True)
                all_predictions.append(pred_tokens)
                all_references.append(ref_tokens)
                
                # 输出前两个例子
                if example_count < 2:
                    print(f"\n示例 {example_count + 1}:")
                    print(f"  源文: {' '.join(src_tokens)}")
                    print(f"  参考: {' '.join(ref_tokens)}")
                    print(f"  预测: {' '.join(pred_tokens)}")
                    example_count += 1
    
    print("\nBLEU计算调试信息:")
    print("="*60)
    bleu_score = compute_bleu_corpus(all_references, all_predictions, debug=True) * 100
    print("="*60)
    return bleu_score


def evaluate_t5(model_dir: str, test_jsonl: str, device: torch.device) -> float:
    """在测试集上评估 T5 模型，返回 BLEU 分数"""
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    import json
    
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    
    all_references = []
    all_predictions = []
    prefix = "translate Chinese to English: "
    example_count = 0
    
    with open(test_jsonl, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Evaluating T5"):
            if not line.strip():
                continue
            obj = json.loads(line)
            
            # 读取 zh 和 en 字段
            if "zh" not in obj or "en" not in obj:
                continue
            
            zh_text = str(obj.get("zh", "")).strip()
            en_text = str(obj.get("en", "")).strip()
            
            if not zh_text or not en_text:
                continue
            
            # 预测：zh_text 是中文（输入），en_text 是英文（参考）
            inp = prefix + zh_text
            inputs = tokenizer([inp], return_tensors="pt").to(device)
            outputs = model.generate(**inputs, max_length=128)
            pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 转换为 token 列表
            pred_tokens = pred_text.split()
            ref_tokens = en_text.split()
            
            all_predictions.append(pred_tokens)
            all_references.append(ref_tokens)
            
            # 输出前两个例子
            if example_count < 2:
                print(f"\n示例 {example_count + 1}:")
                print(f"  源文: {zh_text}")
                print(f"  参考: {en_text}")
                print(f"  预测: {pred_text}")
                example_count += 1
    
    print("\nBLEU计算调试信息:")
    print("="*60)
    bleu_score = compute_bleu_corpus(all_references, all_predictions, debug=True) * 100
    print("="*60)
    return bleu_score


def parse_args():
    import os
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    
    p = argparse.ArgumentParser(description="评估模型在测试集上的性能")
    p.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["rnn", "transformer", "t5"],
        help="模型类型",
    )
    p.add_argument("--ckpt_path", type=str, help="RNN/Transformer 模型检查点路径")
    p.add_argument("--t5_dir", type=str, help="T5 模型目录")
    p.add_argument("--test_jsonl", type=str, default=test_path, help="测试集 JSONL 文件路径（最终评估必须使用测试集）")
    p.add_argument("--train_jsonl", type=str, default=train_path, help="训练集 JSONL 文件路径（用于构建词表，仅 RNN/Transformer 需要）")
    p.add_argument("--beam_size", type=int, default=1, help="RNN beam search 大小（仅 RNN 有效，1=greedy）")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--all", action="store_true", help="评估所有检查点（自动查找）")
    return p.parse_args()


def find_all_checkpoints(checkpoints_dir: Path):
    """找到所有检查点"""
    checkpoints = []
    
    # RNN
    rnn_dir = checkpoints_dir / "rnn"
    if rnn_dir.exists():
        for exp_dir in rnn_dir.iterdir():
            if exp_dir.is_dir():
                ckpt = exp_dir / "best.pt"
                if ckpt.exists():
                    checkpoints.append(("rnn", exp_dir.name, str(ckpt)))
    
    # Transformer
    transformer_dir = checkpoints_dir / "transformer"
    if transformer_dir.exists():
        for exp_dir in transformer_dir.iterdir():
            if exp_dir.is_dir():
                ckpt = exp_dir / "best.pt"
                if ckpt.exists():
                    checkpoints.append(("transformer", exp_dir.name, str(ckpt)))
    
    # T5
    t5_dir = checkpoints_dir / "t5"
    if t5_dir.exists():
        for exp_dir in t5_dir.iterdir():
            if exp_dir.is_dir():
                checkpoints.append(("t5", exp_dir.name, str(exp_dir)))
    
    return checkpoints


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    # 批量评估模式
    if args.all:
        checkpoints_dir = Path("checkpoints")
        if not checkpoints_dir.exists():
            print(f"Error: Checkpoints directory not found: {checkpoints_dir}")
            return
        
        checkpoints = find_all_checkpoints(checkpoints_dir)
        if not checkpoints:
            print(f"No checkpoints found in {checkpoints_dir}")
            return
        
        print("="*60)
        print(f"Found {len(checkpoints)} checkpoints")
        print("="*60)
        
        results = []
        for model_type, name, ckpt_path in checkpoints:
            print(f"\nEvaluating: {name} ({model_type})")
            print("-" * 60)
            
            try:
                if model_type == "t5":
                    bleu = evaluate_t5(ckpt_path, args.test_jsonl, device)
                else:
                    if not args.train_jsonl:
                        print("  Skipped: --train_jsonl required")
                        continue
                    if model_type == "rnn":
                        model, src_vocab, tgt_vocab = load_rnn_model(ckpt_path, device)
                    else:
                        model, src_vocab, tgt_vocab = load_transformer_model(ckpt_path, device)
                    
                    import os
                    ckpt_dir = os.path.dirname(ckpt_path)
                    wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
                    if not os.path.exists(wordpiece_path):
                        wordpiece_path = None
                    test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
                    if model_type == "rnn" and name == checkpoints[0][1]:  # 只对第一个模型输出示例
                        print(f"使用测试集: {args.test_jsonl}")
                        print(f"测试集样本数: {len(test_ds)}")
                        print("\n开始评估，输出前两个例子：")
                        print("="*60)
                    test_loader = create_dataloader(test_ds, src_vocab, tgt_vocab, batch_size=32, shuffle=False)
                    
                    if model_type == "rnn":
                        bleu = evaluate_rnn(model, test_loader, src_vocab, tgt_vocab, device)
                    else:
                        bleu = evaluate_transformer(model, test_loader, src_vocab, tgt_vocab, device)
                
                results.append({"model_type": model_type, "name": name, "test_bleu": bleu})
                print(f"  Test BLEU: {bleu:.2f}")
            except Exception as e:
                print(f"  Error: {e}")
        
        # 保存结果
        output_path = Path("test_results.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print("\n" + "="*60)
        print("Summary:")
        for r in sorted(results, key=lambda x: x.get("test_bleu", 0), reverse=True):
            print(f"  {r['name']:30s} | {r['model_type']:12s} | BLEU: {r['test_bleu']:.2f}")
        print(f"\nResults saved to: {output_path}")
        print("="*60)
        return
    
    # 单个模型评估
    if args.model_type == "t5":
        if not args.t5_dir:
            raise ValueError("T5 模型需要提供 --t5_dir")
        print(f"使用测试集: {args.test_jsonl}")
        print("\n开始评估，输出前两个例子：")
        print("="*60)
        bleu = evaluate_t5(args.t5_dir, args.test_jsonl, device)
        print("\n" + "="*60)
        print(f"Test BLEU Score: {bleu:.6f}")
    else:
        if not args.ckpt_path:
            raise ValueError("RNN/Transformer 模型需要提供 --ckpt_path")
        if not args.train_jsonl:
            raise ValueError("RNN/Transformer 模型需要提供 --train_jsonl 用于构建词表")
        
        # 加载模型和词表
        if args.model_type == "rnn":
            model, src_vocab, tgt_vocab = load_rnn_model(args.ckpt_path, device)
        else:
            model, src_vocab, tgt_vocab = load_transformer_model(args.ckpt_path, device)
        
        # 尝试从检查点目录找到 WordPiece tokenizer
        import os
        ckpt_dir = os.path.dirname(args.ckpt_path)
        wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
        if not os.path.exists(wordpiece_path):
            wordpiece_path = None
        
        # 加载测试集（使用 WordPiece tokenizer）
        print(f"使用测试集: {args.test_jsonl}")
        test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
        print(f"测试集样本数: {len(test_ds)}")
        # 使用检查点中的词表，不需要重新构建
        test_loader = create_dataloader(
            test_ds, src_vocab, tgt_vocab, batch_size=32, shuffle=False
        )
        
        print("\n开始评估，输出前两个例子：")
        print("="*60)
        # 评估
        if args.model_type == "rnn":
            bleu = evaluate_rnn(
                model, test_loader, src_vocab, tgt_vocab, device, 
                beam_size=args.beam_size if args.beam_size > 1 else None
            )
        else:
            bleu = evaluate_transformer(model, test_loader, src_vocab, tgt_vocab, device)
        
        print("\n" + "="*60)
        print(f"Test BLEU Score: {bleu:.6f}")


if __name__ == "__main__":
    main()


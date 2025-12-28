"""
实验 3: 解码策略对比
对比 Greedy Decoding 和 Beam Search (不同 beam_size) 的效果
需要在训练完成后运行，使用已训练的模型
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluate import evaluate_rnn, load_rnn_model
from dataset import JsonlNMTDataset, create_dataloader


def main():
    import os
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    
    parser = argparse.ArgumentParser(description="对比解码策略：Greedy vs Beam Search")
    parser.add_argument("--ckpt_path", type=str, help="模型检查点路径（默认使用最佳模型）")
    parser.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（最终评估必须使用测试集）")
    parser.add_argument("--train_jsonl", type=str, default=train_path, help="训练集路径（用于构建词表）")
    parser.add_argument("--output", type=str, default="checkpoints/rnn/decoding_comparison.json", help="结果保存路径")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    device = torch.device(args.device)
    
    print("="*60)
    print("Experiment 3: Decoding Strategy Comparison")
    print("="*60)
    print("Comparing: Greedy Decoding vs Beam Search (beam_size=2,4,8)")
    
    # 确定使用的模型
    if args.ckpt_path:
        ckpt_path = args.ckpt_path
    else:
        # 默认使用最佳模型（通常是 attn_dot_tf1.0）
        default_ckpt = Path("checkpoints/rnn/attn_dot_tf1.0/best.pt")
        if not default_ckpt.exists():
            print(f"Error: Default checkpoint not found: {default_ckpt}")
            print("Please specify --ckpt_path")
            return
        ckpt_path = str(default_ckpt)
    
    print(f"Using model: {ckpt_path}")
    print("="*60)
    
    # 加载模型
    model, src_vocab, tgt_vocab = load_rnn_model(ckpt_path, device)
    
    # 加载测试集
    import os
    ckpt_dir = os.path.dirname(ckpt_path)
    wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
    if not os.path.exists(wordpiece_path):
        wordpiece_path = None
    
    test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
    test_loader = create_dataloader(test_ds, src_vocab, tgt_vocab, batch_size=32, shuffle=False)
    
    results = {}
    
    # 1. Greedy 解码
    print("\nEvaluating with Greedy Decoding...")
    bleu_greedy = evaluate_rnn(model, test_loader, src_vocab, tgt_vocab, device, beam_size=None)
    results["greedy"] = {"bleu": bleu_greedy}
    print(f"  BLEU: {bleu_greedy:.2f}")
    
    # 2. Beam Search 解码
    for beam_size in [2, 4, 8]:
        print(f"\nEvaluating with Beam Search (beam_size={beam_size})...")
        bleu_beam = evaluate_rnn(model, test_loader, src_vocab, tgt_vocab, device, beam_size=beam_size)
        results[f"beam_{beam_size}"] = {"bleu": bleu_beam}
        print(f"  BLEU: {bleu_beam:.2f}")
    
    # 打印结果
    print("\n" + "="*60)
    print("Results Summary:")
    print("-" * 60)
    for strategy, metrics in sorted(results.items(), key=lambda x: x[1]["bleu"], reverse=True):
        print(f"  {strategy:15s} | BLEU: {metrics['bleu']:.2f}")
    
    # 保存结果到指定文件
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 同时保存到统一文件
    unified_output = Path("checkpoints/rnn") / "all_experiments_results.json"
    unified_results = []
    if unified_output.exists():
        with open(unified_output, "r", encoding="utf-8") as f:
            unified_results = json.load(f)
    
    # 添加解码策略对比结果
    for strategy, metrics in results.items():
        unified_results.append({
            "exp_name": f"decoding_{strategy}",
            "model_type": "RNN",
            "experiment": "decoding_strategy_comparison",
            "config": {
                "decoding_strategy": strategy,
                "ckpt_path": ckpt_path,
            },
            "test_bleu": metrics["bleu"],
        })
    
    with open(unified_output, "w", encoding="utf-8") as f:
        json.dump(unified_results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_path}")
    print(f"Also saved to unified file: {unified_output}")
    print("="*60)


if __name__ == "__main__":
    main()


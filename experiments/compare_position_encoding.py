"""
实验: 位置编码方案对比
对比 absolute (Sinusoidal) vs relative (Learnable) 位置编码
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_experiment(exp_name: str, pos_encoding: str, test_jsonl: str = None):
    """运行单个位置编码实验"""
    print(f"\n{'='*60}")
    print(f"Training: {exp_name}")
    print(f"  - Position Encoding: {pos_encoding}")
    print(f"{'='*60}\n")
    
    save_dir = Path("checkpoints/transformer") / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable,
        "-m", "src.train_transformer",
        "--pos_encoding", pos_encoding,
        "--norm_type", "layernorm",  # 固定使用 LayerNorm
        "--save_dir", str(save_dir),
        "--epochs", "10",
    ]
    
    if test_jsonl:
        cmd.extend(["--test_jsonl", test_jsonl])
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Error: Experiment {exp_name} failed!")
        return False
    return True


def main():
    """运行所有位置编码对比实验"""
    import argparse
    import json
    import os
    import torch
    from evaluate import evaluate_transformer, load_transformer_model
    from dataset import JsonlNMTDataset, create_dataloader
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    
    parser = argparse.ArgumentParser(description="Transformer 位置编码方案对比实验")
    parser.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（训练完成后评估）")
    parser.add_argument("--train_jsonl", type=str, default=train_path, help="训练集路径（用于构建词表）")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    print("="*60)
    print("Transformer Experiment 1: Position Encoding Comparison")
    print("="*60)
    print("Comparing: absolute (Sinusoidal) vs relative (Learnable)")
    print("Fixed: LayerNorm, d_model=256, nhead=4, layers=4")
    
    # 创建结果目录
    Path("checkpoints/transformer").mkdir(parents=True, exist_ok=True)
    
    experiments = [
        ("pos_absolute", "absolute"),
        ("pos_relative", "relative"),
    ]
    
    device = torch.device(args.device)
    results = []
    success_count = 0
    
    for exp_name, pos_encoding in experiments:
        if run_experiment(exp_name, pos_encoding, args.test_jsonl):
            success_count += 1
            # 评估模型并记录结果
            ckpt_path = Path("checkpoints/transformer") / exp_name / "best.pt"
            if ckpt_path.exists():
                try:
                    model, src_vocab, tgt_vocab = load_transformer_model(str(ckpt_path), device)
                    ckpt_dir = str(ckpt_path.parent)
                    wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
                    if not os.path.exists(wordpiece_path):
                        wordpiece_path = None
                    test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
                    test_loader = create_dataloader(test_ds, src_vocab, tgt_vocab, batch_size=32, shuffle=False)
                    test_bleu = evaluate_transformer(model, test_loader, src_vocab, tgt_vocab, device)
                    
                    # 读取训练参数
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    train_args = ckpt.get("args", {})
                    
                    results.append({
                        "exp_name": exp_name,
                        "model_type": "Transformer",
                        "experiment": "position_encoding_comparison",
                        "config": {
                            "position_encoding": pos_encoding,
                            "norm_type": "layernorm",
                        },
                        "test_bleu": test_bleu,
                        "train_args": train_args,
                    })
                    print(f"  {exp_name}: Test BLEU = {test_bleu:.2f}")
                except Exception as e:
                    print(f"  Error evaluating {exp_name}: {e}")
    
    # 保存所有结果到统一文件
    output_path = Path("checkpoints/transformer") / "all_experiments_results.json"
    # 如果文件已存在，读取并合并
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    else:
        all_results = []
    
    all_results.extend(results)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    print(f"Experiments completed: {success_count}/{len(experiments)}")
    print(f"Results saved to: {output_path}")
    print("="*60)


if __name__ == "__main__":
    main()


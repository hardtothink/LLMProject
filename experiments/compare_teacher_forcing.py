"""
实验 2: Teacher Forcing 策略对比
对比 Teacher Forcing (1.0), Mixed (0.5), Free Running (0.0) 三种训练策略
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_experiment(exp_name: str, teacher_forcing_ratio: float, test_jsonl: str = None):
    """运行单个 teacher forcing 实验"""
    print(f"\n{'='*60}")
    print(f"Training: {exp_name}")
    print(f"  - Teacher Forcing Ratio: {teacher_forcing_ratio}")
    print(f"{'='*60}\n")
    
    save_dir = Path("checkpoints/rnn") / exp_name
    
    cmd = [
        sys.executable,
        "-m", "src.train_rnn",
        "--attn_method", "dot",  # 固定使用 dot-product attention
        "--teacher_forcing_ratio", str(teacher_forcing_ratio),
        "--save_dir", str(save_dir),
        "--exp_name", exp_name,
    ]
    
    if test_jsonl:
        cmd.extend(["--test_jsonl", test_jsonl])
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Error: Experiment {exp_name} failed!")
        return False
    return True


def main():
    """运行所有 teacher forcing 对比实验"""
    import argparse
    import json
    import os
    import torch
    from evaluate import evaluate_rnn, load_rnn_model
    from dataset import JsonlNMTDataset, create_dataloader
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    
    parser = argparse.ArgumentParser(description="RNN Teacher Forcing 策略对比实验")
    parser.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（训练完成后评估）")
    parser.add_argument("--train_jsonl", type=str, default=train_path, help="训练集路径（用于构建词表）")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    print("="*60)
    print("RNN Experiment 2: Teacher Forcing Strategy Comparison")
    print("="*60)
    print("Comparing: Teacher Forcing (1.0), Mixed (0.5), Free Running (0.0)")
    print("Fixed: Attention Method = dot")
    
    # 创建结果目录
    Path("checkpoints/rnn").mkdir(parents=True, exist_ok=True)
    
    experiments = [
        ("attn_dot_tf1.0", 1.0),
        ("attn_dot_tf0.5", 0.5),
        ("attn_dot_tf0.0", 0.0),
    ]
    
    device = torch.device(args.device)
    results = []
    success_count = 0
    
    for exp_name, tf_ratio in experiments:
        if run_experiment(exp_name, tf_ratio, args.test_jsonl):
            success_count += 1
            # 评估模型并记录结果
            ckpt_path = Path("checkpoints/rnn") / exp_name / "best.pt"
            if ckpt_path.exists():
                try:
                    model, src_vocab, tgt_vocab = load_rnn_model(str(ckpt_path), device)
                    ckpt_dir = str(ckpt_path.parent)
                    wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
                    if not os.path.exists(wordpiece_path):
                        wordpiece_path = None
                    test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
                    test_loader = create_dataloader(test_ds, src_vocab, tgt_vocab, batch_size=32, shuffle=False)
                    test_bleu = evaluate_rnn(model, test_loader, src_vocab, tgt_vocab, device)
                    
                    # 读取训练参数
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    train_args = ckpt.get("args", {})
                    
                    results.append({
                        "exp_name": exp_name,
                        "model_type": "RNN",
                        "experiment": "teacher_forcing_comparison",
                        "config": {
                            "attention_method": "dot",
                            "teacher_forcing_ratio": tf_ratio,
                        },
                        "test_bleu": test_bleu,
                        "train_args": train_args,
                    })
                    print(f"  {exp_name}: Test BLEU = {test_bleu:.2f}")
                except Exception as e:
                    print(f"  Error evaluating {exp_name}: {e}")
    
    # 保存所有结果到统一文件
    output_path = Path("checkpoints/rnn") / "all_experiments_results.json"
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


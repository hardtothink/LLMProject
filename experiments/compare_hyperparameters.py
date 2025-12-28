"""
实验: 超参数敏感性分析
对比不同的 batch size, learning rate, 和 model scale
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_experiment(
    exp_name: str,
    batch_size: int = None,
    lr: float = None,
    d_model: int = None,
    nhead: int = None,
    num_layers: int = None,
    dim_ff: int = None,
    test_jsonl: str = None,
):
    """运行单个超参数实验"""
    print(f"\n{'='*60}")
    print(f"Training: {exp_name}")
    params = []
    if batch_size is not None:
        params.append(f"batch_size={batch_size}")
    if lr is not None:
        params.append(f"lr={lr}")
    if d_model is not None:
        params.append(f"d_model={d_model}")
    if nhead is not None:
        params.append(f"nhead={nhead}")
    if num_layers is not None:
        params.append(f"num_layers={num_layers}")
    if dim_ff is not None:
        params.append(f"dim_ff={dim_ff}")
    print(f"  - Parameters: {', '.join(params)}")
    print(f"{'='*60}\n")
    
    save_dir = Path("checkpoints/transformer") / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable,
        "-m", "src.train_transformer",
        "--pos_encoding", "absolute",  # 固定
        "--norm_type", "layernorm",  # 固定
        "--save_dir", str(save_dir),
        "--epochs", "10",
    ]
    
    if batch_size is not None:
        cmd.extend(["--batch_size", str(batch_size)])
    if lr is not None:
        cmd.extend(["--lr", str(lr)])
    if d_model is not None:
        cmd.extend(["--d_model", str(d_model)])
    if nhead is not None:
        cmd.extend(["--nhead", str(nhead)])
    if num_layers is not None:
        cmd.extend(["--num_encoder_layers", str(num_layers)])
        cmd.extend(["--num_decoder_layers", str(num_layers)])
    if dim_ff is not None:
        cmd.extend(["--dim_ff", str(dim_ff)])
    
    if test_jsonl:
        cmd.extend(["--test_jsonl", test_jsonl])
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Error: Experiment {exp_name} failed!")
        return False
    return True


def main():
    """运行所有超参数敏感性实验"""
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
    
    parser = argparse.ArgumentParser(description="Transformer 超参数敏感性分析实验")
    parser.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（训练完成后评估）")
    parser.add_argument("--train_jsonl", type=str, default=train_path, help="训练集路径（用于构建词表）")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    print("="*60)
    print("Transformer Experiment 3: Hyperparameter Sensitivity Analysis")
    print("="*60)
    print("Varying: batch size, learning rate, model scale")
    print("Fixed: absolute position encoding, LayerNorm")
    
    # 创建结果目录
    Path("checkpoints/transformer").mkdir(parents=True, exist_ok=True)
    
    experiments = []
    
    # 1. Batch Size 实验
    batch_sizes = [32, 128]
    print(f"\n1. Batch Size Experiments: {batch_sizes}")
    for bs in batch_sizes:
        experiments.append((
            f"hp_batch_{bs}",
            {"batch_size": bs}
        ))
    
    # 2. Learning Rate 实验
    learning_rates = [1e-4, 1e-3]
    print(f"2. Learning Rate Experiments: {learning_rates}")
    for lr in learning_rates:
        experiments.append((
            f"hp_lr_{lr}",
            {"lr": lr}
        ))
    
    # 3. Model Scale 实验
    model_scales = [
        {"d_model": 128, "nhead": 2, "num_layers": 2, "dim_ff": 256, "name": "small"},
        {"d_model": 512, "nhead": 8, "num_layers": 6, "dim_ff": 1024, "name": "large"},
    ]
    print(f"3. Model Scale Experiments: {[s['name'] for s in model_scales]}")
    for scale in model_scales:
        scale_copy = scale.copy()
        name = scale_copy.pop("name")
        experiments.append((
            f"hp_scale_{name}",
            scale_copy
        ))
    
    device = torch.device(args.device)
    results = []
    success_count = 0
    
    for exp_name, params in experiments:
        if run_experiment(exp_name, test_jsonl=args.test_jsonl, **params):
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
                    
                    # 确定实验类型
                    if "batch" in exp_name:
                        exp_type = "hyperparameter_batch_size"
                    elif "lr" in exp_name:
                        exp_type = "hyperparameter_learning_rate"
                    elif "scale" in exp_name:
                        exp_type = "hyperparameter_model_scale"
                    else:
                        exp_type = "hyperparameter_other"
                    
                    results.append({
                        "exp_name": exp_name,
                        "model_type": "Transformer",
                        "experiment": exp_type,
                        "config": {
                            "position_encoding": "absolute",
                            "norm_type": "layernorm",
                            **params,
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
    print("\nExperiment breakdown:")
    print(f"  - Batch Size: {len(batch_sizes)} experiments ({batch_sizes})")
    print(f"  - Learning Rate: {len(learning_rates)} experiments ({learning_rates})")
    print(f"  - Model Scale: {len(model_scales)} experiments ({[s['name'] for s in model_scales]})")
    print("="*60)


if __name__ == "__main__":
    main()


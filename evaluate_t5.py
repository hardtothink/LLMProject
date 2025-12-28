#!/usr/bin/env python
"""
T5 模型测试集评估脚本
在测试集上评估 T5 微调模型，计算并输出 BLEU 分数
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5Tokenizer

from src.utils import compute_bleu_corpus


def evaluate_t5_on_testset(
    model_dir: str,
    test_jsonl: str,
    device: torch.device,
    max_length: int = 128,
    num_beams: int = 4,
    show_examples: int = 2,
) -> float:
    """
    在测试集上评估 T5 模型，返回 BLEU 分数
    
    Args:
        model_dir: T5 模型目录路径
        test_jsonl: 测试集 JSONL 文件路径
        device: 计算设备
        max_length: 最大生成长度
        num_beams: Beam search 束宽
        show_examples: 显示示例数量
    
    Returns:
        BLEU 分数 (0-1)
    """
    print("=" * 60)
    print("T5 模型测试集评估")
    print("=" * 60)
    print(f"模型路径: {model_dir}")
    print(f"测试集路径: {test_jsonl}")
    print(f"设备: {device}")
    print(f"最大长度: {max_length}, Beam size: {num_beams}")
    print("=" * 60)
    
    # 加载模型和tokenizer
    print("\n加载 T5 模型...")
    
    # 检查路径是否存在
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")
    
    # 检查必要的文件是否存在
    required_files = ["config.json", "spiece.model", "tokenizer_config.json"]
    for file in required_files:
        file_path = os.path.join(model_dir, file)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"模型文件缺失: {file_path}")
    
    try:
        tokenizer = T5Tokenizer.from_pretrained(model_dir)
        model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
        model.eval()
        print("模型加载完成！\n")
    except Exception as e:
        raise RuntimeError(f"加载模型失败: {e}\n请确保模型路径正确且模型文件完整。") from e
    
    # 读取测试集并评估
    all_references = []
    all_predictions = []
    prefix = "translate Chinese to English: "
    example_count = 0
    
    print("开始评估...")
    with open(test_jsonl, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    for line in tqdm(lines, desc="评估进度"):
        if not line.strip():
            continue
        
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        
        # 读取 zh 和 en 字段
        if "zh" not in obj or "en" not in obj:
            continue
        
        zh_text = str(obj.get("zh", "")).strip()
        en_text = str(obj.get("en", "")).strip()
        
        if not zh_text or not en_text:
            continue
        
        # 预测
        input_text = prefix + zh_text
        inputs = tokenizer(
            [input_text],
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
        
        pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 转换为 token 列表（按空格分割）
        pred_tokens = pred_text.split()
        ref_tokens = en_text.split()
        
        all_predictions.append(pred_tokens)
        all_references.append(ref_tokens)  # BLEU计算需要List[List[str]]格式
        
        # 输出前几个例子
        if example_count < show_examples:
            print(f"\n示例 {example_count + 1}:")
            print(f"  源文: {zh_text}")
            print(f"  参考: {en_text}")
            print(f"  预测: {pred_text}")
            example_count += 1
    
    # 计算 BLEU 分数
    print("\n" + "=" * 60)
    print("计算 BLEU 分数...")
    print("=" * 60)
    
    # compute_bleu_corpus期望references是List[List[str]]，每个样本一个参考
    bleu_score = compute_bleu_corpus(
        references=all_references,
        predictions=all_predictions,
        max_n=4,
        smoothing=True,
        debug=True,
    )
    
    # 输出结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"测试集样本数: {len(all_predictions)}")
    print(f"BLEU-4 分数: {bleu_score:.6f}")
    print(f"BLEU-4 分数 (百分比): {bleu_score * 100:.4f}%")
    print("=" * 60)
    
    return bleu_score


def main():
    parser = argparse.ArgumentParser(
        description="在测试集上评估 T5 微调模型并计算 BLEU 分数",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认路径评估 T5 模型
  python evaluate_t5.py

  # 指定模型路径和测试集路径
  python evaluate_t5.py --model_dir checkpoints/t5 --test_jsonl dataset_zh_en/test.jsonl

  # 调整生成参数
  python evaluate_t5.py --max_length 256 --num_beams 8
        """,
    )
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    # T5模型默认保存在项目根目录的checkpoints/t5，不是src/checkpoints/t5
    default_model_dir = os.path.join(project_root, "src", "checkpoints", "t5")
    default_test_jsonl = os.path.join(project_root, "dataset_zh_en", "test.jsonl")
    
    parser.add_argument(
        "--model_dir",
        type=str,
        default=default_model_dir,
        help=f"T5 模型目录路径 (默认: {default_model_dir})",
    )
    parser.add_argument(
        "--test_jsonl",
        type=str,
        default=default_test_jsonl,
        help=f"测试集 JSONL 文件路径 (默认: {default_test_jsonl})",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="最大生成长度 (默认: 128)",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Beam search 束宽 (默认: 4)",
    )
    parser.add_argument(
        "--show_examples",
        type=int,
        default=2,
        help="显示示例数量 (默认: 2)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="计算设备 (默认: cuda if available else cpu)",
    )
    
    args = parser.parse_args()
    
    # 检查文件是否存在，如果不存在则尝试查找
    if not os.path.exists(args.model_dir):
        print(f"错误: 模型目录不存在: {args.model_dir}")
        print("\n正在查找可能的模型位置...")
        
        # 尝试查找可能的模型位置
        possible_paths = [
            os.path.join(project_root, "checkpoints", "t5"),
            os.path.join(project_root, "src", "checkpoints", "t5"),
            os.path.join(project_root, "checkpoints", "t5-small"),
        ]
        
        found_models = []
        for path in possible_paths:
            if os.path.exists(path):
                # 检查是否包含必要的文件
                required_files = ["config.json", "spiece.model"]
                if all(os.path.exists(os.path.join(path, f)) for f in required_files):
                    found_models.append(path)
        
        if found_models:
            print("找到以下可能的模型位置:")
            for i, path in enumerate(found_models, 1):
                print(f"  {i}. {path}")
            print(f"\n请使用 --model_dir 参数指定正确的路径，例如:")
            print(f"  python evaluate_t5.py --model_dir {found_models[0]}")
        else:
            print("未找到 T5 模型。请先运行以下命令训练模型:")
            print("  python src/train_t5.py")
            print("\n或者使用 --model_dir 参数指定模型路径")
        return
    
    if not os.path.exists(args.test_jsonl):
        print(f"错误: 测试集文件不存在: {args.test_jsonl}")
        print("请指定正确的测试集路径")
        return
    
    device = torch.device(args.device)
    
    # 评估
    try:
        bleu_score = evaluate_t5_on_testset(
            model_dir=args.model_dir,
            test_jsonl=args.test_jsonl,
            device=device,
            max_length=args.max_length,
            num_beams=args.num_beams,
            show_examples=args.show_examples,
        )
        
        print(f"\n评估完成！最终 BLEU-4 分数: {bleu_score:.6f} ({bleu_score * 100:.4f}%)")
        
    except Exception as e:
        print(f"\n评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()


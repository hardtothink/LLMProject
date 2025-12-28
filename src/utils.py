from __future__ import annotations

import math
from collections import Counter
from typing import List


def _get_ngrams(tokens: List[str], n: int) -> Counter:
    """获取 n-gram 的计数（基础函数，必须定义）"""
    if len(tokens) < n:
        return Counter()
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return Counter(ngrams)


def _compute_corpus_precision(
        references: List[List[str]],
        predictions: List[List[str]],
        n: int,
) -> float:
    """语料库级的n-gram精度计算（符合标准BLEU定义）"""
    total_matches = 0  # 语料库所有n-gram的匹配数（截断后）
    total_pred_ngrams = 0  # 语料库所有预测的n-gram总数

    for ref, pred in zip(references, predictions):
        ref_ngrams = _get_ngrams(ref, n)
        pred_ngrams = _get_ngrams(pred, n)

        # 累加当前样本的预测n-gram总数
        total_pred_ngrams += sum(pred_ngrams.values())

        # 计算当前样本的截断匹配数
        ref_counts = ref_ngrams.copy()
        for ngram, count in pred_ngrams.items():
            total_matches += min(count, ref_counts.get(ngram, 0))

    if total_pred_ngrams == 0:
        return 0.0
    return total_matches / total_pred_ngrams


def _compute_corpus_brevity_penalty(
        references: List[List[str]],
        predictions: List[List[str]],
) -> float:
    """语料库级的长度惩罚（符合标准BLEU定义）"""
    total_ref_len = sum(len(ref) for ref in references)
    total_pred_len = sum(len(pred) for pred in predictions)

    if total_pred_len == 0:
        return 0.0
    if total_ref_len == 0:
        return 0.0
    # 标准BLEU长度惩罚公式：min(1, output-length / reference-length)
    return min(1.0, total_pred_len / total_ref_len)


def compute_bleu_corpus(
        references: List[List[str]],
        predictions: List[List[str]],
        max_n: int = 4,
        smoothing: bool = True,
        debug: bool = False,
) -> float:
    """
    标准语料库级BLEU分数计算（0-1之间，乘以100得到百分比）
    Args:
        references: 每个样本的参考token列表（List[List[str]]）
        predictions: 每个样本的预测token列表（List[List[str]]）
        max_n: 最大n-gram阶数（默认4）
        smoothing: 是否平滑（避免0值导致几何平均为0）
        debug: 是否输出调试信息
    Returns:
        BLEU分数（0-1）
    """
    # 校验输入长度一致
    if len(references) != len(predictions):
        raise ValueError(f"References({len(references)}) and predictions({len(predictions)}) length mismatch")
    if len(references) == 0:
        return 0.0

    # 计算各阶n-gram精度（语料库级汇总）
    precisions = []
    for n in range(1, max_n + 1):
        prec = _compute_corpus_precision(references, predictions, n)
        precisions.append(prec)
        if debug:
            print(f"  Precision-{n}: {prec:.6f}")

    # 所有精度为0则返回0
    if all(p == 0.0 for p in precisions):
        if debug:
            print("  所有精度为0，返回0.0")
        return 0.0

    # 计算精度乘积：∏ precision_i（不是几何平均）
    # 根据公式：BLEU-4 = min(1, output-length/reference-length) × ∏ precision_i
    if smoothing:
        # 平滑处理：对每个precision添加小的epsilon避免0值
        epsilon = 1e-10
        smoothed_prec = [max(p, epsilon) for p in precisions]
        product = 1.0
        for p in smoothed_prec:
            product *= p
        if debug:
            print(f"  平滑后精度: {smoothed_prec}")
            print(f"  精度乘积: {product:.10f}")
    else:
        # 无平滑：直接计算乘积，如果有任意precision为0则返回0
        if min(precisions) == 0:
            if debug:
                print("  有精度为0（无平滑），返回0.0")
            return 0.0
        product = 1.0
        for p in precisions:
            product *= p
        if debug:
            print(f"  精度乘积: {product:.10f}")

    # 计算语料库级长度惩罚
    bp = _compute_corpus_brevity_penalty(references, predictions)
    if debug:
        total_ref_len = sum(len(ref) for ref in references)
        total_pred_len = sum(len(pred) for pred in predictions)
        print(f"  总参考长度: {total_ref_len}")
        print(f"  总预测长度: {total_pred_len}")
        print(f"  长度惩罚 (BP): {bp:.6f}")

    # 最终BLEU分数 = 长度惩罚 × 精度乘积
    # BLEU-4 = min(1, output-length/reference-length) × ∏ precision_i
    bleu_score = bp * product
    if debug:
        print(f"  最终BLEU分数: {bleu_score:.10f} (BP={bp:.6f} × Product={product:.10f})")
    return bleu_score
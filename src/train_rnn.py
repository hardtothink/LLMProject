from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from dataset import JsonlNMTDataset, build_vocabs, create_dataloader, Vocab
from src.models.rnn_nmt import RNNAttentionNMT
from src.utils import compute_bleu_corpus
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RNN+Attention NMT")
    # 获取项目根目录（父目录）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 构造数据集文件的路径
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    valid_path = os.path.join(dataset_dir, "valid.jsonl")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    # 使用构造好的路径作为默认值
    p.add_argument("--train_jsonl", type=str, default=train_path)
    p.add_argument("--valid_jsonl", type=str, default=valid_path)
    p.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（训练完成后评估）")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--teacher_forcing_ratio", type=float, default=1.0)
    p.add_argument(
        "--attn_method", 
        type=str, 
        default="dot", 
        choices=["dot", "multiplicative", "additive", "general"],  # "general" 作为 "multiplicative" 的别名
        help="注意力机制：dot (dot-product), multiplicative, additive"
    )
    p.add_argument("--save_dir", type=str, default="checkpoints/rnn")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--exp_name", type=str, default=None, help="实验名称（用于结果记录）")
    return p.parse_args()


def train():
    args = parse_args()
    device = torch.device(args.device)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # WordPiece tokenizer 路径
    wordpiece_path = os.path.join(args.save_dir, "wordpiece_tokenizer.json")
    
    # 如果 WordPiece tokenizer 不存在，先训练它
    if not os.path.exists(wordpiece_path):
        print("Training WordPiece tokenizer for English...")
        from dataset import train_wordpiece_tokenizer, extract_en_texts
        train_wordpiece_tokenizer(
            extract_en_texts([args.train_jsonl]),
            wordpiece_path,
            vocab_size=30000,
        )
        print(f"WordPiece tokenizer saved to {wordpiece_path}")
    
    # 使用训练好的 WordPiece tokenizer 加载数据
    train_ds = JsonlNMTDataset(args.train_jsonl, wordpiece_tokenizer_path=wordpiece_path)
    valid_ds = JsonlNMTDataset(args.valid_jsonl, wordpiece_tokenizer_path=wordpiece_path)
    
    # 构建词表（不再训练 WordPiece，因为已经训练好了）
    src_vocab, tgt_vocab = build_vocabs(
        [train_ds],
        train_wordpiece=False,
        jsonl_paths_for_wordpiece=None,
    )

    train_loader = create_dataloader(
        train_ds, src_vocab, tgt_vocab, batch_size=args.batch_size, shuffle=True
    )
    valid_loader = create_dataloader(
        valid_ds, src_vocab, tgt_vocab, batch_size=args.batch_size, shuffle=False
    )

    model = RNNAttentionNMT(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        attn_method=args.attn_method,
    ).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)
    optim = Adam(model.parameters(), lr=args.lr)

    def run_epoch(loader, train_mode: bool):
        if train_mode:
            model.train()
        else:
            model.eval()
        total_loss = 0.0
        total_tokens = 0
        all_references = []
        all_predictions = []
        
        for src_ids, src_mask, tgt_ids, tgt_mask in tqdm(loader, desc="train" if train_mode else "valid"):
            src_ids = src_ids.to(device)
            src_mask = src_mask.to(device)
            tgt_ids = tgt_ids.to(device)
            # decoder 预测 t=1..T-1，对应标签为 t=1..T-1
            logits = model(
                src_ids,
                src_mask,
                tgt_ids,
                teacher_forcing_ratio=args.teacher_forcing_ratio if train_mode else 1.0,
            )  # [B, T-1, V]
            gold = tgt_ids[:, 1:]  # [B, T-1]
            loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))

            if train_mode:
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optim.step()
            else:
                # 验证阶段：计算 BLEU
                with torch.no_grad():
                    pred_ids = model.greedy_decode(
                        src_ids, src_mask, 
                        bos_id=tgt_vocab.bos_id, 
                        eos_id=tgt_vocab.eos_id
                    )
                    # 解码预测和参考
                    for i in range(pred_ids.size(0)):
                        pred_tokens = tgt_vocab.decode(pred_ids[i].tolist(), remove_special=True)
                        ref_tokens = tgt_vocab.decode(tgt_ids[i].tolist(), remove_special=True)
                        all_predictions.append(pred_tokens)
                        all_references.append(ref_tokens)

            num_tokens = gold.ne(tgt_vocab.pad_id).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
        
        avg_loss = total_loss / max(total_tokens, 1)
        bleu_score = 0.0
        if not train_mode:
            if len(all_references) > 0:
                bleu_score = compute_bleu_corpus(all_references, all_predictions) * 100  # 转换为百分比
            else:
                print(f"Warning: No references collected for BLEU calculation (train_mode={train_mode})")
        return avg_loss, bleu_score

    best_valid = float("inf")
    best_bleu = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(train_loader, train_mode=True)
        valid_loss, valid_bleu = run_epoch(valid_loader, train_mode=False)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} valid_loss={valid_loss:.4f} valid_bleu={valid_bleu:.6f}")
        # 根据 BLEU 分数保存最佳模型
        if valid_bleu > best_bleu:
            best_bleu = valid_bleu
            best_valid = valid_loss
            ckpt = {
                "model_state": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "args": vars(args),
            }
            torch.save(ckpt, Path(args.save_dir) / "best.pt")
            print(f"Saved best model (BLEU: {best_bleu:.2f}).")
    
    # 训练结束后输出最终结果
    print("\n" + "="*50)
    print("Training completed!")
    if args.exp_name:
        print(f"Experiment: {args.exp_name}")
    print(f"Best validation loss: {best_valid:.4f}")
    print(f"Best validation BLEU: {best_bleu:.6f}")
    print(f"Model saved to: {Path(args.save_dir) / 'best.pt'}")
    
    # 在测试集上评估（如果提供了测试集）
    if args.test_jsonl:
        print("\n" + "="*50)
        print("Evaluating on test set...")
        print("="*50)
        from evaluate import evaluate_rnn, load_rnn_model
        
        # 加载最佳模型
        ckpt_path = Path(args.save_dir) / "best.pt"
        test_model, test_src_vocab, test_tgt_vocab = load_rnn_model(str(ckpt_path), device)
        
        # 加载测试集
        ckpt_dir = str(Path(args.save_dir))
        wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
        if not os.path.exists(wordpiece_path):
            wordpiece_path = None
        
        test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
        test_loader = create_dataloader(test_ds, test_src_vocab, test_tgt_vocab, batch_size=32, shuffle=False)
        
        # 评估
        test_bleu = evaluate_rnn(test_model, test_loader, test_src_vocab, test_tgt_vocab, device)
        print(f"\nTest BLEU Score: {test_bleu:.6f}")
        print("="*50)
    else:
        print("="*50)
    
    # 保存实验结果到 JSON（如果指定了实验名称）
    if args.exp_name:
        results_file = Path(args.save_dir).parent / "experiments_summary.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        result_entry = {
            "exp_name": args.exp_name,
            "attn_method": args.attn_method,
            "teacher_forcing_ratio": args.teacher_forcing_ratio,
            "best_bleu": best_bleu,
            "best_loss": best_valid,
            "checkpoint": str(Path(args.save_dir) / "best.pt"),
        }
        
        # 读取现有结果
        all_results = []
        if results_file.exists():
            with open(results_file, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        
        # 更新或添加结果
        updated = False
        for i, r in enumerate(all_results):
            if r.get("exp_name") == args.exp_name:
                all_results[i] = result_entry
                updated = True
                break
        if not updated:
            all_results.append(result_entry)
        
        # 保存
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to: {results_file}")


if __name__ == "__main__":
    train()



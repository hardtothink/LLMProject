from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from dataset import JsonlNMTDataset, build_vocabs, create_dataloader, Vocab
from src.models.transformer_nmt import TransformerNMT
from src.utils import compute_bleu_corpus


def parse_args() -> argparse.Namespace:
    import os
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    valid_path = os.path.join(dataset_dir, "valid.jsonl")
    test_path = os.path.join(dataset_dir, "test.jsonl")
    
    p = argparse.ArgumentParser(description="Train Transformer NMT from scratch")
    p.add_argument("--train_jsonl", type=str, default=train_path)
    p.add_argument("--valid_jsonl", type=str, default=valid_path)
    p.add_argument("--test_jsonl", type=str, default=test_path, help="测试集路径（训练完成后评估）")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_encoder_layers", type=int, default=4)
    p.add_argument("--num_decoder_layers", type=int, default=4)
    p.add_argument("--dim_ff", type=int, default=512)
    p.add_argument(
        "--pos_encoding",
        type=str,
        default="absolute",
        choices=["absolute", "relative", "none"],
    )
    p.add_argument(
        "--norm_type",
        type=str,
        default="layernorm",
        choices=["layernorm", "rmsnorm"],
    )
    p.add_argument("--save_dir", type=str, default="checkpoints/transformer")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def train():
    args = parse_args()
    device = torch.device(args.device)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    import os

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

    model = TransformerNMT(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_ff,
        pos_encoding=args.pos_encoding,
        norm_type=args.norm_type,
        pad_id=src_vocab.pad_id,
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
            logits, gold = model(src_ids, src_mask, tgt_ids)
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
                        src_ids, 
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
            print(f"Saved best Transformer model (BLEU: {best_bleu:.2f}).")
    
    # 训练结束后输出最终结果
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best validation loss: {best_valid:.4f}")
    print(f"Best validation BLEU: {best_bleu:.6f}")
    print(f"Model saved to: {Path(args.save_dir) / 'best.pt'}")
    
    # 在测试集上评估（如果提供了测试集）
    if args.test_jsonl:
        print("\n" + "="*50)
        print("Evaluating on test set...")
        print("="*50)
        from evaluate import evaluate_transformer, load_transformer_model
        
        # 加载最佳模型
        ckpt_path = Path(args.save_dir) / "best.pt"
        test_model, test_src_vocab, test_tgt_vocab = load_transformer_model(str(ckpt_path), device)
        
        # 加载测试集
        ckpt_dir = str(Path(args.save_dir))
        wordpiece_path = os.path.join(ckpt_dir, "wordpiece_tokenizer.json")
        if not os.path.exists(wordpiece_path):
            wordpiece_path = None
        
        test_ds = JsonlNMTDataset(args.test_jsonl, wordpiece_tokenizer_path=wordpiece_path)
        test_loader = create_dataloader(test_ds, test_src_vocab, test_tgt_vocab, batch_size=32, shuffle=False)
        
        # 评估
        test_bleu = evaluate_transformer(test_model, test_loader, test_src_vocab, test_tgt_vocab, device)
        print(f"\nTest BLEU Score: {test_bleu:.6f}")
        print("="*50)
    else:
        print("="*50)


if __name__ == "__main__":
    train()



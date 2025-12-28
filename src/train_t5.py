from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from datasets import Dataset
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,  # 使用T5Tokenizer而不是T5TokenizerFast，更兼容
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    import os
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_dir = os.path.join(project_root, "dataset_zh_en")
    train_path = os.path.join(dataset_dir, "train_100k.jsonl")
    valid_path = os.path.join(dataset_dir, "valid.jsonl")
    
    p = argparse.ArgumentParser(description="Fine-tune T5 for Zh-En NMT")
    p.add_argument("--train_jsonl", type=str, default=train_path)
    p.add_argument("--valid_jsonl", type=str, default=valid_path)
    p.add_argument("--pretrained_model", type=str, default="./models/t5-small",
                   help="预训练模型名称或本地路径（如：t5-small 或 ./models/t5-small）")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max_source_length", type=int, default=128)
    p.add_argument("--max_target_length", type=int, default=128)
    # 使用绝对路径，确保无论从哪里运行都保存到项目根目录
    default_output_dir = os.path.join(project_root, "checkpoints", "t5")
    p.add_argument("--output_dir", type=str, default=default_output_dir)
    return p.parse_args()


def load_jsonl(path: str) -> Dict[str, list]:
    src_list, tgt_list = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            
            # 读取 zh 和 en 字段
            if "zh" not in obj or "en" not in obj:
                continue
            
            zh_text = str(obj.get("zh", "")).strip()
            en_text = str(obj.get("en", "")).strip()
            
            if zh_text and en_text:
                src_list.append(zh_text)
                tgt_list.append(en_text)
    
    return {"src": src_list, "tgt": tgt_list}


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    train_data = Dataset.from_dict(load_jsonl(args.train_jsonl))
    valid_data = Dataset.from_dict(load_jsonl(args.valid_jsonl))

    model = T5ForConditionalGeneration.from_pretrained(args.pretrained_model)
    # 使用T5Tokenizer（慢速版本），更兼容SentencePiece模型文件
    tokenizer = T5Tokenizer.from_pretrained(args.pretrained_model)

    prefix = "translate Chinese to English: "

    def preprocess(examples):
        inputs = [prefix + s for s in examples["src"]]
        targets = examples["tgt"]
        model_inputs = tokenizer(
            inputs,
            max_length=args.max_source_length,
            truncation=True,
        )
        labels = tokenizer(
            targets,
            max_length=args.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = train_data.map(preprocess, batched=True)
    valid_ds = valid_data.map(preprocess, batched=True)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",  # 新版本使用 eval_strategy
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=100,
        save_total_limit=2,
        save_strategy="epoch",
        # predict_with_generate 在某些版本中可能不支持，移除它
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()



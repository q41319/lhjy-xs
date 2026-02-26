#!/usr/bin/env python3
"""
=====================================================================
阶段2: SFT监督微调 - 完整的训练脚本
=====================================================================
使用Unsloth高效微调Qwen3-4B

使用方法:
    python 02_sft_training.py --data ./data.json --output ./model
"""

import argparse
import json
from pathlib import Path
import sys


def check_dependencies():
    """检查依赖"""
    try:
        import torch
        from unsloth import FastLanguageModel
        from trl import SFTTrainer
        from transformers import TrainingArguments
        return True
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请安装: pip install unsloth transformers trl accelerate bitsandbytes torch")
        return False


def format_data(example):
    """格式化训练数据"""
    instruction = example.get('instruction', '')
    input_text = example.get('input', '')
    output = example.get('output', '')
    
    if input_text:
        text = f"""### 问题
{instruction}

### 输入
{input_text}

### 回答
{output}"""
    else:
        text = f"""### 问题
{instruction}

### 回答
{output}"""
    
    return {'text': text}


def train(args):
    """执行训练"""
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    
    print(f"""
╔════════════════════════════════════════════════════════════════╗
║          SFT监督微调 - Qwen3-4B金融交易模型                      ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 加载模型
    print(f"加载模型: {args.model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
    )
    print(f"  模型参数量: {model.num_parameters() / 1e9:.2f}B")
    
    # 2. 添加LoRA
    print(f"设置LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    
    # 3. 加载数据
    print(f"加载数据: {args.data}")
    with open(args.data, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    print(f"  数据条数: {len(raw_data)}")
    
    train_dataset = [format_data(d) for d in raw_data]
    
    # 4. 训练
    print(f"开始训练...")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  学习率: {args.lr}")
    print(f"  Epochs: {args.epochs}")
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            warmup_steps=100,
            save_strategy='epoch',
            logging_steps=10,
        )
    )
    
    trainer.train()
    
    # 5. 保存
    print(f"保存模型到: {output_dir}")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    # 保存配置
    config = {
        'model_name': args.model,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
    }
    with open(output_dir / 'training_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nSFT训练完成!")


def main():
    parser = argparse.ArgumentParser(description="SFT监督微调")
    parser.add_argument("--data", type=str, required=True, help="训练数据文件")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="基座模型")
    parser.add_argument("--output", type=str, default="./qwen3-trade-sft", help="输出目录")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA r")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--max_seq", type=int, default=2048, help="最大序列长度")
    
    args = parser.parse_args()
    
    if not check_dependencies():
        sys.exit(1)
    
    train(args)


if __name__ == "__main__":
    main()
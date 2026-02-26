#!/usr/bin/env python3
"""
QLoRA 微调训练脚本
基于 NanoChat 架构进行加密货币交易策略微调
"""

import os
import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_int8_training,
    TaskType
)
from datasets import load_dataset
import json

def load_config():
    """加载配置"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def format_data_for_training(examples, tokenizer, max_length=512):
    """
    将数据格式化为训练格式
    
    训练数据格式:
    [指令] 分析以下加密货币数据并给出交易建议
    [输入] 时间序列特征数据
    [输出] 买入/卖出/持有 信号
    """
    texts = []
    labels = []
    
    for example in examples:
        if isinstance(example, str):
            data = json.loads(example)
        else:
            data = example
        
        # 构建提示-回复格式
        prompt = f"""你是一个专业的加密货币交易分析师。请根据以下K线数据和技术指标，分析市场走势并给出交易建议。

【K线数据】
- 时间: {data.get('timestamp', '')}
- 开盘价: {data.get('open', '')}
- 收盘价: {data.get('close', '')}
- 最高价: {data.get('high', '')}
- 最低价: {data.get('low', '')}
- 成交量: {data.get('volume', '')}

【技术指标】
- SMA7: {data.get('sma_7', '')}
- SMA25: {data.get('sma_25', '')}
- RSI: {data.get('rsi', '')}
- MACD: {data.get('macd', '')}
- 波动率: {data.get('volatility', '')}

请分析并给出交易建议:"""

        label_map = {1: '买入', -1: '卖出', 0: '持有'}
        response = f"交易建议: {label_map.get(data.get('label', 0), '持有')}"
        
        # 使用聊天模板格式化
        full_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
        texts.append(full_text)
        labels.append(response)
    
    # Tokenize
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )
    
    tokenized['labels'] = tokenized['input_ids'].clone()
    
    return tokenized

def main():
    print("🚀 开始QLoRA微调训练")
    
    # 加载配置
    config = load_config()
    model_name = config.get('model_name', 'nanochat')
    
    print(f"📦 加载基础模型: {model_name}")
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ 使用设备: {device}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型 (8-bit + QLoRA)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    
    # 准备模型进行int8训练
    model = prepare_model_for_int8_training(model)
    
    # 配置LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,                  # LoRA rank
        lora_alpha=32,         # LoRA alpha
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 加载训练数据
    print("📊 加载训练数据...")
    dataset = load_dataset('json', data_files='data/training_data.jsonl', split='train')
    
    # 格式化数据
    print("🔧 格式化训练数据...")
    train_dataset = dataset.map(
        lambda x: format_data_for_training(x, tokenizer),
        batched=False,
        remove_columns=dataset.column_names
    )
    
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir='checkpoints',
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        max_steps=1000,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        report_to='tensorboard',
        run_name='crypto-llm-qlora'
    )
    
    # 初始化Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # 开始训练
    print("🔥 开始训练...")
    trainer.train()
    
    # 保存模型
    print("💾 保存模型...")
    model.save_pretrained('checkpoints/final')
    tokenizer.save_pretrained('checkpoints/final')
    
    print("✅ 训练完成!")
    
    # 合并LoRA权重并保存为GGUF格式 (用于Ollama)
    print("🔄 导出为Ollama格式...")
    merge_and_export(model, tokenizer)

def merge_and_export(model, tokenizer):
    """合并LoRA权重并导出为GGUF格式"""
    # 合并权重
    merged_model = model.merge_and_unload()
    
    # 保存safetensors格式
    merged_model.save_pretrained(
        'models/crypto-quant-llm',
        safe_serialization=True
    )
    tokenizer.save_pretrained('models/crypto-quant-llm')
    
    # 推送到Hugging Face
    print("📤 推送到Hugging Face...")
    merged_model.push_to_hub(
        'YOUR_HF_USERNAME/crypto-quant-llm',
        commit_message="Initial QLoRA fine-tuned model"
    )
    tokenizer.push_to_hub('YOUR_HF_USERNAME/crypto-quant-llm')

if __name__ == '__main__':
    main()
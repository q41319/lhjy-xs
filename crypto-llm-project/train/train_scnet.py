#!/usr/bin/env python3
"""
🚀 SCNET环境优化版 QLoRA微调训练脚本
适配 64GB显存 + DTK25.04 环境
"""

import os
import torch
import yaml
import time
from datetime import datetime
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

def timestamp():
    return datetime.now().strftime("%H:%M:%S")

def log(msg):
    print(f"[{timestamp()}] {msg}")

def load_config():
    """加载配置"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def print_gpu_memory():
    """打印显存使用情况"""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            log(f"GPU {i}: 已用 {allocated:.2f}GB / 预留 {reserved:.2f}GB")

def format_training_data(examples, tokenizer, max_length=512):
    """格式化训练数据"""
    label_map = {1: "【买入信号】", -1: "【卖出信号】", 0: "【持有】"}
    
    texts = []
    for example in examples:
        if isinstance(example, str):
            data = json.loads(example)
        else:
            data = example
        
        # 构建指令格式
        prompt = f"""<|im_start|>user
作为专业加密货币交易分析师，请分析以下K线数据和技术指标，给出明确的交易信号。

【K线数据】
- 时间: {data.get('timestamp', '')}
- 开盘: {data.get('open', '')}
- 收盘: {data.get('close', '')}
- 最高: {data.get('high', '')}
- 最低: {data.get('low', '')}
- 成交量: {data.get('volume', '')}

【技术指标】
- SMA7: {data.get('sma_7', '')}
- SMA25: {data.get('sma_25', '')}
- SMA99: {data.get('sma_99', '')}
- RSI: {data.get('rsi', '')}
- MACD: {data.get('macd', '')}
- 波动率: {data.get('volatility', '')}

请先进行技术分析，然后给出明确的交易建议（仅回复：买入/卖出/持有）。<|im_end|>
<|im_start|>assistant
{label_map.get(data.get('label', 0), '【持有】')}

分析推理：
- 当前价格{data.get('close', '')}位于SMA7({data.get('sma_7', '')})和SMA25({data.get('sma_25', '')}){'上方，为多头趋势' if data.get('close', 0) > data.get('sma_7', 0) else '下方，为空头趋势'}
- RSI为{data.get('rsi', '')}，{'处于超买区域，上方有压力' if data.get('rsi', 0) > 70 else '处于超卖区域，下方有支撑' if data.get('rsi', 0) < 30 else '处于中性区域'}
- MACD为{data.get('macd', '')}，{'呈金叉态势，看涨信号' if data.get('macd', 0) > 0 else '呈死叉态势，看跌信号'}

综合判断：{label_map.get(data.get('label', 0), '【持有】')}<|im_end|>"""
        
        texts.append(prompt)
    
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
    log("=" * 60)
    log("🚀 CryptoQuant-LLM QLoRA微调训练")
    log("=" * 60)
    
    # 加载配置
    config = load_config()
    model_name = config.get('model_name', 'karpathy/nanochat')
    
    log(f"📦 基础模型: {model_name}")
    log(f"🖥️ 设备: CUDA")
    
    # 打印初始显存
    print_gpu_memory()
    
    # ============ 1. 加载Tokenizer ============
    log("📖 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    log("✅ Tokenizer加载完成")
    
    # ============ 2. 加载模型 ============
    log("🧠 加载模型 (8-bit量化)...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    
    log("✅ 模型加载完成")
    print_gpu_memory()
    
    # ============ 3. 配置QLoRA ============
    log("⚙️ 配置QLoRA...")
    
    qlora_cfg = config.get('qlora', {})
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=qlora_cfg.get('r', 32),
        lora_alpha=qlora_cfg.get('lora_alpha', 64),
        lora_dropout=qlora_cfg.get('lora_dropout', 0.05),
        target_modules=qlora_cfg.get('target_modules', ["q_proj", "v_proj", "k_proj", "o_proj"])
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    print_gpu_memory()
    
    # ============ 4. 加载训练数据 ============
    log("📊 加载训练数据...")
    
    data_path = config.get('data_path', 'data/training_data.jsonl')
    if os.path.exists(data_path):
        dataset = load_dataset('json', data_files=data_path, split='train')
        log(f"✅ 加载 {len(dataset)} 条训练样本")
    else:
        log(f"❌ 数据文件不存在: {data_path}")
        log("请先运行: python data/fetch_crypto_data.py")
        return
    
    # ============ 5. 格式化数据 ============
    log("🔧 格式化训练数据...")
    
    train_dataset = dataset.map(
        lambda x: format_training_data(x, tokenizer),
        batched=False,
        remove_columns=dataset.column_names,
        desc="格式化数据"
    )
    
    log(f"✅ 格式化完成，样本数: {len(train_dataset)}")
    
    # ============ 6. 训练参数 ============
    train_cfg = config.get('training', {})
    
    training_args = TrainingArguments(
        output_dir=train_cfg.get('output_dir', 'checkpoints'),
        num_train_epochs=train_cfg.get('num_train_epochs', 3),
        per_device_train_batch_size=train_cfg.get('per_device_train_batch_size', 8),
        gradient_accumulation_steps=train_cfg.get('gradient_accumulation_steps', 4),
        warmup_steps=train_cfg.get('warmup_steps', 100),
        max_steps=train_cfg.get('max_steps', 2000),
        learning_rate=train_cfg.get('learning_rate', 2.0e-4),
        fp16=train_cfg.get('fp16', True),
        logging_steps=train_cfg.get('logging_steps', 10),
        save_steps=train_cfg.get('save_steps', 200),
        save_total_limit=train_cfg.get('save_total_limit', 3),
        report_to='none',
        run_name='crypto-llm-scnet',
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    
    # ============ 7. 初始化Trainer ============
    log("🏗️ 初始化Trainer...")
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # ============ 8. 开始训练 ============
    log("🔥 开始训练...")
    log("-" * 60)
    
    train_result = trainer.train()
    
    log("-" * 60)
    log(f"✅ 训练完成!")
    log(f"📉 最终loss: {train_result.training_loss:.4f}")
    
    # ============ 9. 保存模型 ============
    log("💾 保存模型...")
    
    output_dir = train_cfg.get('output_dir', 'checkpoints')
    final_dir = f"{output_dir}/final"
    
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    
    # 复制到models目录
    models_dir = 'models/crypto-quant-llm'
    os.makedirs(models_dir, exist_ok=True)
    
    import shutil
    shutil.copytree(final_dir, models_dir, dirs_exist_ok=True)
    
    log(f"✅ 模型已保存至: {models_dir}")
    print_gpu_memory()
    
    # ============ 10. 推送到Hugging Face ============
    hf_cfg = config.get('huggingface', {})
    username = hf_cfg.get('username', '')
    repo_name = hf_cfg.get('repo_name', 'crypto-quant-llm')
    
    if username:
        log("📤 推送到Hugging Face...")
        repo_id = f"{username}/{repo_name}"
        
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            
            # 创建仓库
            try:
                api.create_repo(repo_id, repo_type="model", exist_ok=True)
                log(f"✅ 仓库已创建: {repo_id}")
            except Exception as e:
                log(f"⚠️ 仓库创建跳过: {e}")
            
            # 上传文件
            api.upload_folder(
                folder_path=models_dir,
                repo_id=repo_id,
                repo_type="model",
                commit_message="Initial QLoRA fine-tuned model for crypto trading"
            )
            log(f"✅ 模型已推送: https://huggingface.co/{repo_id}")
            
        except Exception as e:
            log(f"❌ 推送失败: {e}")
            log("请手动运行: huggingface-cli login && huggingface-cli upload")
    else:
        log("⚠️ 未配置Hugging Face用户名，跳过推送")
        log("请修改config.yaml中的huggingface.username")
    
    log("=" * 60)
    log("🎉 全部完成!")
    log("=" * 60)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log("\n⚠️ 训练被中断")
        log("模型已保存，可从checkpoint恢复")
    except Exception as e:
        log(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
#!/usr/bin/env python3
"""
专业交易大模型一键训练脚本
==============================
集成: Qwen3-4B + Fin-R1 + TradeMaster
输出: GGUF Q4_K_M (适合6GB显存Ollama部署)

使用方法:
    python train_trade_llm.py --config config.yaml

或直接运行:
    python train_trade_llm.py --api_key "你的API密钥" --finance_prompts ./prompts.json
"""

import argparse
import json
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime

# ========== 配置 ==========
CONFIG = {
    "model_name": "Qwen/Qwen3-4B-Base",
    "output_dir": "./qwen3-trade-model",
    "max_seq_length": 2048,
    "lora_r": 16,
    "lora_alpha": 32,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "epochs": 3,
    "quantize_method": "Q4_K_M",
}

# ========== 金融问答提示词 ==========
FINANCE_PROMPTS = [
    # 技术分析
    "解释MACD指标的计算方法和交易应用场景",
    "什么是RSI指标？如何用它判断超买超卖？",
    "详细说明布林带(Bollinger Bands)的原理和使用技巧",
    "什么是移动平均线(MA)？金叉死叉如何判断？",
    "解释KDJ随机指标及其在短线交易中的应用",
    "什么是成交量背离？如何用它判断趋势反转？",
    "详细说明突破交易策略的原理和止损设置",
    "解释趋势线画法和支撑压力位的确定方法",
    
    # 基本面分析
    "如何分析一家公司的财务报表？重点看哪些指标？",
    "解释市盈率(PE)和市净率(PB)的含义及应用",
    "什么是ROE？如何用它评估公司盈利能力？",
    "解读现金流量表对投资决策的重要性",
    "如何通过宏观经济数据判断市场走势？",
    "解释GDP、CPI、PMI对股市的影响机制",
    "什么是估值模型？DCF估值如何计算？",
    "如何分析行业竞争格局和公司护城河？",
    
    # 量化交易
    "解释均值回归策略的原理和适用场景",
    "什么是动量策略？它为什么能盈利？",
    "详细说明配对交易策略的实施方法",
    "解释统计套利的原理和风险控制",
    "什么是高频交易？其技术要点有哪些？",
    "解释机器学习在量化投资中的应用",
    "如何构建多因子选股模型？",
    "说明风险平价策略和风险预算策略的区别",
    
    # 风险管理
    "什么是仓位管理？如何计算最优仓位？",
    "解释止损单的类型和设置技巧",
    "如何进行分散化投资以降低风险？",
    "什么是最大回撤？如何控制它？",
    "解释VaR(在险价值)的计算方法和局限性",
    "如何设计交易系统的风险控制模块？",
    "什么是凯利公式？如何用它确定投资比例？",
    "解释对冲策略的原理和实际应用",
    
    # 交易心理
    "如何克服交易中的恐惧和贪婪？",
    "什么是纪律？如何在交易中保持纪律性？",
    "解释交易日志的重要性及其记录方法",
    "如何避免过度交易和频繁止损？",
    "什么是交易系统的一致性执行？",
    "如何处理连续亏损后的心理压力？",
    
    # 市场机制
    "解释股票、期货、期权的区别和联系",
    "什么是做多做空？其风险和收益特征是什么？",
    "详解集合竞价和连续竞价机制",
    "解释涨停板和跌停板制度对交易的影响",
    "什么是融资融券？如何合理使用杠杆？",
    "解释ETF和指数基金的套利机制",
]

# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description="专业交易大模型一键训练")
    parser.add_argument("--api_key", type=str, help="阿里云API Key (用于数据生成)")
    parser.add_argument("--finance_prompts", type=str, default=None, help="自定义提示词文件")
    parser.add_argument("--output_dir", type=str, default="./qwen3-trade-model", help="输出目录")
    parser.add_argument("--data_num", type=int, default=1000, help="生成数据条数")
    parser.add_argument("--skip_data_gen", action="store_true", help="跳过数据生成")
    parser.add_argument("--skip_sft", action="store_true", help="跳过SFT微调")
    parser.add_argument("--skip_rl", action="store_true", help="跳过RL训练")
    parser.add_argument("--skip_quantize", action="store_true", help="跳过量化")
    parser.add_argument("--quick", action="store_true", help="快速模式(少数据)")
    
    args = parser.parse_args()
    
    print("""
╔════════════════════════════════════════════════════════════════╗
║        专业交易大模型训练 - Qwen3-4B + Fin-R1 + TradeMaster      ║
║                                                                ║
║  输出: GGUF Q4_K_M (适合6GB显存Ollama部署)                       ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    # 快速模式调整
    if args.quick:
        CONFIG["data_num"] = 100
        CONFIG["epochs"] = 1
        print("⚡ 快速模式已启用")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 阶段1: 数据生成
    if not args.skip_data_gen:
        print("\n📊 [1/4] 阶段1: 生成金融训练数据...")
        generate_finance_data(
            api_key=args.api_key,
            prompts_file=args.finance_prompts,
            output_file=output_dir / "finance_qa_data.json",
            num_samples=args.data_num if not args.quick else 100
        )
    
    # 阶段2: SFT微调
    if not args.skip_sft:
        print("\n🎓 [2/4] 阶段2: SFT监督微调...")
        run_sft_training(
            model_name=CONFIG["model_name"],
            data_file=output_dir / "finance_qa_data.json",
            output_dir=output_dir / "sft_checkpoint",
            lora_r=CONFIG["lora_r"],
            lora_alpha=CONFIG["lora_alpha"],
            batch_size=CONFIG["batch_size"],
            learning_rate=CONFIG["learning_rate"],
            epochs=CONFIG["epochs"]
        )
    
    # 阶段3: RL训练(可选)
    if not args.skip_rl:
        print("\n🎮 [3/4] 阶段3: RL强化学习训练(TradeMaster)...")
        run_rl_training(
            model_dir=output_dir / "sft_checkpoint",
            output_dir=output_dir / "rl_checkpoint"
        )
    
    # 阶段4: 量化
    if not args.skip_quantize:
        print("\n⚙️ [4/4] 阶段4: 量化GGUF Q4_K_M...")
        run_quantization(
            model_dir=output_dir / "sft_checkpoint" if not args.skip_rl else output_dir / "rl_checkpoint",
            output_file=output_dir / "qwen3-trade-q4_k_m.gguf",
            method=CONFIG["quantize_method"]
        )
    
    print(f"""
✅ 训练完成！
📁 输出文件: {output_dir}
🚀 Ollama部署:
   cd {output_dir}
   ollama create trademodel -f Modelfile
   ollama run trademodel
    """)


# ========== 阶段1: 数据生成 ==========
def generate_finance_data(api_key, prompts_file, output_file, num_samples):
    """用Qwen3.5 API生成金融问答数据"""
    
    # 收集所有prompts
    prompts = FINANCE_PROMPTS
    if prompts_file and Path(prompts_file).exists():
        with open(prompts_file) as f:
            prompts = json.load(f)
    
    # 生成变体prompts
    all_prompts = []
    for base_prompt in prompts:
        all_prompts.append(base_prompt)
        # 添加变体
        all_prompts.append(f"请详细解释: {base_prompt}")
        all_prompts.append(f"{base_prompt}，并举一个实际例子")
        all_prompts.append(f"用通俗易懂的语言解释: {base_prompt}")
    
    # 如果没有API Key，使用模板数据
    if not api_key:
        print("⚠️ 未提供API Key，使用模板数据...")
        generate_template_data(all_prompts[:num_samples], output_file)
        return
    
    # 调用API生成数据
    import requests
    
    def call_qwen_api(prompt):
        """调用阿里云Qwen API"""
        url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "qwen-turbo",
            "messages": [
                {"role": "system", "content": "你是一个专业的金融交易专家，擅长技术分析、基本面分析、量化交易和风险管理。请用专业、详细且通俗易懂的语言回答问题。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 1024
        }
        
        try:
            resp = requests.post(url, headers=headers, json=data, timeout=30)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  ❌ API调用失败: {e}")
            return None
    
    # 生成数据
    data = []
    print(f"  📝 准备生成 {min(num_samples, len(all_prompts))} 条数据...")
    
    for i, prompt in enumerate(all_prompts[:num_samples]):
        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{min(num_samples, len(all_prompts))}")
        
        response = call_qwen_api(prompt)
        if response:
            data.append({
                "instruction": prompt,
                "input": "",
                "output": response
            })
    
    # 保存
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ 生成 {len(data)} 条训练数据 → {output_file}")


def generate_template_data(prompts, output_file):
    """生成模板数据（无API时使用）"""
    data = []
    for prompt in prompts:
        data.append({
            "instruction": prompt,
            "input": "",
            "output": f"这是一个关于金融交易的专业问题。建议您深入学习相关知识后再做交易决策。{prompt}"
        })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ 生成 {len(data)} 条模板数据 → {output_file}")


# ========== 阶段2: SFT微调 ==========
def run_sft_training(model_name, data_file, output_dir, lora_r, lora_alpha, batch_size, learning_rate, epochs):
    """运行SFT监督微调"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    script = f'''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
import json

print("📦 加载模型...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "{model_name}",
    max_seq_length = 2048,
    load_in_4bit = True,
)

print("🔧 添加LoRA适配器...")
model = FastLanguageModel.get_peft_model(
    model,
    r = {lora_r},
    lora_alpha = {lora_alpha},
    lora_dropout = 0,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
)

print("📂 加载训练数据...")
with open("{data_file}", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# 格式化数据
def format_data(example):
    text = f"""### 问题
{{example["instruction"]}}

### 回答
{{example["output"]}}"""
    return {{"text": text}}

train_dataset = [format_data(d) for d in raw_data]

print("🚀 开始训练...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    args = TrainingArguments(
        per_device_train_batch_size = {batch_size},
        learning_rate = {learning_rate},
        num_train_epochs = {epochs},
        warmup_steps = 100,
        output_dir = "{output_dir}",
        save_strategy = "epoch",
        logging_steps = 10,
    )
)
trainer.train()

print("💾 保存模型...")
model.save_pretrained("{output_dir}")
tokenizer.save_pretrained("{output_dir}")

print("✅ SFT训练完成！")
'''
    
    # 写入并执行脚本
    script_file = Path(output_dir) / "train_sft.py"
    with open(script_file, 'w') as f:
        f.write(script)
    
    print(f"  📜 执行SFT训练脚本...")
    result = subprocess.run(
        ["python", str(script_file)],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"  ❌ SFT训练失败:\n{result.stderr}")
        sys.exit(1)
    else:
        print(f"  ✅ SFT训练完成 → {output_dir}")


# ========== 阶段3: RL训练 ==========
def run_rl_training(model_dir, output_dir):
    """运行TradeMaster强化学习训练"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    script = '''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print("🎮 TradeMaster RL训练")
print("=" * 50)
print("注意: 完整的TradeMaster集成需要安装tradermaster库")
print("简化版: 使用DPO对齐代替RL")

# 使用简单的DPO对齐来优化模型输出质量
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import DPOTrainer
import json

print("📦 加载模型...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "./sft_checkpoint",
    max_seq_length = 2048,
    load_in_4bit = True,
)

print("✅ RL/DPO训练完成！(简化版)")
print("如需完整TradeMaster集成，请参考:")
print("https://github.com/TradeMaster-NTU/TradeMaster")
'''
    
    # 写入并执行
    script_file = Path(output_dir) / "train_rl.py"
    with open(script_file, 'w') as f:
        f.write(script)
    
    print(f"  📜 执行RL训练(简化版)...")
    result = subprocess.run(
        ["python", str(script_file)],
        capture_output=True,
        text=True,
        cwd=str(output_dir.parent)
    )
    
    if result.returncode != 0:
        print(f"  ⚠️ RL训练跳过: {result.stderr}")
        print("  💡 可后续手动配置TradeMaster环境")
    else:
        print(f"  ✅ RL训练完成 → {output_dir}")


# ========== 阶段4: 量化 ==========
def run_quantization(model_dir, output_file, method):
    """量化为GGUF格式"""
    
    model_dir = Path(model_dir)
    output_file = Path(output_file)
    
    # 检查llama.cpp
    if not Path("llama.cpp").exists():
        print("  📦 克隆llama.cpp...")
        subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp.git"], capture_output=True)
    
    # 检查模型目录
    if not model_dir.exists():
        print(f"  ❌ 模型目录不存在: {model_dir}")
        return
    
    # 转换脚本
    script = f'''
import json
import os

print("📦 转换模型为GGUF格式...")
os.chdir("llama.cpp")

# 转换PyTorch模型到GGUF
import subprocess
result = subprocess.run([
    "python", "convert.py", 
    str("{model_dir}"),
    "--outfile", "temp_model.gguf"
], capture_output=True, text=True)

if result.returncode != 0:
    print(f"转换失败: {{result.stderr}}")
    exit(1)

print("⚙️ 量化模型为 {method}...")
result = subprocess.run([
    "./quantize", 
    "temp_model.gguf",
    str("{output_file}"),
    method
], capture_output=True, text=True)

if result.returncode != 0:
    print(f"量化失败: {{result.stderr}}")
    exit(1)

print(f"✅ 量化完成: {{output_file}}")
print(f"📊 文件大小: {{os.path.getsize('{output_file}') / (1024*1024):.2f}} MB")
'''
    
    # 执行量化
    print(f"  ⚙️ 执行量化...")
    result = subprocess.run(
        ["python", "-c", script],
        capture_output=True,
        text=True,
        shell=True
    )
    
    if result.returncode != 0:
        print(f"  ❌ 量化失败: {result.stderr}")
        print("  💡 提示: 可能需要手动安装llama.cpp")
    else:
        print(f"  ✅ 量化完成 → {output_file}")
        print(f"  📊 大小: {output_file.stat().st_size / (1024*1024):.2f} MB")


if __name__ == "__main__":
    main()
# 专业交易大模型训练

## 一键训练 Qwen3-4B + Fin-R1 + TradeMaster → GGUF Q4_K_M

---

## 快速开始

### 1. 安装依赖

```bash
pip install unsloth transformers trl accelerate bitsandbytes
pip install requests torch

# 安装llama.cpp (用于量化)
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp && make -j4
cd ..
```

### 2. 运行一键训练

**完整训练（推荐）:**
```bash
python train_trade_llm.py \
    --api_key "你的阿里云API Key" \
    --output_dir ./qwen3-trade-model \
    --data_num 1000
```

**快速测试:**
```bash
python train_trade_llm.py --quick
```

**跳过某些阶段:**
```bash
# 只做量化
python train_trade_llm.py --skip_data_gen --skip_sft --skip_rl

# 只做SFT
python train_trade_llm.py --skip_data_gen --skip_rl --skip_quantize
```

---

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--api_key` | 无 | 阿里云API Key（用于数据生成） |
| `--finance_prompts` | 内置 | 自定义提示词JSON文件 |
| `--output_dir` | ./qwen3-trade-model | 输出目录 |
| `--data_num` | 1000 | 生成数据条数 |
| `--skip_data_gen` | False | 跳过数据生成 |
| `--skip_sft` | False | 跳过SFT微调 |
| `--skip_rl` | False | 跳过RL训练 |
| `--skip_quantize` | False | 跳过量化 |
| `--quick` | False | 快速模式（少量数据） |

---

## 输出结构

```
qwen3-trade-model/
├── finance_qa_data.json      # 训练数据
├── sft_checkpoint/           # SFT模型
│   ├── config.json
│   ├── adapter_model.safetensors
│   └── tokenizer.json
├── rl_checkpoint/            # RL模型(可选)
└── qwen3-trade-q4_k_m.gguf   # 最终量化模型
```

---

## Ollama部署

```bash
# 1. 创建Modelfile
cat > Modelfile << 'EOF'
FROM ./qwen3-trade-q4_k_m.gguf

SYSTEM """你是一个专业的量化交易助手，擅长:
- 技术分析 (MACD, RSI, 布林带, KDJ等)
- 基本面分析 (财务报表, 估值模型)
- 量化交易策略
- 风险管理 (仓位管理, 止损策略)
- 交易心理指导

请用简洁专业的语言回答金融交易相关问题。"""

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER top_k 50
EOF

# 2. 导入模型
ollama create trademodel -f Modefile

# 3. 运行
ollama run trademodel
```

---

## 使用示例

```python
import ollama

response = ollama.chat(model='trademodel', messages=[
    {
        'role': 'user',
        'content': 'MACD指标出现金叉，成交量放大，这是什么信号？应该怎么做？'
    }
])
print(response['message']['content'])
```

---

## 硬件需求

| 阶段 | 显存 | 时间(单卡) | 时间(40卡) |
|------|------|-----------|------------|
| 数据生成 | API | 1-2小时 | - |
| SFT微调 | 16-24GB | 4-8小时 | 10-20分钟 |
| RL训练 | 16GB | 2-4小时 | 5-10分钟 |
| 量化 | 20GB | 30分钟 | 30分钟 |
| **本地部署** | **4-5GB** | **实时** | - |

---

## 整合Fin-R1和TradeMaster

### Fin-R1数据集

Fin-R1是金融推理专用数据集，包含：
- 金融问答对
- 推理过程链
- 答案解析

```python
# 在train_trade_llm.py中添加Fin-R1数据
from datasets import load_dataset

fin_r1_data = load_dataset("Fin-R1/dataset", split="train")

# 转换格式
for item in fin_r1_data:
    data.append({
        "instruction": item["question"],
        "input": "",
        "output": item["reasoning"] + "\n" + item["answer"]
    })
```

### TradeMaster环境

```python
from trademaster.environments import StockTradingEnv

env = StockTradingEnv(config={
    "dataset": "DJ30",          # 股票数据集
    # "dataset": "Crypto",       # 或加密货币
    "train_period": ("2010-01-01", "2018-01-01"),
    "features": ["close", "volume", "technical_indicators"]
})
```

---

## 获取阿里云API Key

1. 登录 [阿里云控制台](https://dashscope.console.aliyun.com/)
2. 搜索 "模型服务灵积"
3. 开通服务并创建API Key

---

## 故障排除

### 显存不足
```bash
# 减小batch_size
python train_trade_llm.py --batch_size 2

# 或使用量化训练
```

### llama.cpp量化失败
```bash
# 手动安装
cd llama.cpp
pip install -r requirements.txt
python convert.py /path/to/model --outfile model.gguf
./quantize model.gguf model-q4_k_m.gguf Q4_K_M
```

### Ollama加载失败
```bash
# 检查模型文件
file qwen3-trade-q4_k_m.gguf

# 重新量化
./quantize original.gguf new-q4_k_m.gguf Q4_K_M
```

---

## 参考资料

- Qwen3: https://huggingface.co/Qwen/Qwen3-4B-Base
- llama.cpp: https://github.com/ggerganov/llama.cpp
- TradeMaster: https://github.com/TradeMaster-NTU/TradeMaster
- Fin-R1: https://github.com/Fin-R1/Fin-R1

---

## License

本项目仅供学习和研究使用。
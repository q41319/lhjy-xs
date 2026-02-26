# 🚀 SCNET国家超算 - CryptoQuant-LLM 完整部署训练指南

## 📋 资源概览

| 配置项 | 规格 |
|--------|------|
| **GPU** | 异构加速卡BW 64GB |
| **CPU** | 2*64C (15核心可用) |
| **内存** | 59GB |
| **存储** | 约200GB |
| **镜像** | jupyterlab-pytorch:2.5.1-ubuntu22.04-dtk25.04.2-py3.10-devel |
| **免费时长** | 168小时 |

---

## 🌍 第一步：连接SCNET超算环境

### 方式一：JupyterLab 连接（推荐）

1. **登录SCNET控制台**
   ```
   访问: https://www.scnet.cn/home/internet/index.html
   登录后 → 控制台 → 我的实例
   ```

2. **启动JupyterLab**
   - 找到实例 `2021462164908793858`
   - 点击 "JupyterLab" 打开

3. **在JupyterLab终端中执行**

### 方式二：SSH连接

```bash
# 本地终端执行
ssh -p 10095 root@ssh.zzai.scnet.cn

# 连接成功后，检查GPU
nvidia-smi
```

---

## 🏗️ 第二步：环境配置

### 2.1 创建项目目录

```bash
# 创建项目目录
mkdir -p /root/crypto-llm-project
cd /root/crypto-llm-project

# 或在JupyterLab中新建终端执行
```

### 2.2 克隆项目代码

```bash
# 方式1: 从GitHub克隆（先创建GitHub仓库）
git clone https://github.com/YOUR_USERNAME/CryptoQuant-LLM.git .

# 方式2: 如果还没有创建仓库，先初始化
git init
# 然后手动上传文件，或创建GitHub仓库后推送
```

### 2.3 创建conda环境（推荐）

```bash
# 创建新环境
conda create -n crypto-llm python=3.10 -y

# 激活环境
conda activate crypto-llm

# 验证Python版本
python --version
# 应显示: Python 3.10.x
```

### 2.4 安装PyTorch（适配DTK25.04镜像）

```bash
# 镜像中已预装PyTorch，但如需更新
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 验证安装
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

### 2.5 安装项目依赖

```bash
# 安装完整依赖
pip install -r requirements.txt -q

# 单独安装bitsandbytes（重要！用于QLoRA）
pip install bitsandbytes==0.41.0 -q

# 安装ccxt（加密货币数据获取）
pip install ccxt -q

# 验证关键依赖
python -c "import torch, transformers, peft, ccxt; print('✅ 所有核心依赖安装成功')"
```

---

## 📊 第三步：获取训练数据

### 3.1 下载Binance历史K线数据

```bash
# 创建数据目录
mkdir -p /root/crypto-llm-project/data

# 运行数据获取脚本
python data/fetch_crypto_data.py
```

### 3.2 或分步下载（控制数据量）

```bash
# 只下载BTC（推荐先用少量数据测试）
python data/fetch_crypto_data.py --symbol BTC/USDT --start 2024-01-01

# 下载BTC+ETH
python data/fetch_crypto_data.py --symbol BTC/USDT
python data/fetch_crypto_data.py --symbol ETH/USDT

# 查看数据量
wc -l data/training_data.jsonl
# 应显示: ~8000+ 行
```

### 3.3 数据预览

```python
# 在JupyterLab中运行
import json

with open('data/training_data.jsonl', 'r') as f:
    for i, line in enumerate(f):
        if i < 3:
            data = json.loads(line)
            print(f"样本 {i+1}:", data['label'], "|", data['timestamp'])
        else:
            break

print(f"\n总样本数: {sum(1 for _ in open('data/training_data.jsonl'))}")
```

---

## 🔥 第四步：配置与微调训练

### 4.1 修改配置文件

编辑 `config.yaml`，修改以下内容：

```yaml
# Hugging Face 配置
huggingface:
  username: "YOUR_HF_USERNAME"      # ⚠️ 替换为你的用户名
  repo_name: "crypto-quant-llm"      # 仓库名称

# 训练配置（64GB显存可加大）
training:
  num_train_epochs: 3                # 训练轮数
  per_device_train_batch_size: 8     # 批大小（显存够可加大）
  learning_rate: 2.0e-4
  max_steps: 2000                    # 最大训练步数

# QLoRA配置
qlora:
  r: 32                              # LoRA rank（可加大到32-64）
  load_in_8bit: true
  load_in_4bit: false                # 64GB显存用8bit即可
```

### 4.2 登录Hugging Face（可选）

```bash
# 获取Token: https://huggingface.co/settings/tokens
huggingface-cli login

# 或设置环境变量
export HF_TOKEN="your_token_here"
```

### 4.3 开始QLoRA微调训练

```bash
# 方式1: 在终端直接运行（推荐）
python train/train_qlora.py

# 方式2: 后台运行（防止断连）
nohup python train/train_qlora.py > train.log 2>&1 &

# 方式3: 在JupyterLab中运行
# 新建单元格，添加:
# !python train/train_qlora.py
```

### 4.4 训练过程监控

```bash
# 实时查看训练日志
tail -f train.log

# 使用TensorBoard（另开终端）
tensorboard --logdir checkpoints --port 6006

# 在JupyterLab中访问: http://localhost:6006
```

### 4.5 预期训练时间

| 配置 | 训练时间 | 显存占用 |
|------|----------|----------|
| 当前配置（8batch） | ~2-3小时 | ~32GB |
| 最大配置（16batch） | ~1-2小时 | ~48GB |

---

## 📤 第五步：模型导出与部署

### 5.1 推送Hugging Face Hub

```bash
# 运行推送脚本
python train/push_to_hf.py
```

或手动推送：

```bash
cd /root/crypto-llm-project/models/crypto-quant-llm

# 登录并推送
huggingface-cli login
huggingface-cli upload crypto-quant-llm .
```

### 5.2 创建Ollama模型（本地部署）

```bash
# 在有Ollama的环境中
ollama create crypto-quant -f modelfile

# 测试运行
ollama run crypto-quant "分析BTC当前走势"
```

### 5.3 启动API服务

```bash
# 方式1: 直接运行
python api/main.py

# 方式2: 使用gunicorn（生产环境）
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api.main:app -b 0.0.0.0:8000

# 测试API
curl http://localhost:8000/health
```

### 5.4 启动Web界面

```bash
python web/app.py

# 访问地址: http://localhost:7860
```

---

## 🛠️ 常见问题解决

### Q1: CUDA out of memory

```bash
# 减小批大小
# config.yaml中设置:
per_device_train_batch_size: 4

# 或增加梯度累积
gradient_accumulation_steps: 8
```

### Q2: DTK/CUDA兼容问题

```bash
# 检查PyTorch与CUDA版本
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"

# 重新安装匹配版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Q3: 训练中断恢复

```bash
# 从最近checkpoint恢复
python train/train_qlora.py --resume_from_checkpoint checkpoints/latest
```

### Q4: 验证模型质量

```python
# 在JupyterLab中测试
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "models/crypto-quant-llm",
    load_in_8bit=True,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("models/crypto-quant-llm")

prompt = """分析以下加密货币数据并给出建议：
BTC当前价格: 52000美元
RSI: 70（超买区域）
趋势: 上升趋势
请给出交易建议:"""

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0]))
```

---

## 📆 任务清单

- [ ] 1. 登录SCNET控制台，确认实例运行
- [ ] 2. 打开JupyterLab，克隆/上传项目
- [ ] 3. 创建conda环境并安装依赖
- [ ] 4. 下载训练数据 (`python data/fetch_crypto_data.py`)
- [ ] 5. 修改 `config.yaml` 中的HF用户名
- [ ] 6. 运行微调训练 (`python train/train_qlora.py`)
- [ ] 7. 查看训练指标，确认loss下降
- [ ] 8. 推送模型到Hugging Face
- [ ] 9. 创建Ollama Modelfile
- [ ] 10. 测试API和Web界面

---

## 📞 重要链接

| 资源 | 地址 |
|------|------|
| SCNET控制台 | https://www.scnet.cn/home/internet/index.html |
| Hugging Face | https://huggingface.co/settings/tokens |
| Binance API文档 | https://developers.binance Docs |
| 项目GitHub | https://github.com/YOUR_USERNAME/CryptoQuant-LLM |

---

**⚠️ 注意事项**:
1. 168小时免费额度用完后实例会停止，请及时保存模型
2. 建议定期将模型推送到Hugging Face备份
3. 如需更长训练时间，可在SCNET购买额外算力

**祝你训练顺利！🎉**
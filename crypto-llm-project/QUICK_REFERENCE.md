# 🚀 CryptoQuant-LLM SCNET 快速参考卡

## 🎯 一键命令

```bash
# === 环境准备 ===
conda create -n crypto-llm python=3.10 -y
conda activate crypto-llm
pip install torch torchvision torchaudio -q
pip install -r requirements.txt -q

# === 下载数据 ===
mkdir -p data
python data/fetch_crypto_data.py

# === 开始训练 ===
python train/train_scnet.py

# === 后台训练 ===
nohup python train/train_scnet.py > train.log 2>&1 &

# === 查看日志 ===
tail -f train.log

# === 实时监控GPU ===
nvidia-smi -l 1

# === 推送到HF ===
huggingface-cli login
python train/push_to_hf.py
```

---

## 🔗 重要链接

| 服务 | 地址 |
|------|------|
| SCNET控制台 | https://www.scnet.cn/home/internet/index.html |
| Hugging Face | https://huggingface.co |
| 模型仓库 | https://huggingface.co/YOUR_USERNAME/crypto-quant-llm |
| GitHub | https://github.com/YOUR_USERNAME/CryptoQuant-LLM |

---

## 📊 资源监控

```bash
# GPU使用情况
nvidia-smi

# 显存占用
nvidia-smi -q -d MEMORY

# 进程监控
htop

# 磁盘使用
df -h

# 训练日志
tail -100 train.log
```

---

## 🛠️ 故障排除

| 问题 | 解决方案 |
|------|----------|
| CUDA OOM | 减小 `per_device_train_batch_size` |
| 训练中断 | `python train/train_scnet.py --resume` |
| 模块不存在 | `pip install -r requirements.txt` |
| HF推送失败 | `huggingface-cli login` |
| 数据下载慢 | 检查网络，VPN代理 |

---

## ⏱️ 预计时间

| 步骤 | 时间 |
|------|------|
| 环境安装 | 15-30分钟 |
| 数据下载 | 5-10分钟 |
| 模型训练 | 2-4小时 |
| 模型推送 | 10-20分钟 |
| **总计** | **3-5小时** |

---

## 📝 项目结构

```
CryptoQuant-LLM/
├── SCNET_DEPLOY_GUIDE.md   # 详细部署指南
├── PROMPTS.md              # 提示词集合
├── QUICK_REFERENCE.md      # 本快速参考卡
├── config.yaml             # 配置文件
├── requirements.txt        # 依赖列表
├── data/
│   ├── fetch_crypto_data.py
│   └── training_data.jsonl
├── train/
│   ├── train_scnet.py      # SCNET优化版训练脚本
│   └── push_to_hf.py       # HF推送脚本
├── api/
│   └── main.py             # FastAPI服务
├── web/
│   └── app.py              # Gradio界面
├── models/
│   └── crypto-quant-llm/   # 训练好的模型
└── checkpoints/            # 训练检查点
```

---

## ✅ 完成后检查清单

- [ ] conda环境创建并激活
- [ ] 所有依赖安装成功
- [ ] 训练数据下载完成 (~8000+样本)
- [ ] `config.yaml`中HF用户名已修改
- [ ] 训练脚本运行正常
- [ ] Loss持续下降
- [ ] 模型保存到`models/`目录
- [ ] 模型推送到Hugging Face
- [ ] API服务测试通过
- [ ] Web界面可正常访问

---

**有问题？检查 SCNET_DEPLOY_GUIDE.md 或运行 `python -c "import torch; print(torch.cuda.is_available())"` 验证环境**
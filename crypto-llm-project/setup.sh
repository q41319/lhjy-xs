#!/bin/bash
# 🚀 CryptoQuant-LLM SCNET 一键启动脚本
# 用法: bash setup.sh

set -e

echo "=========================================="
echo "  CryptoQuant-LLM SCNET 部署脚本"
echo "=========================================="

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 函数
log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 1. 检查Python版本
log_info "检查Python版本..."
python --version
if ! python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
    log_warn "Python版本低于3.10，建议使用conda创建环境"
fi

# 2. 安装依赖
log_info "安装Python依赖..."
pip install -r requirements.txt -q

# 3. 验证关键依赖
log_info "验证依赖..."
python -c "
import torch, transformers, peft, ccxt
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB')
print('✅ 所有依赖安装成功')
"

# 4. 检查训练数据
log_info "检查训练数据..."
if [ -f "data/training_data.jsonl" ]; then
    lines=$(wc -l < data/training_data.jsonl)
    log_info "找到 $lines 条训练样本"
else
    log_warn "未找到训练数据，是否下载？"
    read -p "输入 y 下载数据: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        log_info "下载Binance数据..."
        python data/fetch_crypto_data.py
    fi
fi

# 5. 提示配置
log_info "检查配置文件..."
if ! grep -q "YOUR_HF_USERNAME" config.yaml; then
    log_info "Hugging Face用户名已配置"
else
    log_warn "请编辑 config.yaml 设置 Hugging Face 用户名"
    log_warn "Hugging Face仓库地址将使用默认值"
fi

# 6. 开始训练
log_info ""
log_info "=========================================="
log_info "  准备开始训练"
log_info "=========================================="
read -p "输入 y 开始训练: " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    log_info "开始QLoRA微调训练..."
    python train/train_scnet.py
else
    log_info "跳过训练，请稍后手动运行: python train/train_scnet.py"
fi

echo ""
log_info "=========================================="
log_info "  脚本执行完成"
log_info "=========================================="
log_info "下一步操作:"
log_info "1. 查看训练日志: tail -f train.log"
log_info "2. 启动API服务: python api/main.py"
log_info "3. 启动Web界面: python web/app.py"
log_info "4. 推送到Hugging Face: python train/push_to_hf.py"
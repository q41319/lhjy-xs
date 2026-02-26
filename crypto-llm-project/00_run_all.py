#!/usr/bin/env python3
"""
=====================================================================
一键训练完整流程 - 专业交易大模型
=====================================================================
集成: 数据生成 → SFT微调 → RL训练 → 量化 → Ollama部署

使用方法:
    python 00_run_all.py --api_key "你的API Key"
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime


def run_script(script_name, args):
    """运行脚本"""
    cmd = [sys.executable, script_name] + args
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="专业交易大模型一键训练")
    
    # 核心参数
    parser.add_argument("--api_key", type=str, help="阿里云API Key")
    parser.add_argument("--output_dir", type=str, default="./qwen3-trade-model", help="输出目录")
    parser.add_argument("--data_num", type=int, default=1000, help="数据条数")
    parser.add_argument("--epochs", type=int, default=3, help="SFT训练轮数")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    
    # 控制参数
    parser.add_argument("--force_regen", action="store_true", help="强制重新生成数据")
    parser.add_argument("--skip_data_gen", action="store_true", help="跳过数据生成")
    parser.add_argument("--skip_sft", action="store_true", help="跳过SFT微调")
    parser.add_argument("--skip_rl", action="store_true", help="跳过RL训练")
    parser.add_argument("--skip_quantize", action="store_true", help="跳过量化")
    parser.add_argument("--quick", action="store_true", help="快速模式")
    
    args = parser.parse_args()
    
    # 快速模式
    if args.quick:
        args.data_num = 100
        args.epochs = 1
        args.batch_size = 2
    
    print("""
╔════════════════════════════════════════════════════════════════════╗
║          专业交易大模型 - 一键训练完整流程                          ║
║                                                                    ║
║  阶段1: 数据生成 (Qwen3.5 API)                                     ║
║  阶段2: SFT微调 (Qwen3-4B)                                         ║
║  阶段3: RL训练 (TradeMaster)                                       ║
║  阶段4: 量化 (GGUF Q4_K_M)                                         ║
╚════════════════════════════════════════════════════════════════════╝
    """)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_file = output_dir / "finance_qa_data.json"
    sft_dir = output_dir / "sft_checkpoint"
    gguf_path = output_dir / "qwen3-trade-q4_k_m.gguf"
    
    success = True
    
    # 阶段1: 数据生成
    if not args.skip_data_gen:
        print("\n[1/4] 阶段1: 数据生成")
        if data_file.exists() and not args.force_regen:
            print(f"  数据文件已存在: {data_file}")
        else:
            args1 = ["--output", str(data_file), "--num", str(args.data_num)]
            if args.api_key:
                args1.extend(["--api_key", args.api_key])
            
            if not run_script("01_generate_data.py", args1):
                print("  数据生成失败!")
                success = False
    
    # 阶段2: SFT微调
    if not args.skip_sft:
        print("\n[2/4] 阶段2: SFT微调")
        args2 = [
            "--data", str(data_file),
            "--output", str(sft_dir),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
        ]
        
        if not run_script("02_sft_training.py", args2):
            print("  SFT训练失败!")
            success = False
    
    # 阶段3: RL训练
    if not args.skip_rl and success:
        print("\n[3/4] 阶段3: RL训练")
        rl_dir = output_dir / "rl_checkpoint"
        args3 = [
            "--model_dir", str(sft_dir),
            "--output", str(rl_dir),
            "--timesteps", "50000",
        ]
        
        if not run_script("03_rl_training.py", args3):
            print("  RL训练跳过或失败")
    
    # 阶段4: 量化
    if not args.skip_quantize and sft_dir.exists():
        print("\n[4/4] 阶段4: 量化")
        args4 = [
            "--model", str(sft_dir),
            "--output", str(gguf_path),
            "--method", "Q4_K_M",
        ]
        
        if not run_script("04_quantize_gguf.py", args4):
            print("  量化失败!")
    
    # 总结
    print(f"""
╔════════════════════════════════════════════════════════════════════╗
║                      训练完成                                      ║
╚════════════════════════════════════════════════════════════════════╝

📁 输出目录: {output_dir}
📦 模型文件: {gguf_path}
    """)
    
    if gguf_path.exists():
        size_mb = gguf_path.stat().st_size / (1024 * 1024)
        print(f"📊 文件大小: {size_mb:.2f} MB")
        
        if size_mb < 6000:
            print("✅ 适合6GB显存Ollama部署!")
            
            print("""
Ollama部署命令:
    cd {dir}
    cat > Modelfile << 'EOF'
FROM ./qwen3-trade-q4_k_m.gguf
SYSTEM """你是一个专业的量化交易助手...""""""
EOF
    ollama create trademodel -f Modelfile
    ollama run trademodel
            """.format(dir=output_dir))


if __name__ == "__main__":
    main()
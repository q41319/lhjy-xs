#!/usr/bin/env python3
"""
=====================================================================
阶段4: 量化GGUF格式 + Ollama部署
=====================================================================
将模型转换为GGUF Q4_K_M格式

使用方法:
    python 04_quantize_gguf.py --model ./sft_model --output ./model.gguf
"""

import argparse
import subprocess
import sys
from pathlib import Path


def check_llama_cpp():
    """检查llama.cpp"""
    llama_path = Path("./llama.cpp")
    
    if not llama_path.exists():
        print("克隆llama.cpp...")
        subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp.git"])
    
    quantize_bin = llama_path / "quantize"
    if not quantize_bin.exists():
        print("编译llama.cpp...")
        subprocess.run(["make", "-C", str(llama_path), "-j4"], capture_output=True)
    
    return llama_path


def convert_to_gguf(model_path, output_path, llama_path):
    """转换模型为GGUF格式"""
    print(f"转换模型为GGUF格式...")
    
    convert_script = llama_path / "convert.py"
    
    cmd = [
        sys.executable, str(convert_script),
        str(model_path),
        "--outfile", str(output_path),
        "--outtype", "f16"
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"转换失败: {result.stderr}")
        return False
    
    print("转换完成!")
    return True


def quantize_model(input_path, output_path, method, llama_path):
    """量化模型"""
    print(f"量化模型: {method}")
    
    quantize_bin = llama_path / "quantize"
    
    cmd = [str(quantize_bin), str(input_path), str(output_path), method]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"量化失败: {result.stderr}")
        return False
    
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"量化完成! 文件大小: {size_mb:.2f} MB")
    return True


def create_modelfile(model_path, output_path):
    """创建Modelfile"""
    content = f'''FROM ./{model_path.name}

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
PARAMETER repeat_penalty 1.1
PARAMETER num_predict 1024
'''
    
    with open(output_path, 'w') as f:
        f.write(content)
    
    print(f"创建Modelfile: {output_path}")
    return output_path


def create_ollama_model(model_name, modelfile_path):
    """创建Ollama模型"""
    print(f"创建Ollama模型: {model_name}")
    
    cmd = ["ollama", "create", model_name, "-f", str(modelfile_path)]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"创建失败: {result.stderr}")
        return False
    
    print(f"模型创建成功: {model_name}")
    return True


def run_test(model_name, prompt):
    """测试运行"""
    print(f"测试模型: {model_name}")
    print(f"输入: {prompt}")
    print("-" * 50)
    
    cmd = ["ollama", "run", model_name, prompt]
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    
    if result.returncode == 0:
        print(result.stdout)
        return True
    else:
        print(f"运行失败: {result.stderr}")
        return False


def main():
    parser = argparse.ArgumentParser(description="GGUF量化与Ollama部署")
    
    parser.add_argument("--model", type=str, required=True, help="模型目录")
    parser.add_argument("--output", type=str, default="./qwen3-trade.gguf", help="输出文件")
    parser.add_argument("--method", type=str, default="Q4_K_M", 
                        help="量化方法: Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K")
    parser.add_argument("--quantize_only", action="store_true", help="只做量化")
    
    parser.add_argument("--ollama_name", type=str, help="Ollama模型名")
    parser.add_argument("--create_ollama", action="store_true", help="创建Ollama模型")
    parser.add_argument("--run_test", action="store_true", help="运行测试")
    
    args = parser.parse_args()
    
    print("""
╔════════════════════════════════════════════════════════════════╗
║              GGUF量化 + Ollama部署                              ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    model_path = Path(args.model)
    output_path = Path(args.output)
    
    # 1. 检查llama.cpp
    llama_path = check_llama_cpp()
    
    # 2. 转换和量化
    if not args.quantize_only:
        temp_path = output_path.parent / "temp_fp16.gguf"
        convert_to_gguf(model_path, temp_path, llama_path)
        quantize_model(temp_path, output_path, args.method, llama_path)
        temp_path.unlink()  # 删除中间文件
    else:
        quantize_model(model_path, output_path, args.method, llama_path)
    
    # 3. Ollama部署
    if args.create_ollama:
        model_name = args.ollama_name or output_path.stem
        modelfile_path = output_path.parent / "Modelfile"
        create_modelfile(output_path, modelfile_path)
        create_ollama_model(model_name, modelfile_path)
        
        if args.run_test:
            run_test(model_name, "请解释MACD指标的计算方法")
    
    # 总结
    print(f"""
完成!
量化模型: {output_path}
文件大小: {output_path.stat().st_size / (1024*1024):.2f} MB
    """)
    
    if output_path.stat().st_size / (1024*1024) < 6000:
        print("文件大小 < 6GB，适合本地Ollama部署!")


if __name__ == "__main__":
    main()
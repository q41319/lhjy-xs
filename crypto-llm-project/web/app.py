# Gradio Web 界面
# 运行: python web/app.py

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml
import pandas as pd

# 加载配置
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 加载模型
model_name = config['huggingface']['username'] + '/' + config['huggingface']['repo_name']
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,
    device_map='auto'
)

def analyze_crypto(open_p, high_p, low_p, close_p, volume,
                   sma_7, sma_25, sma_99, rsi, macd, volatility):
    """分析加密货币并返回交易建议"""
    
    prompt = f"""作为专业加密货币交易分析师，分析以下数据：

【K线数据】
- 开盘: {open_p}
- 收盘: {close_p}
- 最高: {high_p}
- 最低: {low_p}
- 成交量: {volume}

【技术指标】
- SMA7: {sma_7}
- SMA25: {sma_25}
- SMA99: {sma_99}
- RSI: {rsi}
- MACD: {macd}
- 波动率: {volatility}

给出交易建议："""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return response[len(prompt):].strip()

# 构建界面
with gr.Blocks(title="CryptoQuant-LLM", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 CryptoQuant-LLM")
    gr.Markdown("## 加密货币交易策略大模型")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📊 K线数据")
            open_p = gr.Number(label="开盘价", value=50000)
            high_p = gr.Number(label="最高价", value=51000)
            low_p = gr.Number(label="最低价", value=49500)
            close_p = gr.Number(label="收盘价", value=50500)
            volume = gr.Number(label="成交量", value=15000)
            
        with gr.Column():
            gr.Markdown("### 📈 技术指标")
            sma_7 = gr.Number(label="SMA7", value=50200)
            sma_25 = gr.Number(label="SMA25", value=49800)
            sma_99 = gr.Number(label="SMA99", value=48000)
            rsi = gr.Number(label="RSI", value=55)
            macd = gr.Number(label="MACD", value=100)
            volatility = gr.Number(label="波动率", value=500)
    
    analyze_btn = gr.Button("🔍 分析市场", variant="primary")
    
    output = gr.Textbox(label="交易建议", lines=6)
    
    analyze_btn.click(
        fn=analyze_crypto,
        inputs=[open_p, high_p, low_p, close_p, volume,
                sma_7, sma_25, sma_99, rsi, macd, volatility],
        outputs=output
    )
    
    gr.Markdown("---")
    gr.Markdown("⚠️ **风险提示**: 本模型仅供研究学习，不构成投资建议")

if __name__ == '__main__':
    demo.launch(share=True)
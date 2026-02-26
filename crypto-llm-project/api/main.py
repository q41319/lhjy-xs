#!/usr/bin/env python3
"""
FastAPI 推理服务
提供RESTful API接口
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml
import uvicorn

app = FastAPI(
    title="CryptoQuant-LLM API",
    description="加密货币交易策略大模型推理服务",
    version="1.0.0"
)

# 加载配置
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 全局变量
model = None
tokenizer = None

class TradingRequest(BaseModel):
    """交易分析请求"""
    open: float
    high: float
    low: float
    close: float
    volume: float
    sma_7: float
    sma_25: float
    sma_99: float
    rsi: float
    macd: float
    volatility: float
    timestamp: Optional[str] = None

class TradingResponse(BaseModel):
    """交易分析响应"""
    signal: str          # 买入/卖出/持有
    confidence: float    # 置信度 0-1
    analysis: str        # 分析文本
    reasoning: str       # 推理过程

@app.on_event("startup")
async def load_model():
    """启动时加载模型"""
    global model, tokenizer
    
    print("📦 加载模型...")
    model_name = config['huggingface']['username'] + '/' + config['huggingface']['repo_name']
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map='auto'
    )
    
    print("✅ 模型加载完成!")

@app.post("/api/v1/analyze", response_model=TradingResponse)
async def analyze_market(request: TradingRequest):
    """
    分析市场数据并给出交易建议
    
    请求体包含K线数据和技术指标
    """
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    # 构建提示
    prompt = f"""你是一个专业的加密货币交易分析师。请根据以下数据给出交易建议：

【K线数据】
- 开盘价: {request.open:.2f}
- 收盘价: {request.close:.2f}
- 最高价: {request.high:.2f}
- 最低价: {request.low:.2f}
- 成交量: {request.volume:.2f}

【技术指标】
- SMA7: {request.sma_7:.2f}
- SMA25: {request.sma_25:.2f}
- SMA99: {request.sma_99:.2f}
- RSI: {request.rsi:.2f}
- MACD: {request.macd:.4f}
- 波动率: {request.volatility:.2f}

请先进行简要分析，然后给出明确的交易信号（买入/卖出/持有）以及置信度。"""
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # 推理
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 解析结果
    response_text = response[len(prompt):].strip()
    
    # 简单规则提取信号
    if "买入" in response_text:
        signal = "买入"
    elif "卖出" in response_text:
        signal = "卖出"
    else:
        signal = "持有"
    
    # 计算置信度（基于关键词匹配）
    confidence = 0.5
    if "强烈" in response_text or "非常确定" in response_text:
        confidence = 0.9
    elif "建议" in response_text:
        confidence = 0.7
    
    return TradingResponse(
        signal=signal,
        confidence=confidence,
        analysis=response_text,
        reasoning="基于模型推理生成"
    )

@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/api/v1/models")
async def list_models():
    """列出可用模型"""
    return {
        "models": [
            {
                "name": config['huggingface']['repo_name'],
                "status": "loaded" if model else "unloaded",
                "type": "crypto-trading-llm"
            }
        ]
    }

if __name__ == '__main__':
    uvicorn.run(
        "main:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=False
    )
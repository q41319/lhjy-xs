#!/usr/bin/env python3
"""
加密货币历史数据获取脚本
支持 Binance/Coinbase 公共数据API
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os
import yaml

def load_config():
    """加载配置文件"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

def fetch_binance_data(symbol='BTC/USDT', timeframe='1h', since=None, limit=1000):
    """
    从Binance获取历史K线数据
    
    Args:
        symbol: 交易对 (BTC/USDT, ETH/USDT)
        timeframe: 时间周期 (1m, 5m, 1h, 4h, 1d)
        since: 开始时间戳
        limit: 每次获取数量 (最大1000)
    """
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {
            'defaultType': 'spot',
        }
    })
    
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('datetime', inplace=True)
    
    return df

def add_technical_indicators(df):
    """
    添加技术指标特征
    
    1. 移动平均线 (SMA, EMA)
    2. RSI (相对强弱指标)
    3. MACD (移动平均收敛散度)
    4. 布林带 (Bollinger Bands)
    5. 成交量指标
    6. 波动率指标
    """
    # 移动平均线
    df['sma_7'] = df['close'].rolling(window=7).mean()
    df['sma_25'] = df['close'].rolling(window=25).mean()
    df['sma_99'] = df['close'].rolling(window=99).mean()
    df['ema_12'] = df['close'].ewm(span=12).mean()
    df['ema_26'] = df['close'].ewm(span=26).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    # 布林带
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    df['bb_std'] = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    
    # 成交量指标
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_sma']
    
    # 波动率
    df['volatility'] = df['close'].rolling(window=20).std()
    df['atr'] = (df['high'] - df['low']).rolling(window=14).mean()
    
    # 价格变化率
    df['price_change'] = df['close'].pct_change()
    df['price_change_24h'] = df['close'].pct_change(periods=24)
    
    # 趋势强度
    df['trend'] = np.where(df['close'] > df['sma_99'], 1, -1)
    
    return df

def generate_trading_labels(df, look_ahead=24, threshold=0.02):
    """
    生成交易信号标签
    
    Args:
        look_ahead: 预测未来多少小时
        threshold: 涨跌阈值 (2%)
    
    Returns:
        1: 买入信号 (上涨超过threshold)
        -1: 卖出信号 (下跌超过threshold)
        0: 持有
    """
    future_return = df['close'].shift(-look_ahead) / df['close'] - 1
    
    df['label'] = np.where(
        future_return > threshold, 1,
        np.where(future_return < -threshold, -1, 0)
    )
    
    return df

def create_training_samples(df, sequence_length=128):
    """
    创建训练样本
    
    将时间序列数据转换为LLM可理解的文本格式
    """
    features = ['open', 'high', 'low', 'close', 'volume',
                'sma_7', 'sma_25', 'sma_99', 'rsi', 'macd',
                'macd_signal', 'bb_width', 'volatility', 'atr']
    
    samples = []
    
    for i in range(sequence_length, len(df)):
        sequence = df[features].iloc[i-sequence_length:i+1]
        label = df['label'].iloc[i]
        
        # 转换为文本描述
        text = f"""
时间: {df.index[i]}
开盘价: {sequence['open'].iloc[-1]:.2f}
最高价: {sequence['high'].iloc[-1]:.2f}
最低价: {sequence['low'].iloc[-1]:.2f}
收盘价: {sequence['close'].iloc[-1]:.2f}
成交量: {sequence['volume'].iloc[-1]:.2f}
7日均线: {sequence['sma_7'].iloc[-1]:.2f}
25日均线: {sequence['sma_25'].iloc[-1]:.2f}
99日均线: {sequence['sma_99'].iloc[-1]:.2f}
RSI: {sequence['rsi'].iloc[-1]:.2f}
MACD: {sequence['macd'].iloc[-1]:.4f}
波动率: {sequence['volatility'].iloc[-1]:.2f}
趋势信号: {'买入' if label == 1 else '卖出' if label == -1 else '持有'}
"""
        samples.append({
            'text': text.strip(),
            'label': int(label),
            'timestamp': str(df.index[i])
        })
    
    return samples

def download_all_symbols(symbols=['BTC/USDT', 'ETH/USDT', 'SOL/USDT'],
                         start_date='2023-01-01'):
    """下载多个交易对数据"""
    all_data = []
    
    for symbol in symbols:
        print(f"📥 下载 {symbol} 数据...")
        
        since = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        df = fetch_binance_data(symbol, '1h', since)
        df = add_technical_indicators(df)
        df = generate_trading_labels(df)
        
        samples = create_training_samples(df)
        
        for sample in samples:
            sample['symbol'] = symbol
        
        all_data.extend(samples)
        
        # 避免请求过于频繁
        time.sleep(2)
    
    # 保存为JSONL格式
    import json
    with open('data/training_data.jsonl', 'w', encoding='utf-8') as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✅ 已保存 {len(all_data)} 条训练数据")
    return all_data

if __name__ == '__main__':
    download_all_symbols()
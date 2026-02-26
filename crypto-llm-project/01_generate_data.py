#!/usr/bin/env python3
"""
=====================================================================
阶段1: 用Qwen3.5 API生成金融训练数据
=====================================================================
生成金融问答数据用于微调交易大模型

使用方法:
    python 01_generate_data.py --api_key "你的API Key" --output ./data.json
"""

import argparse
import json
import requests
from pathlib import Path
from datetime import datetime
import random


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
    "什么是ATR指标？如何用它设置止损？",
    "解释威廉指标(Williams %R)的原理和应用",
    "什么是OBV能量潮？如何用它验证趋势？",
    "详细说明背驰形态的识别方法",
    "解释波浪理论的基本框架和数浪规则",
    "解释顶背离和底背离的形成机制和交易意义",
    
    # 基本面分析
    "如何分析一家公司的财务报表？重点看哪些指标？",
    "解释市盈率(PE)和市净率(PB)的含义及应用",
    "什么是ROE？如何用它评估公司盈利能力？",
    "解读现金流量表对投资决策的重要性",
    "如何通过宏观经济数据判断市场走势？",
    "解释GDP、CPI、PMI对股市的影响机制",
    "什么是估值模型？DCF估值如何计算？",
    "如何分析行业竞争格局和公司护城河？",
    "详细说明杜邦分析法及其应用",
    "什么是存货周转率和应收账款周转率？",
    "解释资产负债表各项目的阅读要点",
    "如何通过财报识别财务造假信号？",
    "什么是商誉减值？对股价有什么影响？",
    "解释股权激励对股价的影响机制",
    "如何分析上市公司分红政策的好坏？",
    
    # 量化交易
    "解释均值回归策略的原理和适用场景",
    "什么是动量策略？它为什么能盈利？",
    "详细说明配对交易策略的实施方法",
    "解释统计套利的原理和风险控制",
    "什么是高频交易？其技术要点有哪些？",
    "解释机器学习在量化投资中的应用",
    "如何构建多因子选股模型？",
    "说明风险平价策略和风险预算策略的区别",
    "什么是阿尔法和贝塔收益？",
    "解释CTA策略的类型和应用场景",
    "详细说明期权定价模型(BS模型)的应用",
    "什么是隐含波动率？如何用它交易？",
    "解释波动率交易策略的原理",
    "如何设计量化回测系统避免过拟合？",
    "什么是样本内测试和样本外测试？",
    
    # 风险管理
    "什么是仓位管理？如何计算最优仓位？",
    "解释止损单的类型和设置技巧",
    "如何进行分散化投资以降低风险？",
    "什么是最大回撤？如何控制它？",
    "解释VaR(在险价值)的计算方法和局限性",
    "如何设计交易系统的风险控制模块？",
    "什么是凯利公式？如何用它确定投资比例？",
    "解释对冲策略的原理和实际应用",
    "详细说明杠杆交易的风险管理",
    "什么是相关性分析？如何用它分散风险？",
    "解释压力测试的方法和应用",
    "如何设置交易系统的止损规则？",
    "什么是滑点？如何减少滑点损失？",
    "解释流动性风险及其应对方法",
    "如何构建风险预警指标体系？",
    
    # 交易心理
    "如何克服交易中的恐惧和贪婪？",
    "什么是纪律？如何在交易中保持纪律性？",
    "解释交易日志的重要性及其记录方法",
    "如何避免过度交易和频繁止损？",
    "什么是交易系统的一致性执行？",
    "如何处理连续亏损后的心理压力？",
    "解释心流状态在交易中的价值",
    "如何建立正确的交易习惯？",
    "什么是锚定效应？如何避免它影响决策？",
    "解释损失厌恶及其对交易的影响",
    "如何管理交易中的压力和焦虑？",
    "什么是自我效能感？如何提升它？",
    "解释羊群效应和逆向投资的关系",
    "如何培养交易耐心？",
    "什么是确认偏误？如何克服它？",
    
    # 市场机制
    "解释股票、期货、期权的区别和联系",
    "什么是做多做空？其风险和收益特征是什么？",
    "详解集合竞价和连续竞价机制",
    "解释涨停板和跌停板制度对交易的影响",
    "什么是融资融券？如何合理使用杠杆？",
    "解释ETF和指数基金的套利机制",
    "什么是大宗交易？它对股价有什么影响？",
    "详解龙虎榜数据的阅读方法",
    "解释北向资金的含义和参考价值",
    "什么是期权希腊字母？如何用它管理风险？",
    "解释期货合约的交割机制",
    "什么是升水和贴水？它们代表什么？",
    "详解ETF的折价和溢价交易",
    "什么是股票回购？对股价有什么影响？",
    "解释增发和配股对原有股东的影响",
]


def call_qwen_api(api_key, prompt, category="通用"):
    """调用Qwen3.5 API"""
    
    system_prompts = {
        "技术分析": "你是一位资深技术分析师，精通各类技术指标和K线形态分析。",
        "基本面分析": "你是一位资深基本面分析师，精通财务报表分析和估值建模。",
        "量化交易": "你是一位量化交易专家，精通策略设计和回测分析。",
        "风险管理": "你是一位风险管理专家，精通各类风险控制方法。",
        "交易心理": "你是一位交易心理专家，帮助投资者建立正确的交易心态。",
        "市场机制": "你是一位金融市场专家，精通各类交易规则和机制。",
        "通用": "你是一位专业的金融交易专家，用简洁专业的语言回答问题。"
    }
    
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": "qwen-turbo",
        "messages": [
            {"role": "system", "content": system_prompts.get(category, system_prompts["通用"]) + "回答要详细、专业、逻辑清晰。"},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 2048
    }
    
    try:
        resp = requests.post(url, headers=headers, json=data, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"  API错误: {e}")
        return None


def generate_prompt_variants(base_prompt):
    """生成提示词变体"""
    return [
        base_prompt,
        f"详细解释: {base_prompt}",
        f"{base_prompt}，并举一个实际交易例子",
        f"用通俗易懂的语言解释: {base_prompt}",
        f"如果你是专业交易员，会如何回答: {base_prompt}",
    ]


def generate_template_data(prompts, num_samples):
    """生成模板数据（无API时使用）"""
    data = []
    
    for i, prompt in enumerate(prompts[:num_samples]):
        data.append({
            "instruction": prompt,
            "input": "",
            "output": f"关于{prompt}的专业解答。建议深入学习相关技术指标后再做交易决策。{prompt}",
            "category": "通用",
            "timestamp": datetime.now().isoformat()
        })
    
    return data


def generate_data(api_key, prompts, num_samples):
    """生成训练数据"""
    data = []
    
    # 生成变体
    all_prompts = []
    for prompt in prompts:
        all_prompts.extend(generate_prompt_variants(prompt))
    
    # 限制数量
    if len(all_prompts) > num_samples:
        all_prompts = random.sample(all_prompts, num_samples)
    
    print(f"准备生成 {len(all_prompts)} 条数据...")
    
    for i, prompt in enumerate(all_prompts):
        if (i + 1) % 20 == 0:
            print(f"进度: {i+1}/{len(all_prompts)} | 成功: {len(data)}")
        
        response = call_qwen_api(api_key, prompt)
        
        if response:
            data.append({
                "instruction": prompt,
                "input": "",
                "output": response,
                "category": "通用",
                "timestamp": datetime.now().isoformat()
            })
    
    return data


def main():
    parser = argparse.ArgumentParser(description="金融训练数据生成器")
    parser.add_argument("--api_key", type=str, help="阿里云API Key")
    parser.add_argument("--output", type=str, default="./data/finance_qa_data.json", help="输出文件")
    parser.add_argument("--num", type=int, default=1000, help="生成数据条数")
    parser.add_argument("--template", action="store_true", help="使用模板数据(无API)")
    
    args = parser.parse_args()
    
    print("""
╔════════════════════════════════════════════════════════════════╗
║          金融训练数据生成器 - Qwen3.5 API                        ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if args.template or not args.api_key:
        print("使用模板数据模式...")
        data = generate_template_data(FINANCE_PROMPTS, args.num)
    else:
        data = generate_data(args.api_key, FINANCE_PROMPTS, args.num)
    
    # 保存
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"\n完成! 生成 {len(data)} 条数据")
    print(f"保存到: {output_path}")


if __name__ == "__main__":
    main()
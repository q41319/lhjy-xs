#!/usr/bin/env python3
"""
=====================================================================
阶段3: RL强化学习训练 - TradeMaster集成
=====================================================================
简化版交易环境强化学习

使用方法:
    python 03_rl_training.py --model_dir ./sft_model --output ./rl_model
"""

import argparse
import numpy as np
from pathlib import Path
import sys


class TradingEnv:
    """简化版股票交易环境"""
    
    def __init__(self):
        self.action_space = 3  # 0:买入, 1:卖出, 2:持有
        self.observation_space_size = 10
        self.reset()
    
    def reset(self):
        self.step_count = 0
        self.balance = 100000  # 初始资金
        self.shares = 0
        self.total_shares = 0
        self.trade_history = []
        return self._get_state()
    
    def _get_state(self):
        # 模拟市场状态: 价格、成交量、技术指标
        state = np.random.randn(10).astype(np.float32)
        state[0] = 100 + np.random.randn() * 10  # 价格
        return state
    
    def step(self, action):
        # 执行交易动作
        reward = 0
        
        if action == 0:  # 买入
            if self.balance > 10000:
                self.shares += 10
                self.balance -= 10000
                self.trade_history.append(('BUY', self.step_count, 100))
        
        elif action == 1:  # 卖出
            if self.shares > 0:
                self.shares -= 10
                self.balance += 10000
                self.trade_history.append(('SELL', self.step_count, 100))
        
        # 计算持仓价值
        portfolio_value = self.balance + self.shares * 100
        reward = (portfolio_value - 100000) / 1000  # 标准化奖励
        
        self.step_count += 1
        done = self.step_count >= 1000
        
        return self._get_state(), reward, done, {}


def check_dependencies():
    """检查依赖"""
    try:
        import torch
        from stable_baselines3 import PPO
        return True
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请安装: pip install stable-baselines3 gymnasium torch numpy")
        return False


def train(args):
    """执行RL训练"""
    from stable_baselines3 import PPO, A2C
    
    print(f"""
╔════════════════════════════════════════════════════════════════╗
║               RL强化学习训练 - 交易策略                          ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 创建环境
    print("创建交易环境...")
    env = TradingEnv()
    
    # 2. 创建模型
    print(f"创建模型: {args.algorithm}")
    
    if args.algorithm == 'PPO':
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=args.gamma,
            verbose=1,
        )
    else:
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            gamma=args.gamma,
            verbose=1,
        )
    
    # 3. 训练
    print(f"开始训练: {args.timesteps} 步...")
    model.learn(total_timesteps=args.timesteps)
    
    # 4. 保存
    model_path = output_dir / "rl_model"
    model.save(str(model_path))
    
    print(f"\nRL训练完成!")
    print(f"模型保存到: {model_path}")
    
    # 5. 评估
    print("\n评估模型...")
    rewards = []
    for ep in range(10):
        obs, _ = env.reset()
        ep_reward = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(action)
            ep_reward += reward
        
        rewards.append(ep_reward)
        print(f"  Episode {ep+1}: reward = {ep_reward:.2f}")
    
    print(f"平均奖励: {sum(rewards)/len(rewards):.2f}")


def main():
    parser = argparse.ArgumentParser(description="RL强化学习训练")
    parser.add_argument("--model_dir", type=str, help="SFT模型目录(可选)")
    parser.add_argument("--output", type=str, default="./qwen3-trade-rl", help="输出目录")
    parser.add_argument("--timesteps", type=int, default=50000, help="训练步数")
    parser.add_argument("--algorithm", type=str, default="PPO", help="算法: PPO/A2C")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--n_steps", type=int, default=2048, help="每步数")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    
    args = parser.parse_args()
    
    if not check_dependencies():
        sys.exit(1)
    
    train(args)


if __name__ == "__main__":
    main()
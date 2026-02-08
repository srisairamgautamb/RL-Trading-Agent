#!/usr/bin/env python
"""Evaluation script for trained trading agents."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.environment.market_env import TradingEnvironment
from src.agents.ppo import PPOAgent
from src.agents.dqn import DQNAgent
from src.agents.qlearning import QLearningAgent
from src.data.tick_processor import SyntheticTickGenerator
from src.analytics.performance import evaluate_strategy
from src.analytics.visualization import plot_performance
from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate trading agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--agent", type=str, default="ppo", choices=["qlearning", "dqn", "ppo"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", type=str, default="evaluation")
    args = parser.parse_args()
    
    config = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator = SyntheticTickGenerator(seed=123)
    tick_data = generator.generate_with_regime(100000)
    
    env = TradingEnvironment(
        prices=tick_data.price,
        volumes=tick_data.volume,
        initial_capital=config.environment.initial_capital,
        max_position=config.environment.max_position,
    )
    
    state_dim = env.observation_space.shape[0]
    num_actions = env.action_space.n
    
    if args.agent == "qlearning":
        agent = QLearningAgent(state_dim=state_dim, num_actions=num_actions)
    elif args.agent == "dqn":
        agent = DQNAgent(state_dim=state_dim, num_actions=num_actions)
    else:
        agent = PPOAgent(state_dim=state_dim, num_actions=num_actions)
    
    agent.load(args.checkpoint)
    print(f"Loaded agent from {args.checkpoint}")
    
    print(f"Evaluating over {args.episodes} episodes...")
    results = evaluate_strategy(agent, env, num_episodes=args.episodes, verbose=True)
    
    print("\n" + results["report"].summary())
    
    if hasattr(env, "equity_history") and len(env.equity_history) > 0:
        plot_performance(
            np.array(env.equity_history),
            np.array(env.returns_history) if hasattr(env, "returns_history") else None,
            save_path=str(output_dir / "performance.png"),
        )
        print(f"Plots saved to {output_dir}")


if __name__ == "__main__":
    main()

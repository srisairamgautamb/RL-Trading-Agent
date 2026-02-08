#!/usr/bin/env python
"""Training script for RL trading agents."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.environment.market_env import TradingEnvironment
from src.agents.qlearning import QLearningAgent
from src.agents.dqn import DQNAgent
from src.agents.ppo import PPOAgent
from src.data.tick_processor import SyntheticTickGenerator
from src.utils.config import load_config
from src.utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Train RL trading agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--agent", type=str, default="ppo", choices=["qlearning", "dqn", "ppo"])
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--output", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.episodes:
        config.agent.episodes = args.episodes
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger("training", log_dir="logs")
    
    logger.info("Generating synthetic price data...")
    generator = SyntheticTickGenerator(seed=args.seed)
    tick_data = generator.generate_with_regime(500000)
    
    env = TradingEnvironment(
        prices=tick_data.price,
        volumes=tick_data.volume,
        initial_capital=config.environment.initial_capital,
        max_position=config.environment.max_position,
        commission_per_contract=config.environment.commission_per_contract,
        tick_value=config.environment.tick_value,
        tick_size=config.environment.tick_size,
        slippage_ticks=config.environment.slippage_ticks,
        lookback_window=config.data.lookback_window,
        seed=args.seed,
    )
    
    state_dim = env.observation_space.shape[0]
    num_actions = env.action_space.n
    
    logger.info(f"State dim: {state_dim}, Actions: {num_actions}")
    
    if args.agent == "qlearning":
        agent = QLearningAgent(state_dim=state_dim, num_actions=num_actions)
    elif args.agent == "dqn":
        agent = DQNAgent(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dims=config.agent.hidden_dims,
            learning_rate=config.agent.learning_rate,
            gamma=config.agent.gamma,
            batch_size=config.agent.batch_size,
        )
    else:
        agent = PPOAgent(
            state_dim=state_dim,
            num_actions=num_actions,
            hidden_dims=config.agent.hidden_dims,
            learning_rate=config.agent.learning_rate,
            gamma=config.agent.gamma,
            gae_lambda=config.agent.gae_lambda,
            clip_epsilon=config.agent.clip_epsilon,
            entropy_coef=config.agent.entropy_coef,
            value_coef=config.agent.value_coef,
            update_epochs=config.agent.update_epochs,
            batch_size=config.agent.batch_size,
        )
    
    logger.info(f"Training {args.agent.upper()} agent for {config.agent.episodes} episodes")
    
    stats = agent.train(env=env, episodes=config.agent.episodes, verbose=True)
    
    checkpoint_path = output_dir / f"{args.agent}_trading.pt"
    agent.save(str(checkpoint_path))
    logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    return stats


if __name__ == "__main__":
    main()

# RL Trading Agent

A production-grade reinforcement learning trading system for E-mini S&P 500 futures. Implements multiple RL algorithms with high-frequency tick data processing, comprehensive risk management, and real-time performance analytics.

## Overview

This system trains RL agents to make trading decisions on E-mini S&P 500 futures (ES) using tick-level market data. The framework addresses key challenges in algorithmic trading:

- Non-stationary market dynamics
- Transaction cost optimization
- Risk-adjusted return maximization
- Real-time decision making at tick frequency

## Features

### RL Algorithms

- **Q-Learning**: Tabular Q-learning with state discretization for interpretable policies
- **DQN**: Deep Q-Network with experience replay and target network stabilization
- **PPO**: Proximal Policy Optimization with GAE advantage estimation

### Trading Environment

- **Gymnasium Interface**: Standard RL environment API for algorithm compatibility
- **Observation Space**: Price, volume, bid-ask spread, order imbalance, volatility
- **Action Space**: Discrete (hold, buy, sell) or continuous position sizing
- **Reward Shaping**: Risk-adjusted returns with transaction cost penalties

### Risk Management

- Position sizing via Kelly criterion
- Stop-loss and take-profit automation
- Maximum drawdown monitoring
- VaR and CVaR analysis
- Intraday position limits

### Performance Analytics

- Sharpe ratio (annualized)
- Sortino ratio (downside deviation)
- Calmar ratio (return/max drawdown)
- Maximum drawdown calculation
- Win rate and profit factor
- Trade-level P&L analysis

## Requirements

- Python 3.9+
- PyTorch 2.0+
- NumPy 1.21+
- Pandas 1.4+
- Gymnasium 0.28+
- PyArrow 10.0+
- Matplotlib 3.5+

## Installation

```bash
git clone <repository-url>
cd rl-trading-agent
pip install -e .
```

For development dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

### Data Preparation

```python
from src.data.tick_processor import TickDataLoader

# Load tick data from Parquet file
loader = TickDataLoader("data/es_ticks.parquet")
data = loader.load(
    start_date="2024-01-01",
    end_date="2024-06-30"
)
print(f"Loaded {len(data):,} ticks")
```

### Training a PPO Agent

```python
from src.environment.market_env import TradingEnvironment
from src.agents.ppo import PPOAgent

# Initialize environment
env = TradingEnvironment(
    data_loader=loader,
    initial_capital=100000,
    max_position=10,
    commission_per_contract=2.50
)

# Initialize agent
agent = PPOAgent(
    state_dim=env.observation_space.shape[0],
    num_actions=env.action_space.n,
    learning_rate=0.0003,
    gamma=0.99,
    clip_epsilon=0.2
)

# Train
training_stats = agent.train(
    env=env,
    episodes=5000,
    rollout_steps=2048
)

# Save trained model
agent.save("models/ppo_es_trading.pt")
```

### Training a DQN Agent

```python
from src.agents.dqn import DQNAgent

agent = DQNAgent(
    state_dim=env.observation_space.shape[0],
    num_actions=3,
    learning_rate=0.0001,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01
)

training_stats = agent.train(env, episodes=10000)
```

### Evaluation

```python
from src.analytics.performance import evaluate_strategy

results = evaluate_strategy(
    agent=agent,
    env=env,
    num_episodes=100,
    verbose=True
)

print(results["report"].summary())
```

### Risk Analysis

```python
from src.analytics.risk import compute_var, compute_cvar

returns = results["episode_returns"]
var_95 = compute_var(returns, confidence=0.95)
cvar_95 = compute_cvar(returns, confidence=0.95)

print(f"VaR (95%): {var_95:.2%}")
print(f"CVaR (95%): {cvar_95:.2%}")
```

## Project Structure

```
rl-trading-agent/
├── configs/
│   └── default.yaml              # Default configuration
├── scripts/
│   ├── train.py                  # Training script
│   └── evaluate.py               # Evaluation script
├── src/
│   ├── agents/
│   │   ├── base.py               # Agent base class
│   │   ├── dqn.py                # DQN implementation
│   │   ├── ppo.py                # PPO implementation
│   │   └── qlearning.py          # Tabular Q-learning
│   ├── analytics/
│   │   ├── performance.py        # Performance metrics
│   │   ├── risk.py               # Risk metrics (VaR, CVaR)
│   │   └── visualization.py      # Plotting utilities
│   ├── data/
│   │   ├── features.py           # Feature engineering
│   │   └── tick_processor.py     # Tick data loading
│   ├── environment/
│   │   ├── market_env.py         # Trading environment
│   │   ├── observation.py        # Observation construction
│   │   └── reward.py             # Reward functions
│   └── utils/
│       └── config.py             # Configuration utilities
└── tests/
    ├── test_agents.py            # Agent tests
    ├── test_environment.py       # Environment tests
    └── test_performance.py       # Analytics tests
```

## Configuration

Key configuration parameters in `configs/default.yaml`:

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| agent | type | Algorithm (ppo, dqn, qlearning) | ppo |
| agent | learning_rate | Optimizer learning rate | 0.0003 |
| agent | gamma | Discount factor | 0.99 |
| agent | episodes | Training episodes | 5000 |
| environment | initial_capital | Starting capital ($) | 100000 |
| environment | max_position | Maximum contracts | 10 |
| environment | commission_per_contract | Commission ($) | 2.50 |
| environment | tick_value | Value per tick ($) | 12.50 |
| data | lookback_window | Observation window (ticks) | 60 |
| risk | max_drawdown | Maximum allowed drawdown | 0.08 |
| risk | stop_loss_pct | Stop-loss threshold | 0.02 |

## Performance Targets

| Metric | Target |
|--------|--------|
| Sharpe Ratio | >= 1.4 |
| Maximum Drawdown | <= 8% |
| Win Rate | >= 55% |
| Profit Factor | >= 1.5 |

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

With coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## References

- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning.
- Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction.

## License

MIT License

"""Performance analytics for trading strategies."""

import numpy as np
from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class PerformanceReport:
    """Performance report container."""
    
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    avg_trade_return: float
    num_trades: int
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "=" * 50,
            "Trading Performance Report",
            "=" * 50,
            f"Total Return:       {self.total_return:>12.2%}",
            f"Annualized Return:  {self.annualized_return:>12.2%}",
            f"Sharpe Ratio:       {self.sharpe_ratio:>12.4f}",
            f"Sortino Ratio:      {self.sortino_ratio:>12.4f}",
            f"Max Drawdown:       {self.max_drawdown:>12.2%}",
            f"Calmar Ratio:       {self.calmar_ratio:>12.4f}",
            f"Win Rate:           {self.win_rate:>12.2%}",
            f"Profit Factor:      {self.profit_factor:>12.4f}",
            f"Avg Trade Return:   {self.avg_trade_return:>12.4%}",
            f"Number of Trades:   {self.num_trades:>12d}",
            "=" * 50,
        ]
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "calmar_ratio": self.calmar_ratio,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "avg_trade_return": self.avg_trade_return,
            "num_trades": self.num_trades,
        }


def compute_sharpe(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Compute annualized Sharpe ratio."""
    if len(returns) < 2:
        return 0.0
    
    excess_returns = returns - risk_free_rate / periods_per_year
    mean_return = np.mean(excess_returns)
    std_return = np.std(excess_returns, ddof=1)
    
    if std_return < 1e-10:
        return 0.0
    
    return mean_return / std_return * np.sqrt(periods_per_year)


def compute_sortino(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Compute annualized Sortino ratio."""
    if len(returns) < 2:
        return 0.0
    
    excess_returns = returns - risk_free_rate / periods_per_year
    mean_return = np.mean(excess_returns)
    
    downside = excess_returns[excess_returns < 0]
    if len(downside) < 1:
        return float("inf") if mean_return > 0 else 0.0
    
    downside_std = np.sqrt(np.mean(downside ** 2))
    
    if downside_std < 1e-10:
        return float("inf") if mean_return > 0 else 0.0
    
    return mean_return / downside_std * np.sqrt(periods_per_year)


def compute_max_drawdown(equity_curve: np.ndarray) -> float:
    """Compute maximum drawdown."""
    if len(equity_curve) < 2:
        return 0.0
    
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (running_max - equity_curve) / running_max
    
    return np.max(drawdown)


def compute_calmar(
    returns: np.ndarray,
    equity_curve: np.ndarray,
    periods_per_year: int = 252,
) -> float:
    """Compute Calmar ratio."""
    ann_return = np.mean(returns) * periods_per_year
    max_dd = compute_max_drawdown(equity_curve)
    
    if max_dd < 1e-10:
        return float("inf") if ann_return > 0 else 0.0
    
    return ann_return / max_dd


def evaluate_strategy(
    agent,
    env,
    num_episodes: int = 100,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Evaluate trading strategy over multiple episodes.
    
    Args:
        agent: Trading agent
        env: Trading environment
        num_episodes: Number of evaluation episodes
        verbose: Print progress
        
    Returns:
        Performance metrics dictionary
    """
    all_returns = []
    all_equity_curves = []
    all_trade_returns = []
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            if hasattr(agent, "select_action"):
                action = agent.select_action(state, training=False)
            else:
                action = 0
            
            state, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        if hasattr(env, "returns_history"):
            all_returns.extend(env.returns_history)
        
        if hasattr(env, "equity_history"):
            all_equity_curves.append(env.equity_history)
        
        if hasattr(env, "trade_history"):
            for trade in env.trade_history:
                if "pnl" in trade:
                    all_trade_returns.append(trade["pnl"])
        
        episode_rewards.append(episode_reward)
        
        if verbose and (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{num_episodes} | Reward: {episode_reward:.4f}")
    
    returns = np.array(all_returns) if all_returns else np.array([0.0])
    
    if all_equity_curves:
        combined_equity = np.concatenate(all_equity_curves)
    else:
        combined_equity = np.array([100000.0])
    
    trade_returns = np.array(all_trade_returns) if all_trade_returns else np.array([])
    
    total_return = (combined_equity[-1] / combined_equity[0]) - 1 if len(combined_equity) > 0 else 0.0
    num_periods = len(returns)
    periods_per_year = 252
    num_years = num_periods / periods_per_year if num_periods > 0 else 1
    ann_return = (1 + total_return) ** (1 / num_years) - 1 if num_years > 0 else 0.0
    
    report = PerformanceReport(
        total_return=total_return,
        annualized_return=ann_return,
        sharpe_ratio=compute_sharpe(returns),
        sortino_ratio=compute_sortino(returns),
        max_drawdown=compute_max_drawdown(combined_equity),
        calmar_ratio=compute_calmar(returns, combined_equity),
        win_rate=np.mean(trade_returns > 0) if len(trade_returns) > 0 else 0.0,
        profit_factor=_compute_profit_factor(trade_returns),
        avg_trade_return=np.mean(trade_returns) if len(trade_returns) > 0 else 0.0,
        num_trades=len(trade_returns),
    )
    
    return {
        "report": report,
        "sharpe": report.sharpe_ratio,
        "max_drawdown": report.max_drawdown,
        "episode_rewards": episode_rewards,
        "mean_reward": np.mean(episode_rewards),
    }


def _compute_profit_factor(trade_returns: np.ndarray) -> float:
    """Compute profit factor from trade returns."""
    if len(trade_returns) == 0:
        return 0.0
    
    gross_profit = np.sum(trade_returns[trade_returns > 0])
    gross_loss = abs(np.sum(trade_returns[trade_returns < 0]))
    
    if gross_loss < 1e-10:
        return float("inf") if gross_profit > 0 else 0.0
    
    return gross_profit / gross_loss

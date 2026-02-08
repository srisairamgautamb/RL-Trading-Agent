"""Reward functions for trading environment."""

import numpy as np
from abc import ABC, abstractmethod
from typing import List


class RewardFunction(ABC):
    """Base class for reward functions."""
    
    @abstractmethod
    def compute(
        self,
        returns: List[float],
        equity: float,
        position: int,
        trade_pnl: float,
        drawdown: float,
    ) -> float:
        """Compute reward signal.
        
        Args:
            returns: List of historical returns
            equity: Current equity
            position: Current position
            trade_pnl: P&L from last trade
            drawdown: Current drawdown
            
        Returns:
            Reward value
        """
        pass


class PnLReward(RewardFunction):
    """Simple P&L-based reward."""
    
    def __init__(self, scale: float = 1.0):
        """Initialize with scaling factor."""
        self.scale = scale
        self.prev_equity = None
    
    def compute(
        self,
        returns: List[float],
        equity: float,
        position: int,
        trade_pnl: float,
        drawdown: float,
    ) -> float:
        """Compute P&L-based reward."""
        if self.prev_equity is None:
            self.prev_equity = equity
            return 0.0
        
        pnl = equity - self.prev_equity
        self.prev_equity = equity
        
        return pnl * self.scale


class SharpeReward(RewardFunction):
    """Sharpe ratio-based reward with risk adjustment."""
    
    def __init__(
        self,
        lookback: int = 20,
        risk_penalty: float = 0.1,
        drawdown_penalty: float = 1.0,
        holding_cost: float = 0.0001,
    ):
        """Initialize Sharpe reward.
        
        Args:
            lookback: Window for Sharpe calculation
            risk_penalty: Penalty for high volatility
            drawdown_penalty: Penalty for drawdowns
            holding_cost: Per-step cost for holding position
        """
        self.lookback = lookback
        self.risk_penalty = risk_penalty
        self.drawdown_penalty = drawdown_penalty
        self.holding_cost = holding_cost
    
    def compute(
        self,
        returns: List[float],
        equity: float,
        position: int,
        trade_pnl: float,
        drawdown: float,
    ) -> float:
        """Compute Sharpe-based reward."""
        if len(returns) < 2:
            return 0.0
        
        recent_returns = np.array(returns[-self.lookback:])
        
        mean_return = np.mean(recent_returns)
        std_return = np.std(recent_returns)
        
        if std_return > 0:
            sharpe = mean_return / std_return
        else:
            sharpe = 0.0
        
        reward = sharpe
        
        if std_return > 0:
            reward -= self.risk_penalty * std_return
        
        if drawdown > 0:
            reward -= self.drawdown_penalty * drawdown
        
        if abs(position) > 0:
            reward -= self.holding_cost * abs(position)
        
        return reward


class RiskAdjustedReward(RewardFunction):
    """Risk-adjusted reward with multiple objectives."""
    
    def __init__(
        self,
        return_weight: float = 1.0,
        risk_weight: float = 0.5,
        drawdown_weight: float = 1.0,
        trade_cost_weight: float = 0.1,
        max_drawdown_threshold: float = 0.08,
    ):
        """Initialize risk-adjusted reward.
        
        Args:
            return_weight: Weight for returns
            risk_weight: Weight for risk penalty
            drawdown_weight: Weight for drawdown penalty
            trade_cost_weight: Weight for trading costs
            max_drawdown_threshold: Drawdown threshold for extra penalty
        """
        self.return_weight = return_weight
        self.risk_weight = risk_weight
        self.drawdown_weight = drawdown_weight
        self.trade_cost_weight = trade_cost_weight
        self.max_drawdown_threshold = max_drawdown_threshold
        
        self.prev_equity = None
    
    def compute(
        self,
        returns: List[float],
        equity: float,
        position: int,
        trade_pnl: float,
        drawdown: float,
    ) -> float:
        """Compute risk-adjusted reward."""
        if self.prev_equity is None:
            self.prev_equity = equity
            return 0.0
        
        step_return = (equity - self.prev_equity) / self.prev_equity if self.prev_equity > 0 else 0.0
        self.prev_equity = equity
        
        reward = self.return_weight * step_return
        
        if len(returns) >= 20:
            volatility = np.std(returns[-20:])
            reward -= self.risk_weight * volatility
        
        reward -= self.drawdown_weight * drawdown
        
        if drawdown > self.max_drawdown_threshold:
            excess = drawdown - self.max_drawdown_threshold
            reward -= 2.0 * excess
        
        if trade_pnl < 0:
            reward += self.trade_cost_weight * trade_pnl
        
        return reward


class SortinoReward(RewardFunction):
    """Sortino ratio-based reward focusing on downside risk."""
    
    def __init__(self, lookback: int = 20, target_return: float = 0.0):
        """Initialize Sortino reward.
        
        Args:
            lookback: Window for Sortino calculation
            target_return: Target return for downside deviation
        """
        self.lookback = lookback
        self.target_return = target_return
    
    def compute(
        self,
        returns: List[float],
        equity: float,
        position: int,
        trade_pnl: float,
        drawdown: float,
    ) -> float:
        """Compute Sortino-based reward."""
        if len(returns) < 5:
            return 0.0
        
        recent_returns = np.array(returns[-self.lookback:])
        
        mean_return = np.mean(recent_returns)
        
        downside_returns = recent_returns[recent_returns < self.target_return]
        if len(downside_returns) > 0:
            downside_std = np.sqrt(np.mean(downside_returns ** 2))
        else:
            downside_std = 1e-8
        
        if downside_std > 0:
            sortino = (mean_return - self.target_return) / downside_std
        else:
            sortino = mean_return * 100
        
        return sortino

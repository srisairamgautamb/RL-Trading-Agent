"""Gymnasium-compatible trading environment for E-mini S&P 500."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, List

from .observation import ObservationBuilder
from .reward import RewardFunction, SharpeReward


@dataclass
class Position:
    """Represents current trading position."""
    
    quantity: int = 0
    entry_price: float = 0.0
    entry_time: int = 0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0


@dataclass
class AccountState:
    """Trading account state."""
    
    equity: float = 100000.0
    cash: float = 100000.0
    margin_used: float = 0.0
    position: Position = field(default_factory=Position)
    
    def update_equity(self, current_price: float, tick_value: float):
        """Update account equity based on position."""
        if self.position.quantity != 0:
            price_diff = current_price - self.position.entry_price
            self.position.unrealized_pnl = price_diff * self.position.quantity * tick_value
        else:
            self.position.unrealized_pnl = 0.0
        
        self.equity = self.cash + self.position.unrealized_pnl


class TradingEnvironment(gym.Env):
    """Trading environment for RL agents."""
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        prices: np.ndarray,
        volumes: Optional[np.ndarray] = None,
        initial_capital: float = 100000.0,
        max_position: int = 10,
        commission_per_contract: float = 2.50,
        tick_value: float = 12.50,
        tick_size: float = 0.25,
        slippage_ticks: int = 1,
        lookback_window: int = 60,
        reward_function: Optional[RewardFunction] = None,
        seed: Optional[int] = None,
    ):
        """Initialize trading environment.
        
        Args:
            prices: Array of historical prices
            volumes: Optional array of volumes
            initial_capital: Starting capital
            max_position: Maximum position size
            commission_per_contract: Commission per contract traded
            tick_value: Dollar value per tick ($12.50 for ES)
            tick_size: Minimum price increment (0.25 for ES)
            slippage_ticks: Expected slippage in ticks
            lookback_window: Observation window size
            reward_function: Custom reward function
            seed: Random seed
        """
        super().__init__()
        
        self.prices = prices
        self.volumes = volumes if volumes is not None else np.ones(len(prices))
        self.initial_capital = initial_capital
        self.max_position = max_position
        self.commission = commission_per_contract
        self.tick_value = tick_value
        self.tick_size = tick_size
        self.slippage_ticks = slippage_ticks
        self.lookback_window = lookback_window
        
        self.reward_fn = reward_function or SharpeReward()
        self.obs_builder = ObservationBuilder(lookback_window)
        
        state_dim = self.obs_builder.get_state_dim(len(self.prices))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32,
        )
        
        self.action_space = spaces.Discrete(3)
        
        self._rng = np.random.default_rng(seed)
        self.reset()
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        
        self.current_step = self.lookback_window
        self.account = AccountState(
            equity=self.initial_capital,
            cash=self.initial_capital,
        )
        
        self.equity_history = [self.initial_capital]
        self.trade_history = []
        self.returns_history = []
        
        self.max_equity = self.initial_capital
        self.current_drawdown = 0.0
        
        return self._get_observation(), self._get_info()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one trading step.
        
        Actions:
            0: Hold
            1: Buy
            2: Sell
        """
        current_price = self.prices[self.current_step]
        prev_equity = self.account.equity
        
        trade_executed = False
        trade_pnl = 0.0
        
        if action == 1:
            trade_pnl = self._execute_buy(current_price)
            trade_executed = True
        elif action == 2:
            trade_pnl = self._execute_sell(current_price)
            trade_executed = True
        
        self.account.update_equity(current_price, self.tick_value)
        
        self.current_step += 1
        
        step_return = (self.account.equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
        self.returns_history.append(step_return)
        self.equity_history.append(self.account.equity)
        
        if self.account.equity > self.max_equity:
            self.max_equity = self.account.equity
        self.current_drawdown = (self.max_equity - self.account.equity) / self.max_equity
        
        reward = self.reward_fn.compute(
            returns=self.returns_history,
            equity=self.account.equity,
            position=self.account.position.quantity,
            trade_pnl=trade_pnl,
            drawdown=self.current_drawdown,
        )
        
        terminated = (
            self.current_step >= len(self.prices) - 1
            or self.account.equity <= 0
            or self.current_drawdown >= 0.15
        )
        truncated = False
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _execute_buy(self, price: float) -> float:
        """Execute buy order."""
        if self.account.position.quantity >= self.max_position:
            return 0.0
        
        execution_price = price + self.slippage_ticks * self.tick_size
        
        if self.account.position.quantity < 0:
            close_qty = min(1, abs(self.account.position.quantity))
            pnl = self._close_position(close_qty, execution_price)
            return pnl
        
        self.account.position.quantity += 1
        if self.account.position.quantity == 1:
            self.account.position.entry_price = execution_price
            self.account.position.entry_time = self.current_step
        else:
            total_qty = self.account.position.quantity
            self.account.position.entry_price = (
                (self.account.position.entry_price * (total_qty - 1) + execution_price) / total_qty
            )
        
        self.account.cash -= self.commission
        
        self.trade_history.append({
            "step": self.current_step,
            "action": "buy",
            "price": execution_price,
            "quantity": 1,
        })
        
        return -self.commission
    
    def _execute_sell(self, price: float) -> float:
        """Execute sell order."""
        if self.account.position.quantity <= -self.max_position:
            return 0.0
        
        execution_price = price - self.slippage_ticks * self.tick_size
        
        if self.account.position.quantity > 0:
            close_qty = min(1, self.account.position.quantity)
            pnl = self._close_position(close_qty, execution_price)
            return pnl
        
        self.account.position.quantity -= 1
        if self.account.position.quantity == -1:
            self.account.position.entry_price = execution_price
            self.account.position.entry_time = self.current_step
        else:
            total_qty = abs(self.account.position.quantity)
            self.account.position.entry_price = (
                (self.account.position.entry_price * (total_qty - 1) + execution_price) / total_qty
            )
        
        self.account.cash -= self.commission
        
        self.trade_history.append({
            "step": self.current_step,
            "action": "sell",
            "price": execution_price,
            "quantity": 1,
        })
        
        return -self.commission
    
    def _close_position(self, quantity: int, price: float) -> float:
        """Close part of current position."""
        if self.account.position.quantity > 0:
            pnl = (price - self.account.position.entry_price) * quantity * self.tick_value
        else:
            pnl = (self.account.position.entry_price - price) * quantity * self.tick_value
        
        pnl -= self.commission
        self.account.cash += pnl
        self.account.position.realized_pnl += pnl
        
        if self.account.position.quantity > 0:
            self.account.position.quantity -= quantity
        else:
            self.account.position.quantity += quantity
        
        if self.account.position.quantity == 0:
            self.account.position.entry_price = 0.0
        
        return pnl
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        start_idx = max(0, self.current_step - self.lookback_window)
        end_idx = self.current_step + 1
        
        price_window = self.prices[start_idx:end_idx]
        volume_window = self.volumes[start_idx:end_idx]
        
        return self.obs_builder.build(
            prices=price_window,
            volumes=volume_window,
            position=self.account.position.quantity,
            equity=self.account.equity,
            max_position=self.max_position,
            current_price=self.prices[self.current_step],
        )
    
    def _get_info(self) -> Dict[str, Any]:
        """Return auxiliary information."""
        return {
            "step": self.current_step,
            "equity": self.account.equity,
            "position": self.account.position.quantity,
            "realized_pnl": self.account.position.realized_pnl,
            "unrealized_pnl": self.account.position.unrealized_pnl,
            "drawdown": self.current_drawdown,
            "num_trades": len(self.trade_history),
        }

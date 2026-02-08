"""Risk analytics and metrics."""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class RiskMetrics:
    """Container for risk metrics."""
    
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    max_drawdown: float
    volatility: float
    downside_deviation: float
    
    def summary(self) -> str:
        """Generate risk summary."""
        lines = [
            "Risk Metrics",
            "-" * 30,
            f"VaR (95%):            {self.var_95:>10.4f}",
            f"VaR (99%):            {self.var_99:>10.4f}",
            f"CVaR (95%):           {self.cvar_95:>10.4f}",
            f"CVaR (99%):           {self.cvar_99:>10.4f}",
            f"Max Drawdown:         {self.max_drawdown:>10.2%}",
            f"Volatility:           {self.volatility:>10.2%}",
            f"Downside Deviation:   {self.downside_deviation:>10.4f}",
        ]
        return "\n".join(lines)


def compute_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    method: str = "historical",
) -> float:
    """Compute Value at Risk.
    
    Args:
        returns: Array of returns
        confidence: Confidence level
        method: "historical" or "parametric"
        
    Returns:
        VaR at specified confidence level
    """
    if len(returns) == 0:
        return 0.0
    
    if method == "historical":
        return -np.percentile(returns, (1 - confidence) * 100)
    
    elif method == "parametric":
        from scipy.stats import norm
        mu = np.mean(returns)
        sigma = np.std(returns)
        return -(mu + sigma * norm.ppf(1 - confidence))
    
    else:
        raise ValueError(f"Unknown VaR method: {method}")


def compute_cvar(
    returns: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """Compute Conditional Value at Risk (Expected Shortfall).
    
    Args:
        returns: Array of returns
        confidence: Confidence level
        
    Returns:
        CVaR at specified confidence level
    """
    if len(returns) == 0:
        return 0.0
    
    var = compute_var(returns, confidence)
    
    tail_returns = returns[returns <= -var]
    
    if len(tail_returns) == 0:
        return var
    
    return -np.mean(tail_returns)


def compute_drawdown_series(equity: np.ndarray) -> np.ndarray:
    """Compute drawdown series from equity curve."""
    running_max = np.maximum.accumulate(equity)
    drawdown = (running_max - equity) / running_max
    return drawdown


def compute_max_drawdown_duration(equity: np.ndarray) -> int:
    """Compute maximum drawdown duration in periods."""
    running_max = np.maximum.accumulate(equity)
    
    duration = 0
    max_duration = 0
    
    for i in range(len(equity)):
        if equity[i] < running_max[i]:
            duration += 1
            max_duration = max(max_duration, duration)
        else:
            duration = 0
    
    return max_duration


def compute_risk_metrics(
    returns: np.ndarray,
    equity: Optional[np.ndarray] = None,
    periods_per_year: int = 252,
) -> RiskMetrics:
    """Compute comprehensive risk metrics.
    
    Args:
        returns: Array of returns
        equity: Optional equity curve
        periods_per_year: Trading periods per year
        
    Returns:
        RiskMetrics object
    """
    if len(returns) == 0:
        return RiskMetrics(0, 0, 0, 0, 0, 0, 0)
    
    var_95 = compute_var(returns, 0.95)
    var_99 = compute_var(returns, 0.99)
    cvar_95 = compute_cvar(returns, 0.95)
    cvar_99 = compute_cvar(returns, 0.99)
    
    if equity is not None:
        dd_series = compute_drawdown_series(equity)
        max_dd = np.max(dd_series)
    else:
        equity_from_returns = np.cumprod(1 + returns)
        dd_series = compute_drawdown_series(equity_from_returns)
        max_dd = np.max(dd_series)
    
    volatility = np.std(returns) * np.sqrt(periods_per_year)
    
    negative_returns = returns[returns < 0]
    if len(negative_returns) > 0:
        downside_dev = np.sqrt(np.mean(negative_returns ** 2))
    else:
        downside_dev = 0.0
    
    return RiskMetrics(
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        cvar_99=cvar_99,
        max_drawdown=max_dd,
        volatility=volatility,
        downside_deviation=downside_dev,
    )


def kelly_criterion(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
) -> float:
    """Calculate Kelly criterion for position sizing.
    
    Args:
        win_rate: Probability of winning trade
        avg_win: Average winning trade return
        avg_loss: Average losing trade return (positive value)
        
    Returns:
        Optimal fraction of capital to bet
    """
    if avg_loss == 0:
        return 0.0
    
    win_loss_ratio = avg_win / avg_loss
    
    kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
    
    return max(0, kelly)

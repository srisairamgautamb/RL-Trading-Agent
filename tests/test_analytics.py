"""Tests for analytics."""

import pytest
import numpy as np

from src.analytics.performance import compute_sharpe, compute_max_drawdown, compute_sortino
from src.analytics.risk import compute_var, compute_cvar, compute_risk_metrics


class TestPerformanceMetrics:
    """Test performance metric calculations."""
    
    def test_sharpe_positive(self):
        returns = np.array([0.01, 0.02, 0.01, 0.03, 0.01])
        sharpe = compute_sharpe(returns)
        assert sharpe > 0
    
    def test_sharpe_negative(self):
        returns = np.array([-0.01, -0.02, -0.01, -0.03])
        sharpe = compute_sharpe(returns)
        assert sharpe < 0
    
    def test_max_drawdown(self):
        equity = np.array([100, 110, 105, 120, 90, 100])
        mdd = compute_max_drawdown(equity)
        assert mdd == pytest.approx(0.25, rel=0.01)
    
    def test_sortino(self):
        returns = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
        sortino = compute_sortino(returns)
        assert isinstance(sortino, float)


class TestRiskMetrics:
    """Test risk metric calculations."""
    
    def test_var(self):
        returns = np.random.randn(1000) * 0.02
        var = compute_var(returns, 0.95)
        assert var > 0
    
    def test_cvar(self):
        returns = np.random.randn(1000) * 0.02
        cvar = compute_cvar(returns, 0.95)
        var = compute_var(returns, 0.95)
        assert cvar >= var
    
    def test_risk_metrics(self):
        returns = np.random.randn(252) * 0.02
        metrics = compute_risk_metrics(returns)
        assert metrics.var_95 > 0
        assert metrics.volatility > 0

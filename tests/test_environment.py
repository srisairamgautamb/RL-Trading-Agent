"""Tests for trading environment."""

import pytest
import numpy as np

from src.environment.market_env import TradingEnvironment
from src.data.tick_processor import SyntheticTickGenerator


class TestTradingEnvironment:
    """Test trading environment."""
    
    @pytest.fixture
    def prices(self):
        generator = SyntheticTickGenerator(seed=42)
        tick_data = generator.generate(10000)
        return tick_data.price
    
    @pytest.fixture
    def env(self, prices):
        return TradingEnvironment(prices=prices, seed=42)
    
    def test_reset(self, env):
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape
        assert info["equity"] == env.initial_capital
    
    def test_step_hold(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert info["position"] == 0
    
    def test_step_buy(self, env):
        env.reset()
        env.step(1)
        info = env._get_info()
        assert info["position"] == 1
    
    def test_step_sell(self, env):
        env.reset()
        env.step(2)
        info = env._get_info()
        assert info["position"] == -1


class TestEnvironmentIntegration:
    """Integration tests for environment."""
    
    def test_full_episode(self):
        generator = SyntheticTickGenerator(seed=42)
        tick_data = generator.generate(1000)
        env = TradingEnvironment(prices=tick_data.price)
        
        obs, _ = env.reset()
        done = False
        steps = 0
        
        while not done and steps < 1000:
            action = np.random.randint(3)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert steps > 0

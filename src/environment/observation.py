"""Observation space construction for trading environment."""

import numpy as np
from typing import Optional


class ObservationBuilder:
    """Build observation vectors from market state."""
    
    def __init__(
        self,
        lookback_window: int = 60,
        include_volume: bool = True,
        include_returns: bool = True,
        include_volatility: bool = True,
    ):
        """Initialize observation builder.
        
        Args:
            lookback_window: Number of historical steps to include
            include_volume: Include volume features
            include_returns: Include return features
            include_volatility: Include volatility features
        """
        self.lookback_window = lookback_window
        self.include_volume = include_volume
        self.include_returns = include_returns
        self.include_volatility = include_volatility
    
    def get_state_dim(self, total_steps: int) -> int:
        """Calculate state dimension.
        
        Returns:
            Total dimension of observation vector
        """
        dim = 5
        
        dim += 5
        dim += 5
        dim += 5
        dim += 3
        
        return dim
    
    def build(
        self,
        prices: np.ndarray,
        volumes: np.ndarray,
        position: int,
        equity: float,
        max_position: int,
        current_price: float,
    ) -> np.ndarray:
        """Build observation vector.
        
        Args:
            prices: Price window
            volumes: Volume window
            position: Current position
            equity: Current equity
            max_position: Maximum position size
            current_price: Current market price
            
        Returns:
            Observation vector
        """
        features = []
        
        returns = self._compute_returns(prices)
        
        returns_5 = returns[-5:].mean() if len(returns) >= 5 else 0.0
        returns_10 = returns[-10:].mean() if len(returns) >= 10 else 0.0
        returns_20 = returns[-20:].mean() if len(returns) >= 20 else 0.0
        returns_60 = returns.mean() if len(returns) > 0 else 0.0
        cumulative_return = np.sum(returns) if len(returns) > 0 else 0.0
        
        features.extend([returns_5, returns_10, returns_20, returns_60, cumulative_return])
        
        vol_5 = returns[-5:].std() if len(returns) >= 5 else 0.0
        vol_10 = returns[-10:].std() if len(returns) >= 10 else 0.0
        vol_20 = returns[-20:].std() if len(returns) >= 20 else 0.0
        vol_60 = returns.std() if len(returns) > 0 else 0.0
        vol_ratio = vol_5 / vol_20 if vol_20 > 0 else 1.0
        
        features.extend([vol_5, vol_10, vol_20, vol_60, vol_ratio])
        
        if len(prices) > 0:
            sma_5 = prices[-5:].mean() if len(prices) >= 5 else prices[-1]
            sma_10 = prices[-10:].mean() if len(prices) >= 10 else prices[-1]
            sma_20 = prices[-20:].mean() if len(prices) >= 20 else prices[-1]
            
            price_to_sma5 = (current_price / sma_5 - 1) if sma_5 > 0 else 0.0
            price_to_sma10 = (current_price / sma_10 - 1) if sma_10 > 0 else 0.0
            price_to_sma20 = (current_price / sma_20 - 1) if sma_20 > 0 else 0.0
            sma5_to_sma20 = (sma_5 / sma_20 - 1) if sma_20 > 0 else 0.0
            
            high_20 = prices[-20:].max() if len(prices) >= 20 else prices.max()
            low_20 = prices[-20:].min() if len(prices) >= 20 else prices.min()
            price_position = (current_price - low_20) / (high_20 - low_20 + 1e-8)
        else:
            price_to_sma5 = price_to_sma10 = price_to_sma20 = sma5_to_sma20 = price_position = 0.0
        
        features.extend([price_to_sma5, price_to_sma10, price_to_sma20, sma5_to_sma20, price_position])
        
        if len(volumes) > 0:
            volume_ma = volumes.mean()
            volume_relative = volumes[-1] / volume_ma if volume_ma > 0 else 1.0
            volume_trend = (volumes[-5:].mean() / volumes[-20:].mean() - 1) if len(volumes) >= 20 else 0.0
        else:
            volume_relative = 1.0
            volume_trend = 0.0
        
        features.extend([volume_relative, volume_trend])
        
        normalized_position = position / max_position if max_position > 0 else 0.0
        features.append(normalized_position)
        
        return np.array(features, dtype=np.float32)
    
    def _compute_returns(self, prices: np.ndarray) -> np.ndarray:
        """Compute log returns from price series."""
        if len(prices) < 2:
            return np.array([])
        
        returns = np.diff(np.log(prices))
        returns = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
        
        return returns
    
    def _compute_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        """Compute RSI indicator."""
        if len(prices) < period + 1:
            return 50.0
        
        returns = np.diff(prices)
        gains = np.where(returns > 0, returns, 0)
        losses = np.where(returns < 0, -returns, 0)
        
        avg_gain = gains[-period:].mean()
        avg_loss = losses[-period:].mean()
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi


class FeatureNormalizer:
    """Normalize features using running statistics."""
    
    def __init__(self, feature_dim: int, clip: float = 10.0):
        """Initialize normalizer.
        
        Args:
            feature_dim: Number of features
            clip: Clip normalized values to [-clip, clip]
        """
        self.feature_dim = feature_dim
        self.clip = clip
        
        self.mean = np.zeros(feature_dim)
        self.var = np.ones(feature_dim)
        self.count = 1e-4
    
    def update(self, batch: np.ndarray):
        """Update running statistics with new batch."""
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]
        
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / total_count
        self.var = m2 / total_count
        self.count = total_count
    
    def normalize(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using running statistics."""
        normalized = (features - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(normalized, -self.clip, self.clip)

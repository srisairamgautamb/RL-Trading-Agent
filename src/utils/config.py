"""Configuration management."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class AgentConfig:
    """Agent configuration."""
    type: str = "ppo"
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    episodes: int = 5000
    batch_size: int = 256
    update_epochs: int = 10


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    initial_capital: float = 100000
    max_position: int = 10
    commission_per_contract: float = 2.50
    tick_value: float = 12.50
    tick_size: float = 0.25
    slippage_ticks: int = 1


@dataclass
class DataConfig:
    """Data configuration."""
    lookback_window: int = 60
    features: List[str] = field(default_factory=lambda: ["price", "volume"])
    train_start: str = "2020-01-01"
    train_end: str = "2023-12-31"
    test_start: str = "2024-01-01"
    test_end: str = "2024-06-30"


@dataclass
class RiskConfig:
    """Risk management configuration."""
    max_drawdown: float = 0.08
    position_sizing: str = "kelly"
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04


@dataclass
class Config:
    """Complete configuration."""
    agent: AgentConfig = field(default_factory=AgentConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        return cls(
            agent=AgentConfig(**data.get("agent", {})),
            environment=EnvironmentConfig(**data.get("environment", {})),
            data=DataConfig(**data.get("data", {})),
            risk=RiskConfig(**data.get("risk", {})),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent.__dict__,
            "environment": self.environment.__dict__,
            "data": self.data.__dict__,
            "risk": self.risk.__dict__,
        }


def load_config(path: str) -> Config:
    """Load configuration from YAML file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        data = yaml.safe_load(f)
    return Config.from_dict(data)

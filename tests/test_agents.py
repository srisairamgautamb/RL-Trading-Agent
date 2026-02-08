"""Tests for RL agents."""

import pytest
import numpy as np

from src.agents.qlearning import QLearningAgent
from src.agents.dqn import DQNAgent
from src.agents.ppo import PPOAgent


class TestQLearningAgent:
    """Test Q-learning agent."""
    
    @pytest.fixture
    def agent(self):
        return QLearningAgent(state_dim=10, num_actions=3)
    
    def test_select_action(self, agent):
        state = np.random.randn(10).astype(np.float32)
        action = agent.select_action(state)
        assert 0 <= action < 3
    
    def test_update(self, agent):
        state = np.random.randn(10).astype(np.float32)
        next_state = np.random.randn(10).astype(np.float32)
        agent.update(state, 1, 0.1, next_state, False)
        assert agent.training_steps == 1


class TestDQNAgent:
    """Test DQN agent."""
    
    @pytest.fixture
    def agent(self):
        return DQNAgent(state_dim=10, num_actions=3, hidden_dims=[32, 32])
    
    def test_select_action(self, agent):
        state = np.random.randn(10).astype(np.float32)
        action = agent.select_action(state)
        assert 0 <= action < 3
    
    def test_store_transition(self, agent):
        state = np.random.randn(10).astype(np.float32)
        next_state = np.random.randn(10).astype(np.float32)
        agent.store_transition(state, 1, 0.1, next_state, False)
        assert len(agent.replay_buffer) == 1


class TestPPOAgent:
    """Test PPO agent."""
    
    @pytest.fixture
    def agent(self):
        return PPOAgent(state_dim=10, num_actions=3, hidden_dims=[32, 32])
    
    def test_select_action(self, agent):
        state = np.random.randn(10).astype(np.float32)
        action = agent.select_action(state)
        assert 0 <= action < 3
    
    def test_get_action_and_value(self, agent):
        state = np.random.randn(10).astype(np.float32)
        action, log_prob, value = agent.get_action_and_value(state)
        assert 0 <= action < 3
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

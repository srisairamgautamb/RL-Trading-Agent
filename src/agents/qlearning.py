"""Tabular Q-learning agent for discrete state-action spaces."""

import numpy as np
import pickle
from typing import Dict, Any, Optional, Tuple
from collections import defaultdict

from .base import BaseAgent


class StateDiscretizer:
    """Discretize continuous state into bins."""
    
    def __init__(
        self,
        state_dim: int,
        bins_per_dim: int = 10,
        low: Optional[np.ndarray] = None,
        high: Optional[np.ndarray] = None,
    ):
        """Initialize discretizer.
        
        Args:
            state_dim: Dimension of state space
            bins_per_dim: Number of bins per dimension
            low: Lower bounds for each dimension
            high: Upper bounds for each dimension
        """
        self.state_dim = state_dim
        self.bins_per_dim = bins_per_dim
        
        self.low = low if low is not None else np.full(state_dim, -3.0)
        self.high = high if high is not None else np.full(state_dim, 3.0)
        
        self.bins = [
            np.linspace(self.low[i], self.high[i], bins_per_dim + 1)
            for i in range(state_dim)
        ]
    
    def discretize(self, state: np.ndarray) -> Tuple[int, ...]:
        """Convert continuous state to discrete tuple."""
        discrete = tuple(
            min(self.bins_per_dim - 1, max(0, np.digitize(state[i], self.bins[i]) - 1))
            for i in range(self.state_dim)
        )
        return discrete


class QLearningAgent(BaseAgent):
    """Tabular Q-learning agent."""
    
    def __init__(
        self,
        state_dim: int,
        num_actions: int = 3,
        learning_rate: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        bins_per_dim: int = 10,
    ):
        """Initialize Q-learning agent.
        
        Args:
            state_dim: Dimension of state space
            num_actions: Number of actions (0=hold, 1=buy, 2=sell)
            learning_rate: Learning rate alpha
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Exploration decay rate
            bins_per_dim: Discretization bins per dimension
        """
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        self.discretizer = StateDiscretizer(state_dim, bins_per_dim)
        
        self.q_table = defaultdict(lambda: np.zeros(num_actions))
        
        self.training_steps = 0
        self.episode_rewards = []
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)
        
        discrete_state = self.discretizer.discretize(state)
        q_values = self.q_table[discrete_state]
        
        return int(np.argmax(q_values))
    
    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Update Q-value for state-action pair.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        discrete_state = self.discretizer.discretize(state)
        discrete_next_state = self.discretizer.discretize(next_state)
        
        current_q = self.q_table[discrete_state][action]
        
        if done:
            target = reward
        else:
            next_q_max = np.max(self.q_table[discrete_next_state])
            target = reward + self.gamma * next_q_max
        
        self.q_table[discrete_state][action] = current_q + self.learning_rate * (target - current_q)
        
        self.training_steps += 1
    
    def train(
        self,
        env,
        episodes: int,
        max_steps: int = 10000,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Train agent on environment."""
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(episodes):
            state, _ = env.reset()
            episode_reward = 0
            
            for step in range(max_steps):
                action = self.select_action(state, training=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                self.update(state, action, reward, next_state, done)
                
                state = next_state
                episode_reward += reward
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(step + 1)
            
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            
            if verbose and (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_length = np.mean(episode_lengths[-100:])
                print(
                    f"Episode {episode + 1}/{episodes} | "
                    f"Avg Reward: {avg_reward:.4f} | "
                    f"Avg Length: {avg_length:.1f} | "
                    f"Epsilon: {self.epsilon:.4f} | "
                    f"Q-States: {len(self.q_table)}"
                )
        
        self.episode_rewards = episode_rewards
        
        return {
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "final_epsilon": self.epsilon,
            "num_q_states": len(self.q_table),
        }
    
    def get_policy(self) -> Dict[Tuple, int]:
        """Extract deterministic policy from Q-table."""
        policy = {}
        for state, q_values in self.q_table.items():
            policy[state] = int(np.argmax(q_values))
        return policy
    
    def save(self, path: str):
        """Save agent to file."""
        data = {
            "q_table": dict(self.q_table),
            "epsilon": self.epsilon,
            "training_steps": self.training_steps,
            "state_dim": self.state_dim,
            "num_actions": self.num_actions,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
    
    def load(self, path: str):
        """Load agent from file."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions))
        self.q_table.update(data["q_table"])
        self.epsilon = data["epsilon"]
        self.training_steps = data["training_steps"]

"""Proximal Policy Optimization agent for trading."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass, field

from .base import BaseAgent


@dataclass
class RolloutBuffer:
    """Buffer for on-policy rollout data."""
    
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
    
    def add(self, state, action, reward, value, log_prob, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def compute_returns(self, last_value: float, gamma: float, gae_lambda: float):
        """Compute GAE advantages and returns."""
        num_steps = len(self.rewards)
        advantages = np.zeros(num_steps)
        returns = np.zeros(num_steps)
        
        last_gae = 0.0
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_value = last_value
                next_non_terminal = 1.0 - float(self.dones[t])
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - float(self.dones[t])
            
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + self.values[t]
        
        return returns, advantages


class ActorCritic(nn.Module):
    """Actor-Critic network for PPO."""
    
    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dims: List[int] = None,
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.Tanh(),
            ])
            prev_dim = hidden_dim
        
        self.shared = nn.Sequential(*layers)
        
        self.actor = nn.Sequential(
            nn.Linear(prev_dim, num_actions),
            nn.Softmax(dim=-1),
        )
        
        self.critic = nn.Linear(prev_dim, 1)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        
        nn.init.orthogonal_(self.actor[0].weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(state)
        action_probs = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return action_probs, value
    
    def get_action_and_value(self, state: torch.Tensor, action: torch.Tensor = None):
        action_probs, value = self.forward(state)
        dist = torch.distributions.Categorical(action_probs)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value


class PPOAgent(BaseAgent):
    """Proximal Policy Optimization trading agent."""
    
    def __init__(
        self,
        state_dim: int,
        num_actions: int = 3,
        hidden_dims: List[int] = None,
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 10,
        batch_size: int = 64,
        device: str = "auto",
    ):
        """Initialize PPO agent."""
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        
        self.network = ActorCritic(state_dim, num_actions, hidden_dims).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
        self.rollout_buffer = RolloutBuffer()
        
        self.policy_losses = []
        self.value_losses = []
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select action from policy."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_probs, _ = self.network(state_tensor)
            
            if training:
                dist = torch.distributions.Categorical(action_probs)
                action = dist.sample()
            else:
                action = action_probs.argmax(dim=1)
            
            return action.item()
    
    def get_action_and_value(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Get action, log probability, and value."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, log_prob, _, value = self.network.get_action_and_value(state_tensor)
            
        return action.item(), log_prob.item(), value.item()
    
    def update(self, last_value: float) -> Dict[str, float]:
        """Perform PPO update on collected rollout."""
        returns, advantages = self.rollout_buffer.compute_returns(
            last_value, self.gamma, self.gae_lambda
        )
        
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        states = torch.FloatTensor(np.array(self.rollout_buffer.states)).to(self.device)
        actions = torch.LongTensor(self.rollout_buffer.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.rollout_buffer.log_probs).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        
        num_samples = len(states)
        indices = np.arange(num_samples)
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_updates = 0
        
        for epoch in range(self.update_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, num_samples, self.batch_size):
                end = min(start + self.batch_size, num_samples)
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(
                    batch_states, batch_actions
                )
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                value_loss = nn.MSELoss()(new_values, batch_returns)
                
                entropy_loss = -entropy.mean()
                
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_updates += 1
        
        self.rollout_buffer.clear()
        
        avg_policy_loss = total_policy_loss / num_updates
        avg_value_loss = total_value_loss / num_updates
        
        self.policy_losses.append(avg_policy_loss)
        self.value_losses.append(avg_value_loss)
        
        return {"policy_loss": avg_policy_loss, "value_loss": avg_value_loss}
    
    def train(
        self,
        env,
        episodes: int,
        rollout_steps: int = 2048,
        max_steps: int = 10000,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Train agent on environment."""
        episode_rewards = []
        episode_sharpes = []
        current_episode_reward = 0
        
        state, _ = env.reset()
        
        for episode in range(episodes):
            for _ in range(rollout_steps):
                action, log_prob, value = self.get_action_and_value(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                self.rollout_buffer.add(state, action, reward, value, log_prob, done)
                
                current_episode_reward += reward
                
                if done:
                    episode_rewards.append(current_episode_reward)
                    current_episode_reward = 0
                    state, _ = env.reset()
                else:
                    state = next_state
            
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                _, last_value = self.network(state_tensor)
                last_value = last_value.item()
            
            update_stats = self.update(last_value)
            
            if verbose and (episode + 1) % 10 == 0:
                if episode_rewards:
                    avg_reward = np.mean(episode_rewards[-10:])
                else:
                    avg_reward = 0.0
                print(
                    f"Episode {episode + 1}/{episodes} | "
                    f"Avg Reward: {avg_reward:.4f} | "
                    f"Policy Loss: {update_stats['policy_loss']:.4f}"
                )
        
        return {
            "episode_rewards": episode_rewards,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
        }
    
    def save(self, path: str):
        """Save agent checkpoint."""
        torch.save({
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)
    
    def load(self, path: str):
        """Load agent checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

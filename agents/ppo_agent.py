"""
PPO (Proximal Policy Optimization) Agent implementation for enhanced single satellite scenarios.
Implements policy gradient method with clipped objective function.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple, Optional, List
from config.parameters import TRAINING_PARAMS, PPO_PARAMS, NN_PARAMS

class PPONetwork(nn.Module):
    """
    PPO Network with policy and value heads.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_layers: list = None):
        """
        Initialize the PPO Network.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            hidden_layers (list): List of hidden layer sizes
        """
        super(PPONetwork, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = NN_PARAMS['hidden_layers']
            
        # Enhanced architecture for better performance
        hidden_layers = [256, 128, 64, 32]  # Enhanced architecture
            
        # Shared layers
        shared_layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_layers[:-1]:  # All but last layer
            shared_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(NN_PARAMS['dropout_rate'])
            ])
            input_dim = hidden_dim
            
        self.shared_layers = nn.Sequential(*shared_layers)
        
        # Policy head (action probabilities)
        self.policy_head = nn.Sequential(
            nn.Linear(input_dim, hidden_layers[-1]),
            nn.ReLU(),
            nn.Linear(hidden_layers[-1], action_dim)
        )
        
        # Value head (state value)
        self.value_head = nn.Sequential(
            nn.Linear(input_dim, hidden_layers[-1]),
            nn.ReLU(),
            nn.Linear(hidden_layers[-1], 1)
        )
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the network.
        
        Args:
            state (torch.Tensor): Input state
            
        Returns:
            tuple: (action_logits, state_value)
        """
        shared_features = self.shared_layers(state)
        
        action_logits = self.policy_head(shared_features)
        state_value = self.value_head(shared_features)
        
        return action_logits, state_value
        
    def get_action_probs(self, state: torch.Tensor) -> torch.Tensor:
        """Get action probabilities."""
        action_logits, _ = self.forward(state)
        return F.softmax(action_logits, dim=-1)
        
    def get_action_log_probs(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Get log probabilities of specific actions."""
        action_logits, _ = self.forward(state)
        action_probs = F.softmax(action_logits, dim=-1)
        action_dist = torch.distributions.Categorical(action_probs)
        return action_dist.log_prob(actions)


class PPOMemory:
    """
    Memory buffer for PPO to store trajectories.
    """
    
    def __init__(self):
        """Initialize PPO memory."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
    def add(self, state, action, reward, value, log_prob, done):
        """Add experience to memory."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
        
    def clear(self):
        """Clear memory."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO Agent implementation.
    """
    
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        """
        Initialize the PPO agent.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            device (str): Device to run computations on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # Initialize networks
        self.policy_network = PPONetwork(state_dim, action_dim).to(device)
        self.old_policy_network = PPONetwork(state_dim, action_dim).to(device)
        self.old_policy_network.load_state_dict(self.policy_network.state_dict())
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.policy_network.parameters(), 
            lr=TRAINING_PARAMS['learning_rate']
        )
        
        # PPO parameters
        self.clip_ratio = PPO_PARAMS['clip_ratio']
        self.value_loss_coef = PPO_PARAMS['value_loss_coef']
        self.entropy_coef = PPO_PARAMS['entropy_coef']
        self.max_grad_norm = PPO_PARAMS['max_grad_norm']
        self.num_epochs = PPO_PARAMS['num_epochs']
        self.gamma = TRAINING_PARAMS['discount_factor']
        self.gae_lambda = PPO_PARAMS['gae_lambda']
        
        # Memory
        self.memory = PPOMemory()
        
        # Training state
        self.training_step = 0
        self.episode_count = 0
        
    def select_action(self, state: np.ndarray, training: bool = True) -> Tuple[int, float, float]:
        """
        Select action using policy network.
        
        Args:
            state (np.ndarray): Current state
            training (bool): Whether in training mode
            
        Returns:
            tuple: (sensor_index, value, log_prob) for single satellite environment
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_logits, value = self.policy_network(state_tensor)
            
            if training:
                # Sample action from policy
                action_probs = F.softmax(action_logits, dim=-1)
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
            else:
                # Greedy action
                action = action_logits.argmax(dim=-1)
                log_prob = torch.zeros(1)
                
            return action.item(), value.item(), log_prob.item()
            
    def store_experience(self, state: np.ndarray, action: int, 
                        reward: float, value: float, log_prob: float, done: bool):
        """
        Store experience in memory.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken (sensor_index)
            reward (float): Reward received
            value (float): State value
            log_prob (float): Log probability of action
            done (bool): Whether episode is done
        """
        self.memory.add(state, action, reward, value, log_prob, done)
        
    def train(self) -> Optional[float]:
        """
        Train the agent using PPO.
        
        Returns:
            float: Loss value if training occurred, None otherwise
        """
        if len(self.memory) < 32:  # Minimum batch size
            return None
            
        # Convert memory to tensors
        states = torch.FloatTensor(np.array(self.memory.states)).to(self.device)
        actions = torch.LongTensor(self.memory.actions).to(self.device)
        rewards = torch.FloatTensor(self.memory.rewards).to(self.device)
        values = torch.FloatTensor(self.memory.values).to(self.device)
        old_log_probs = torch.FloatTensor(self.memory.log_probs).to(self.device)
        dones = torch.BoolTensor(self.memory.dones).to(self.device)
        
        # Calculate advantages using GAE
        advantages = self._compute_gae(rewards, values, dones)
        returns = advantages + values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Multiple epochs of training
        total_loss = 0
        for epoch in range(self.num_epochs):
            # Get current policy outputs
            action_logits, current_values = self.policy_network(states)
            action_probs = F.softmax(action_logits, dim=-1)
            action_dist = torch.distributions.Categorical(action_probs)
            current_log_probs = action_dist.log_prob(actions)
            
            # Calculate ratio
            ratio = torch.exp(current_log_probs - old_log_probs)
            
            # Calculate surrogate losses
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            
            # Policy loss
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = F.mse_loss(current_values.squeeze(), returns)
            
            # Entropy loss (for exploration)
            entropy_loss = -action_dist.entropy().mean()
            
            # Total loss
            loss = (policy_loss + 
                   self.value_loss_coef * value_loss + 
                   self.entropy_coef * entropy_loss)
            
            # Update network
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            
        # Update old policy network
        self.old_policy_network.load_state_dict(self.policy_network.state_dict())
        
        # Clear memory
        self.memory.clear()
        
        self.training_step += 1
        
        return total_loss / self.num_epochs
        
    def _compute_gae(self, rewards: torch.Tensor, values: torch.Tensor, 
                    dones: torch.Tensor) -> torch.Tensor:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            rewards (torch.Tensor): Rewards
            values (torch.Tensor): State values
            dones (torch.Tensor): Done flags
            
        Returns:
            torch.Tensor: Advantages
        """
        advantages = torch.zeros_like(rewards)
        last_advantage = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
                
            delta = rewards[t] + self.gamma * next_value * (~dones[t]).float() - values[t]
            advantages[t] = delta + self.gamma * self.gae_lambda * last_advantage * (~dones[t]).float()
            last_advantage = advantages[t]
            
        return advantages
        
    def save_model(self, filepath: str):
        """Save the trained model."""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'old_policy_network_state_dict': self.old_policy_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_step': self.training_step,
            'episode_count': self.episode_count
        }, filepath)
        
    def load_model(self, filepath: str):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.old_policy_network.load_state_dict(checkpoint['old_policy_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']
        
    def get_training_info(self) -> dict:
        """Get training information."""
        return {
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'memory_size': len(self.memory),
            'algorithm': 'PPO'
        }


class PPOTrainer:
    """
    Trainer class for PPO agent.
    """
    
    def __init__(self, agent: PPOAgent, env, device: str = 'cpu'):
        """
        Initialize the PPO trainer.
        
        Args:
            agent (PPOAgent): PPO agent to train
            env: Enhanced single satellite environment to train in
            device (str): Device to run computations on
        """
        self.agent = agent
        self.env = env
        self.device = device
        
    def train_episode(self) -> dict:
        """
        Train for one episode.
        
        Returns:
            dict: Episode statistics
        """
        state = self.env.reset()
        episode_reward = 0
        episode_steps = 0
        episode_losses = []
        
        done = False
        while not done:
            # Select action
            action, value, log_prob = self.agent.select_action(state, training=True)
            
            # Take action in environment
            next_state, reward, done, info = self.env.step(action)
            
            # Store experience
            self.agent.store_experience(state, action, reward, value, log_prob, done)
            
            # Train agent (PPO trains after collecting full trajectory)
            if done:
                loss = self.agent.train()
                if loss is not None:
                    episode_losses.append(loss)
                
            # Update state and metrics
            state = next_state
            episode_reward += reward
            episode_steps += 1
            
        # Get episode metrics
        episode_metrics = self.env.get_metrics()
        episode_metrics.update({
            'episode_reward': episode_reward,
            'episode_steps': episode_steps,
            'average_loss': np.mean(episode_losses) if episode_losses else 0.0,
            'algorithm': 'PPO'
        })
        
        self.agent.episode_count += 1
        
        return episode_metrics
        
    def evaluate_episode(self) -> dict:
        """
        Evaluate the agent for one episode without training.
        
        Returns:
            dict: Episode statistics
        """
        state = self.env.reset()
        episode_reward = 0
        episode_steps = 0
        
        done = False
        while not done:
            # Select action (no exploration during evaluation)
            action, _, _ = self.agent.select_action(state, training=False)
            
            # Take action in environment
            next_state, reward, done, info = self.env.step(action)
            
            # Update state and metrics
            state = next_state
            episode_reward += reward
            episode_steps += 1
            
        # Get episode metrics
        episode_metrics = self.env.get_metrics()
        episode_metrics.update({
            'episode_reward': episode_reward,
            'episode_steps': episode_steps,
            'algorithm': 'PPO'
        })
        
        return episode_metrics

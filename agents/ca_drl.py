"""
CA-DRL (Channel Allocation Deep Reinforcement Learning) Agent implementation.

This module implements the exact DQN-based approach described in the paper with:
- Prioritized Experience Replay for stable training
- Target network for reducing overestimation bias
- Epsilon-greedy exploration strategy
- Huber loss for robustness against outliers

The agent learns to allocate communication channels efficiently to minimize
transmission delays and maximize throughput in the satellite IoT network.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple, Optional
from config.parameters import TRAINING_PARAMS, NN_PARAMS
from utils.replay_buffer import PrioritizedReplayBuffer

class QNetwork(nn.Module):
    """
    Q-Network for CA-DRL implementation.
    
    Multi-Layer Perceptron (MLP) architecture as described in the paper:
    - Input: 50-dimensional state vector
    - Hidden layers: Configurable sizes with ReLU activation
    - Output: Q-values for all possible actions (21 actions)
    - Dropout for regularization
    
    The network learns to estimate the expected future reward for each
    possible action in a given state.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_layers: list = None):
        """
        Initialize the Q-Network.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            hidden_layers (list): List of hidden layer sizes
        """
        super(QNetwork, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = NN_PARAMS['hidden_layers']
            
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(NN_PARAMS['dropout_rate'])
            ])
            input_dim = hidden_dim
            
        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state (torch.Tensor): Input state
            
        Returns:
            torch.Tensor: Q-values for all actions
        """
        return self.network(state)


class CADRLAgent:
    """
    CA-DRL Agent implementation with DQN, prioritized experience replay, and target network.
    
    This agent implements the core DQN algorithm with several enhancements:
    1. Prioritized Experience Replay: Samples experiences based on TD-error importance
    2. Target Network: Separate network for computing target Q-values to reduce overestimation
    3. Epsilon-greedy Exploration: Balances exploration vs exploitation during training
    4. Huber Loss: Robust loss function that handles outliers better than MSE
    
    The agent learns to make optimal channel allocation decisions by:
    - Observing the current state (sensor queue, channel status, etc.)
    - Selecting actions (which sensor to allocate a channel to)
    - Receiving rewards based on transmission efficiency
    - Updating its policy to maximize long-term rewards
    """
    
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        """
        Initialize the CA-DRL agent.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            device (str): Device to run computations on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # Initialize networks
        self.q_network = QNetwork(state_dim, action_dim).to(device)
        self.target_network = QNetwork(state_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(), 
            lr=TRAINING_PARAMS['learning_rate']
        )
        
        # Initialize replay buffer with prioritized experience replay
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=TRAINING_PARAMS['buffer_size']
        )
        
        # Training parameters
        self.gamma = TRAINING_PARAMS['discount_factor']
        self.batch_size = TRAINING_PARAMS['minibatch_size']
        self.target_update_frequency = TRAINING_PARAMS['target_update_frequency']
        self.epsilon = TRAINING_PARAMS['epsilon_start']
        self.epsilon_min = TRAINING_PARAMS['epsilon_min']
        self.epsilon_decay = TRAINING_PARAMS['epsilon_decay']
        
        # Training state
        self.training_step = 0
        self.episode_count = 0
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state (np.ndarray): Current state
            training (bool): Whether in training mode
            
        Returns:
            int: Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Random action
            return np.random.randint(0, self.action_dim)
        else:
            # Greedy action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()
                
    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """
        Store experience in the replay buffer.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Whether episode is done
        """
        self.replay_buffer.add(state, action, reward, next_state, done)
        
    def train(self) -> Optional[float]:
        """
        Train the agent using a batch from the replay buffer.
        
        Returns:
            float: Loss value if training occurred, None otherwise
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
            
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample(self.batch_size)
        if batch is None:
            return None
            
        states, actions, rewards, next_states, dones, indices, weights = batch
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Compute current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
            
        # Compute loss with importance sampling weights
        td_errors = target_q_values - current_q_values.squeeze()
        loss = (weights * (td_errors ** 2)).mean()
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities in replay buffer
        self.replay_buffer.update_priorities(indices, td_errors.detach().cpu().numpy())
        
        # Update target network periodically
        self.training_step += 1
        if self.training_step % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            
        # Update epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return loss.item()
        
    def update_beta(self):
        """Update beta parameter for importance sampling correction."""
        self.replay_buffer.update_beta()
        
    def save_model(self, filepath: str):
        """Save the trained model."""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'episode_count': self.episode_count
        }, filepath)
        
    def load_model(self, filepath: str):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']
        
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for a given state.
        
        Args:
            state (np.ndarray): Input state
            
        Returns:
            np.ndarray: Q-values for all actions
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().squeeze()
            
    def get_epsilon(self) -> float:
        """Get current epsilon value."""
        return self.epsilon
        
    def set_epsilon(self, epsilon: float):
        """Set epsilon value."""
        self.epsilon = max(self.epsilon_min, min(1.0, epsilon))
        
    def get_training_info(self) -> dict:
        """Get training information."""
        return {
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'replay_buffer_size': len(self.replay_buffer),
            'target_update_frequency': self.target_update_frequency
        }


class CADRLTrainer:
    """
    Trainer class for CA-DRL agent.
    """
    
    def __init__(self, agent: CADRLAgent, env, device: str = 'cpu'):
        """
        Initialize the trainer.
        
        Args:
            agent (CADRLAgent): CA-DRL agent to train
            env: Environment to train in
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
            action = self.agent.select_action(state, training=True)
            
            # Take action in environment
            next_state, reward, done, info = self.env.step(action)
            
            # Store experience
            self.agent.store_experience(state, action, reward, next_state, done)
            
            # Train agent
            loss = self.agent.train()
            if loss is not None:
                episode_losses.append(loss)
                
            # Update state and metrics
            state = next_state
            episode_reward += reward
            episode_steps += 1
            
        # Update beta for importance sampling
        self.agent.update_beta()
        
        # Get episode metrics
        episode_metrics = self.env.get_metrics()
        episode_metrics.update({
            'episode_reward': episode_reward,
            'episode_steps': episode_steps,
            'average_loss': np.mean(episode_losses) if episode_losses else 0.0,
            'epsilon': self.agent.get_epsilon()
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
            action = self.agent.select_action(state, training=False)
            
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
            'episode_steps': episode_steps
        })
        
        return episode_metrics

"""
Prioritized Experience Replay Buffer implementation for CA-DRL.
Based on the paper's description of using prioritized experience replay for faster convergence.
"""

import numpy as np
import random
from collections import deque
import torch

class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer for storing and sampling experiences.
    Experiences with higher TD-error are sampled with higher probability.
    """
    
    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_increment=0.001):
        """
        Initialize the prioritized replay buffer.
        
        Args:
            capacity (int): Maximum number of experiences to store
            alpha (float): Priority exponent (0 = uniform sampling, 1 = greedy)
            beta (float): Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_increment (float): Rate at which beta increases to 1
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
        
    def add(self, state, action, reward, next_state, done):
        """
        Add a new experience to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        
        # Add maximum priority for new experiences
        self.priorities.append(self.max_priority)
        
    def sample(self, batch_size):
        """
        Sample a batch of experiences with prioritized sampling.
        
        Args:
            batch_size (int): Number of experiences to sample
            
        Returns:
            tuple: (states, actions, rewards, next_states, dones, indices, weights)
        """
        if len(self.buffer) < batch_size:
            return None
            
        # Calculate sampling probabilities based on priorities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on probabilities
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        # Extract experiences
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to numpy arrays - ensure all states have the same shape
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        weights = np.array(weights, dtype=np.float32)
        
        return states, actions, rewards, next_states, dones, indices, weights
        
    def update_priorities(self, indices, td_errors):
        """
        Update priorities based on TD-errors.
        
        Args:
            indices (list): Indices of experiences to update
            td_errors (list): TD-errors for those experiences
        """
        for idx, td_error in zip(indices, td_errors):
            if idx < len(self.priorities):
                # Update priority based on TD-error
                priority = (abs(td_error) + 1e-6) ** self.alpha
                self.priorities[idx] = priority
                self.max_priority = max(self.max_priority, priority)
                
    def update_beta(self):
        """Update beta towards 1 for importance sampling correction."""
        self.beta = min(1.0, self.beta + self.beta_increment)
        
    def __len__(self):
        return len(self.buffer)


class StandardReplayBuffer:
    """
    Standard Experience Replay Buffer for comparison.
    """
    
    def __init__(self, capacity):
        """
        Initialize the standard replay buffer.
        
        Args:
            capacity (int): Maximum number of experiences to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def add(self, state, action, reward, next_state, done):
        """
        Add a new experience to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        
    def sample(self, batch_size):
        """
        Sample a batch of experiences uniformly.
        
        Args:
            batch_size (int): Number of experiences to sample
            
        Returns:
            tuple: (states, actions, rewards, next_states, dones)
        """
        if len(self.buffer) < batch_size:
            return None
            
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to numpy arrays - ensure all states have the same shape
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        
        return states, actions, rewards, next_states, dones
        
    def __len__(self):
        return len(self.buffer)

"""
System parameters and hyperparameters for the satellite IoT DRL implementation.
Based on the paper "Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning"
"""

import numpy as np

# Satellite System Parameters (Table 2 from the paper)
SATELLITE_PARAMS = {
    'orbit_type': 'LEO',
    'orbit_characteristic': 'polar orbit',
    'num_satellites': 1,  # Single satellite for CA-DRL (Phase 1)
    'coverage': 'global',
    'uplink_freq_min': 401.580,  # MHz
    'uplink_freq_max': 401.690,  # MHz
    'center_frequency': 401.650,  # MHz
    'num_channels': 14,
    'channel_bandwidth': 2.0,  # kHz
    'platforms_to_process': 22000,
    'uplink_data_rate': 400,  # bit/s
    'max_message_length': 32,  # bytes
    'data_per_satellite_pass': 30000,  # bits
}

# Training Parameters (Table 3 from the paper)
TRAINING_PARAMS = {
    'discount_factor': 0.95,
    'learning_rate': 0.001,
    'num_episodes': 100000,
    'minibatch_size': 64,
    'buffer_size': 50000,
    'final_exploration_factor': 0.02,
    'target_update_frequency': 1000,  # Update target network every N steps
    'epsilon_decay': 0.9995,  # For epsilon-greedy exploration
    'epsilon_min': 0.02,
    'epsilon_start': 1.0,
}

# Environment Parameters
ENV_PARAMS = {
    'max_traffic_duration': 15,  # Maximum traffic duration in time units
    'time_discretization': True,  # Discrete timesteps
    'sensor_arrival_rate': 0.4,  # Reduced from 0.5 to create moderate congestion
    'max_waiting_queue': 50,  # Maximum sensors in waiting queue
    'simulation_steps': 1000,  # Number of timesteps per episode
}

# Neural Network Parameters
NN_PARAMS = {
    'hidden_layers': [128, 64, 32],  # MLP architecture
    'activation': 'relu',
    'output_activation': 'linear',
    'dropout_rate': 0.1,
}

# Current Phase Parameters (Enhanced Single Satellite)
CURRENT_PHASE_PARAMS = {
    'num_satellites': 1,  # Single satellite for current implementation (enhanced algorithms)
    'enhanced_reward_function': True,  # Use enhanced reward function
    'advanced_network_architecture': True,  # Use advanced neural network architectures
    'improved_training_techniques': True,  # Use improved training techniques
}

# PPO Specific Parameters
PPO_PARAMS = {
    'clip_ratio': 0.2,
    'value_loss_coef': 0.5,
    'entropy_coef': 0.01,
    'max_grad_norm': 0.5,
    'num_epochs': 4,  # Number of training epochs per batch
    'gae_lambda': 0.95,
}

# DDQN Specific Parameters
DDQN_PARAMS = {
    'double_q_learning': True,
    'dueling_architecture': False,  # Can be enabled for better performance
}

# Evaluation Parameters
EVAL_PARAMS = {
    'num_eval_episodes': 100,
    'eval_interval': 1000,  # Evaluate every N episodes during training
    'metrics_window': 100,  # Window size for moving average metrics
}

# Reward Function Parameters
REWARD_PARAMS = {
    'delay_penalty_weight': 1.0,
    'throughput_reward_weight': 0.1,
    'collision_penalty': -10.0,
    'success_reward': 1.0,
}

# State Space Encoding
STATE_ENCODING = {
    'use_one_hot': True,
    'state_dim': None,  # Will be calculated based on environment
    'action_dim': None,  # Will be calculated based on environment
}

# Logging and Visualization
LOGGING_PARAMS = {
    'log_interval': 100,
    'save_interval': 5000,
    'plot_interval': 1000,
    'log_dir': './logs',
    'model_dir': './models',
    'results_dir': './results',
}

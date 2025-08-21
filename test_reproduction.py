"""
Test script to verify the reproduction implementation works correctly.
"""

import numpy as np
import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from environment.satellite_env import SatelliteEnvironment
from agents.ca_drl import CADRLAgent, CADRLTrainer
from baselines.fcfs import FCFSBaseline
from baselines.random_access import RandomAccessBaseline
from utils.metrics import PerformanceMetrics

def test_environment():
    """Test the satellite environment."""
    print("Testing Satellite Environment...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=50, simulation_steps=100)
    
    # Test reset
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"State dimension: {env.state_dim}")
    print(f"Action dimension: {env.action_dim}")
    
    # Test a few steps
    for step in range(10):
        action = np.random.randint(0, env.action_dim)
        next_state, reward, done, info = env.step(action)
        print(f"Step {step}: Action={action}, Reward={reward:.2f}, Done={done}")
        
        if done:
            break
            
    print("Environment test passed!\n")

def test_ca_drl_agent():
    """Test the CA-DRL agent."""
    print("Testing CA-DRL Agent...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=50, simulation_steps=100)
    agent = CADRLAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    
    # Test action selection
    state = env.reset()
    action = agent.select_action(state, training=True)
    print(f"Selected action: {action}")
    
    # Test experience storage
    next_state, reward, done, info = env.step(action)
    agent.store_experience(state, action, reward, next_state, done)
    print(f"Stored experience, buffer size: {len(agent.replay_buffer)}")
    
    # Test training (after storing more experiences)
    for _ in range(100):
        state = env.reset()
        action = agent.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)
        agent.store_experience(state, action, reward, next_state, done)
        
    loss = agent.train()
    print(f"Training loss: {loss}")
    
    print("CA-DRL Agent test passed!\n")

def test_baselines():
    """Test the baseline algorithms."""
    print("Testing Baseline Algorithms...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=50, simulation_steps=100)
    
    # Test FCFS
    fcfs_trainer = FCFSBaseline(env)
    fcfs_metrics = fcfs_trainer.run_episode()
    print(f"FCFS episode reward: {fcfs_metrics['episode_reward']:.2f}")
    
    # Test Random Access
    random_access_trainer = RandomAccessBaseline(env)
    random_access_metrics = random_access_trainer.run_episode()
    print(f"Random Access episode reward: {random_access_metrics['episode_reward']:.2f}")
    
    print("Baseline algorithms test passed!\n")

def test_metrics():
    """Test the metrics calculation."""
    print("Testing Metrics Calculation...")
    
    metrics = PerformanceMetrics()
    
    # Test metric updates
    metrics.update_episode_metrics(episode_reward=-50.0, episode_delay=2.5, episode_throughput=100.0)
    metrics.update_episode_metrics(episode_reward=-45.0, episode_delay=2.0, episode_throughput=120.0)
    
    print(f"Average delay: {metrics.get_average_delay():.2f}")
    print(f"Average reward: {metrics.get_average_reward():.2f}")
    print(f"Average throughput: {metrics.get_average_throughput():.2f}")
    
    print("Metrics test passed!\n")

def test_full_training_episode():
    """Test a full training episode."""
    print("Testing Full Training Episode...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=50, simulation_steps=100)
    agent = CADRLAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    trainer = CADRLTrainer(agent, env, device='cpu')
    
    # Run one training episode
    metrics = trainer.train_episode()
    
    print(f"Training episode completed:")
    print(f"  Episode reward: {metrics['episode_reward']:.2f}")
    print(f"  Episode steps: {metrics['episode_steps']}")
    print(f"  Average delay: {metrics['average_delay']:.3f}")
    print(f"  Throughput: {metrics['throughput']:.2f}")
    
    print("Full training episode test passed!\n")

def main():
    """Run all tests."""
    print("="*60)
    print("TESTING SATELLITE IOT DRL IMPLEMENTATION")
    print("="*60)
    
    try:
        test_environment()
        test_ca_drl_agent()
        test_baselines()
        test_metrics()
        test_full_training_episode()
        
        print("="*60)
        print("ALL TESTS PASSED! ✅")
        print("="*60)
        print("\nThe Phase 1 implementation is working correctly.")
        print("You can now run the full experiment with:")
        print("python main.py --phase 1")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

"""
Test script to verify the current implementation works correctly.
"""

import numpy as np
import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from environment.satellite_env import SatelliteEnvironment
from agents.ddqn_agent import DDQNAgent, DDQNTrainer
from agents.ppo_agent import PPOAgent, PPOTrainer

def test_enhanced_satellite_environment():
    """Test the enhanced single satellite environment."""
    print("Testing Enhanced Single Satellite Environment...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=100, simulation_steps=100)
    
    # Test reset
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"State dimension: {env.state_dim}")
    print(f"Action dimension: {env.action_dim}")
    print(f"Number of satellites: 1 (single satellite environment)")
    
    # Test a few steps
    for step in range(10):
        action = np.random.randint(0, 21)  # sensor_index for single satellite
        next_state, reward, done, info = env.step(action)
        print(f"Step {step}: Action={action}, Reward={reward:.2f}, Done={done}")
        
        if done:
            break
            
    print("Enhanced single satellite environment test passed!\n")

def test_ddqn_agent():
    """Test the DDQN agent."""
    print("Testing DDQN Agent...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=100, simulation_steps=100)
    agent = DDQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    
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
    
    print("DDQN Agent test passed!\n")

def test_ppo_agent():
    """Test the PPO agent."""
    print("Testing PPO Agent...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=100, simulation_steps=100)
    agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    
    # Test action selection
    state = env.reset()
    action, value, log_prob = agent.select_action(state, training=True)
    print(f"Selected action: {action}, Value: {value:.3f}, Log prob: {log_prob:.3f}")
    
    # Test experience storage
    next_state, reward, done, info = env.step(action)
    agent.store_experience(state, action, reward, value, log_prob, done)
    print(f"Stored experience, memory size: {len(agent.memory)}")
    
    # Test training (after collecting more experiences)
    for _ in range(50):
        state = env.reset()
        action, value, log_prob = agent.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)
        agent.store_experience(state, action, reward, value, log_prob, done)
        
    loss = agent.train()
    print(f"Training loss: {loss}")
    
    print("PPO Agent test passed!\n")

def test_full_training_episodes():
    """Test full training episodes for both agents."""
    print("Testing Full Training Episodes...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=100, simulation_steps=100)
    
    # Test DDQN training episode
    print("Testing DDQN training episode...")
    ddqn_agent = DDQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    ddqn_trainer = DDQNTrainer(ddqn_agent, env, device='cpu')
    
    ddqn_metrics = ddqn_trainer.train_episode()
    print(f"DDQN episode completed:")
    print(f"  Episode reward: {ddqn_metrics['episode_reward']:.2f}")
    print(f"  Episode steps: {ddqn_metrics['episode_steps']}")
    print(f"  Average delay: {ddqn_metrics['average_delay']:.3f}")
    print(f"  Throughput: {ddqn_metrics['throughput']:.2f}")
    
    # Test PPO training episode
    print("\nTesting PPO training episode...")
    ppo_agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    ppo_trainer = PPOTrainer(ppo_agent, env, device='cpu')
    
    ppo_metrics = ppo_trainer.train_episode()
    print(f"PPO episode completed:")
    print(f"  Episode reward: {ppo_metrics['episode_reward']:.2f}")
    print(f"  Episode steps: {ppo_metrics['episode_steps']}")
    print(f"  Average delay: {ppo_metrics['average_delay']:.3f}")
    print(f"  Throughput: {ppo_metrics['throughput']:.2f}")
    
    print("Full training episodes test passed!\n")

def test_evaluation_episodes():
    """Test evaluation episodes for both agents."""
    print("Testing Evaluation Episodes...")
    
    env = SatelliteEnvironment(num_channels=14, max_sensors=100, simulation_steps=100)
    
    # Test DDQN evaluation episode
    print("Testing DDQN evaluation episode...")
    ddqn_agent = DDQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    ddqn_trainer = DDQNTrainer(ddqn_agent, env, device='cpu')
    
    ddqn_metrics = ddqn_trainer.evaluate_episode()
    print(f"DDQN evaluation episode completed:")
    print(f"  Episode reward: {ddqn_metrics['episode_reward']:.2f}")
    print(f"  Episode steps: {ddqn_metrics['episode_steps']}")
    print(f"  Average delay: {ddqn_metrics['average_delay']:.2f}")
    print(f"  Throughput: {ddqn_metrics['throughput']:.2f}")
    
    # Test PPO evaluation episode
    print("\nTesting PPO evaluation episode...")
    ppo_agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device='cpu')
    ppo_trainer = PPOTrainer(ppo_agent, env, device='cpu')
    
    ppo_metrics = ppo_trainer.evaluate_episode()
    print(f"PPO evaluation episode completed:")
    print(f"  Episode reward: {ppo_metrics['episode_reward']:.2f}")
    print(f"  Episode steps: {ppo_metrics['episode_steps']}")
    print(f"  Average delay: {ppo_metrics['average_delay']:.2f}")
    print(f"  Throughput: {ppo_metrics['throughput']:.2f}")
    
    print("Evaluation episodes test passed!\n")

def main():
    """Run all current tests."""
    print("="*60)
    print("TESTING CURRENT: ENHANCED SINGLE SATELLITE DDQN/PPO IMPLEMENTATION")
    print("="*60)
    
    try:
        test_enhanced_satellite_environment()
        test_ddqn_agent()
        test_ppo_agent()
        test_full_training_episodes()
        test_evaluation_episodes()
        
        print("="*60)
        print("ALL CURRENT TESTS PASSED! ✅")
        print("="*60)
        print("\nThe current implementation is working correctly.")
        print("You can now run the full current experiment with:")
        print("python main.py --phase current --agent ddqn")
        print("python main.py --phase current --agent ppo")
        print("python main.py --phase current --agent both")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

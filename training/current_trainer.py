"""
Current Trainer for enhanced single satellite DDQN and PPO implementation.
Implements training and evaluation for the enhanced single satellite environment.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import json
from typing import Dict, List, Tuple
from tqdm import tqdm
import time

from config.parameters import TRAINING_PARAMS, EVAL_PARAMS, LOGGING_PARAMS
from environment.satellite_env import SatelliteEnvironment
from agents.ddqn_agent import DDQNAgent, DDQNTrainer
from agents.ppo_agent import PPOAgent, PPOTrainer
from agents.ca_drl import CADRLAgent, CADRLTrainer
from utils.metrics import PerformanceMetrics, compare_algorithms, plot_algorithm_comparison

class CurrentTrainer:
    """
    Current trainer for enhanced single satellite DDQN and PPO implementation.
    """
    
    def __init__(self, device: str = 'cpu', save_dir: str = './results/current'):
        """
        Initialize the Phase 2 trainer.
        
        Args:
            device (str): Device to run computations on
            save_dir (str): Directory to save results
        """
        self.device = device
        self.save_dir = save_dir
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'plots'), exist_ok=True)
        
        # Initialize single satellite environment (enhanced algorithms)
        self.env = SatelliteEnvironment()
        
        # Initialize agents
        self.ddqn_agent = DDQNAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            device=device
        )
        
        self.ppo_agent = PPOAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            device=device
        )
        
        # Initialize trainers
        self.ddqn_trainer = DDQNTrainer(self.ddqn_agent, self.env, device)
        self.ppo_trainer = PPOTrainer(self.ppo_agent, self.env, device)
        
        # Initialize metrics tracker
        self.metrics = PerformanceMetrics()
        
        # Training state
        self.training_results = {
            'ddqn': {'episodes': [], 'rewards': [], 'delays': [], 'throughputs': []},
            'ppo': {'episodes': [], 'rewards': [], 'delays': [], 'throughputs': []}
        }
        
    def train_ddqn(self, num_episodes: int = None) -> Dict:
        """
        Train the DDQN agent.
        
        Args:
            num_episodes (int): Number of episodes to train
            
        Returns:
            dict: Training results
        """
        if num_episodes is None:
            num_episodes = TRAINING_PARAMS['num_episodes']
            
        print(f"Training DDQN for {num_episodes} episodes...")
        
        # Training loop
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        episode_losses = []
        
        # Progress bar
        pbar = tqdm(range(num_episodes), desc="Training DDQN")
        
        for episode in pbar:
            # Train one episode
            metrics = self.ddqn_trainer.train_episode()
            
            # Store metrics
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
            # Update progress bar
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_delay = np.mean(episode_delays[-100:])
                epsilon = self.ddqn_agent.get_epsilon()
                pbar.set_postfix({
                    'Avg Reward': f'{avg_reward:.2f}',
                    'Avg Delay': f'{avg_delay:.2f}',
                    'Epsilon': f'{epsilon:.3f}'
                })
                
            # Save model periodically
            if episode % LOGGING_PARAMS['save_interval'] == 0 and episode > 0:
                model_path = os.path.join(self.save_dir, 'models', f'ddqn_episode_{episode}.pth')
                self.ddqn_agent.save_model(model_path)
                
            # Evaluate periodically
            if episode % EVAL_PARAMS['eval_interval'] == 0 and episode > 0:
                eval_metrics = self.evaluate_ddqn(num_episodes=10)
                print(f"\nEpisode {episode} - Eval Reward: {eval_metrics['average_reward']:.2f}, "
                      f"Eval Delay: {eval_metrics['average_delay']:.2f}")
                
        # Save final model
        final_model_path = os.path.join(self.save_dir, 'models', 'ddqn_final.pth')
        self.ddqn_agent.save_model(final_model_path)
        
        # Compile results
        results = {
            'algorithm': 'DDQN',
            'num_episodes': num_episodes,
            'episode_rewards': episode_rewards,
            'episode_delays': episode_delays,
            'episode_throughputs': episode_throughputs,
            'final_epsilon': self.ddqn_agent.get_epsilon(),
            'training_time': time.time()
        }
        
        # Save training results
        results_path = os.path.join(self.save_dir, 'ddqn_training_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results
        
    def train_ppo(self, num_episodes: int = None) -> Dict:
        """
        Train the PPO agent.
        
        Args:
            num_episodes (int): Number of episodes to train
            
        Returns:
            dict: Training results
        """
        if num_episodes is None:
            num_episodes = TRAINING_PARAMS['num_episodes']
            
        print(f"Training PPO for {num_episodes} episodes...")
        
        # Training loop
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        episode_losses = []
        
        # Progress bar
        pbar = tqdm(range(num_episodes), desc="Training PPO")
        
        for episode in pbar:
            # Train one episode
            metrics = self.ppo_trainer.train_episode()
            
            # Store metrics
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
            # Update progress bar
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_delay = np.mean(episode_delays[-100:])
                pbar.set_postfix({
                    'Avg Reward': f'{avg_reward:.2f}',
                    'Avg Delay': f'{avg_delay:.2f}'
                })
                
            # Save model periodically
            if episode % LOGGING_PARAMS['save_interval'] == 0 and episode > 0:
                model_path = os.path.join(self.save_dir, 'models', f'ppo_episode_{episode}.pth')
                self.ppo_agent.save_model(model_path)
                
            # Evaluate periodically
            if episode % EVAL_PARAMS['eval_interval'] == 0 and episode > 0:
                eval_metrics = self.evaluate_ppo(num_episodes=10)
                print(f"\nEpisode {episode} - Eval Reward: {eval_metrics['average_reward']:.2f}, "
                      f"Eval Delay: {eval_metrics['average_delay']:.2f}")
                
        # Save final model
        final_model_path = os.path.join(self.save_dir, 'models', 'ppo_final.pth')
        self.ppo_agent.save_model(final_model_path)
        
        # Compile results
        results = {
            'algorithm': 'PPO',
            'num_episodes': num_episodes,
            'episode_rewards': episode_rewards,
            'episode_delays': episode_delays,
            'episode_throughputs': episode_throughputs,
            'training_time': time.time()
        }
        
        # Save training results
        results_path = os.path.join(self.save_dir, 'ppo_training_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results
        
    def evaluate_ddqn(self, num_episodes: int = None) -> Dict:
        """
        Evaluate the trained DDQN agent.
        
        Args:
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results
        """
        if num_episodes is None:
            num_episodes = EVAL_PARAMS['num_eval_episodes']
            
        print(f"Evaluating DDQN for {num_episodes} episodes...")
        
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        
        for episode in tqdm(range(num_episodes), desc="Evaluating DDQN"):
            metrics = self.ddqn_trainer.evaluate_episode()
            
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
        # Compile results
        results = {
            'algorithm': 'DDQN',
            'num_episodes': num_episodes,
            'average_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'average_delay': np.mean(episode_delays),
            'std_delay': np.std(episode_delays),
            'average_throughput': np.mean(episode_throughputs),
            'std_throughput': np.std(episode_throughputs),
            'episode_rewards': episode_rewards,
            'episode_delays': episode_delays,
            'episode_throughputs': episode_throughputs
        }
        
        return results
        
    def evaluate_ppo(self, num_episodes: int = None) -> Dict:
        """
        Evaluate the trained PPO agent.
        
        Args:
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results
        """
        if num_episodes is None:
            num_episodes = EVAL_PARAMS['num_eval_episodes']
            
        print(f"Evaluating PPO for {num_episodes} episodes...")
        
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        
        for episode in tqdm(range(num_episodes), desc="Evaluating PPO"):
            metrics = self.ppo_trainer.evaluate_episode()
            
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
        # Compile results
        results = {
            'algorithm': 'PPO',
            'num_episodes': num_episodes,
            'average_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'average_delay': np.mean(episode_delays),
            'std_delay': np.std(episode_delays),
            'average_throughput': np.mean(episode_throughputs),
            'std_throughput': np.std(episode_throughputs),
            'episode_rewards': episode_rewards,
            'episode_delays': episode_delays,
            'episode_throughputs': episode_throughputs
        }
        
        return results
        
    def compare_algorithms(self, ddqn_results: Dict, ppo_results: Dict) -> Dict:
        """
        Compare DDQN and PPO algorithms.
        
        Args:
            ddqn_results (dict): DDQN evaluation results
            ppo_results (dict): PPO evaluation results
            
        Returns:
            dict: Comparison results
        """
        # Combine results
        all_results = {
            'DDQN': ddqn_results,
            'PPO': ppo_results
        }
        
        # Generate comparison
        comparison = compare_algorithms(all_results)
        
        # Print comparison results
        print("\n" + "="*60)
        print("PHASE 2 ALGORITHM COMPARISON RESULTS")
        print("="*60)
        
        for algorithm, metrics in comparison.items():
            print(f"\n{algorithm} Performance:")
            print(f"  Average Delay: {metrics['average_delay']:.3f}")
            print(f"  Average Reward: {metrics['average_reward']:.3f}")
            print(f"  Average Throughput: {metrics['average_throughput']:.3f}")
                
        # Save comparison results
        comparison_path = os.path.join(self.save_dir, 'algorithm_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
            
        return comparison
        
    def plot_results(self, ddqn_results: Dict, ppo_results: Dict):
        """
        Generate and save essential plots for all results.
        
        Args:
            ddqn_results (dict): DDQN evaluation results
            ppo_results (dict): PPO evaluation results
        """
        # Create plots directory
        plots_dir = os.path.join(self.save_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)
        
        # Import plotting functions
        from utils.metrics import plot_algorithm_comparison, plot_training_curves
        
        # 1. Performance comparison plot
        all_results = {
            'DDQN': ddqn_results,
            'PPO': ppo_results
        }
        
        comparison_plot_path = os.path.join(plots_dir, 'performance_comparison.png')
        plot_algorithm_comparison(all_results, comparison_plot_path)
        
        # 2. Training curves plot
        if 'episode_rewards' in ddqn_results or 'episode_rewards' in ppo_results:
            training_data = {}
            if 'episode_rewards' in ddqn_results:
                training_data['DDQN'] = {
                    'rewards': ddqn_results['episode_rewards'],
                    'delays': ddqn_results['episode_delays'],
                    'throughput': ddqn_results['episode_throughputs']
                }
            if 'episode_rewards' in ppo_results:
                training_data['PPO'] = {
                    'rewards': ppo_results['episode_rewards'],
                    'delays': ppo_results['episode_delays'],
                    'throughput': ppo_results['episode_throughputs']
                }
            
            training_plot_path = os.path.join(plots_dir, 'training_curves.png')
            plot_training_curves(training_data, training_plot_path)
        
    def run_full_experiment(self, agent_type: str = 'ddqn', train_episodes: int = None, 
                           eval_episodes: int = None) -> Dict:
        """
        Run the complete Phase 2 experiment.
        
        Args:
            agent_type (str): Type of agent ('ddqn', 'ppo', or 'both')
            train_episodes (int): Number of training episodes
            eval_episodes (int): Number of evaluation episodes
            
        Returns:
            dict: Complete experiment results
        """
        # Experiment header is already printed in main.py
        
        results = {}
        
        if agent_type in ['ddqn', 'both']:
            # Train DDQN
            print("\n1. Training DDQN agent...")
            ddqn_training = self.train_ddqn(train_episodes)
            
            # Evaluate DDQN
            print("\n2. Evaluating DDQN agent...")
            ddqn_eval = self.evaluate_ddqn(eval_episodes)
            
            results['ddqn_training'] = ddqn_training
            results['ddqn_evaluation'] = ddqn_eval
            
        if agent_type in ['ppo', 'both']:
            # Train PPO
            print("\n3. Training PPO agent...")
            ppo_training = self.train_ppo(train_episodes)
            
            # Evaluate PPO
            print("\n4. Evaluating PPO agent...")
            ppo_eval = self.evaluate_ppo(eval_episodes)
            
            results['ppo_training'] = ppo_training
            results['ppo_evaluation'] = ppo_eval
            
        if agent_type == 'both':
            # Compare algorithms
            print("\n5. Comparing algorithms...")
            comparison = self.compare_algorithms(ddqn_eval, ppo_eval)
            
            # Generate plots
            print("\n6. Generating plots...")
            self.plot_results(ddqn_eval, ppo_eval)
            
            # Create clean summary
            print("\n7. Creating clean summary...")
            clean_summary = self.create_clean_summary(ddqn_eval, ppo_eval)
            
            results['algorithm_comparison'] = comparison
            results['clean_summary'] = clean_summary
        
        # Compile final results
        final_results = {
            **results,
            'experiment_config': {
                'agent_type': agent_type,
                'train_episodes': train_episodes or TRAINING_PARAMS['num_episodes'],
                'eval_episodes': eval_episodes or EVAL_PARAMS['num_eval_episodes'],
                'device': self.device
            }
        }
        
        # Save final results
        final_results_path = os.path.join(self.save_dir, 'current_final_results.json')
        with open(final_results_path, 'w') as f:
            json.dump(final_results, f, indent=2)
            
        print(f"\nExperiment completed! Results saved to {self.save_dir}")
        
        return final_results
        
    def create_clean_summary(self, ddqn_results: Dict, ppo_results: Dict) -> Dict:
        """
        Create a clean summary of results with key metrics only.
        
        Args:
            ddqn_results (dict): DDQN evaluation results
            ppo_results (dict): PPO evaluation results
            
        Returns:
            dict: Clean summary with key metrics
        """
        summary = {
            'experiment_type': 'Enhanced Single Satellite DDQN vs PPO',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': {
                'DDQN': {
                    'average_transmission_delay': ddqn_results.get('average_delay', 0.0),
                    'average_reward': ddqn_results.get('average_reward', 0.0),
                    'average_throughput': ddqn_results.get('average_throughput', 0.0)
                },
                'PPO': {
                    'average_transmission_delay': ppo_results.get('average_delay', 0.0),
                    'average_reward': ppo_results.get('average_reward', 0.0),
                    'average_throughput': ppo_results.get('average_throughput', 0.0)
                }
            },
            'performance_comparison': {
                'best_delay': 'DDQN' if ddqn_results.get('average_delay', float('inf')) < ppo_results.get('average_delay', float('inf')) else 'PPO',
                'best_reward': 'DDQN' if ddqn_results.get('average_reward', float('-inf')) > ppo_results.get('average_reward', float('-inf')) else 'PPO',
                'best_throughput': 'DDQN' if ddqn_results.get('average_throughput', 0) > ppo_results.get('average_throughput', 0) else 'PPO'
            }
        }
        
        # Save clean summary
        summary_path = os.path.join(self.save_dir, 'clean_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        return summary

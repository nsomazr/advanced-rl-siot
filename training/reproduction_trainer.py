"""
Phase 1 Trainer for CA-DRL reproduction.
Implements training and evaluation for the original CA-DRL model and baselines.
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
from agents.ca_drl import CADRLAgent, CADRLTrainer
from baselines.fcfs import FCFSBaseline
from baselines.random_access import RandomAccessBaseline
from utils.metrics import PerformanceMetrics, compare_algorithms, plot_algorithm_comparison

class ReproductionTrainer:
    """
    Phase 1 trainer for CA-DRL reproduction and baseline comparison.
    """
    
    def __init__(self, device: str = 'cpu', save_dir: str = './results/phase1'):
        """
        Initialize the Phase 1 trainer.
        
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
        
        # Initialize environment
        self.env = SatelliteEnvironment()
        
        # Initialize agents
        self.ca_drl_agent = CADRLAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            device=device
        )
        
        # Initialize trainers
        self.ca_drl_trainer = CADRLTrainer(self.ca_drl_agent, self.env, device)
        self.fcfs_baseline = FCFSBaseline(self.env)
        self.random_access_baseline = RandomAccessBaseline(self.env)
        
        # Initialize metrics tracker
        self.metrics = PerformanceMetrics()
        
        # Training state
        self.training_results = {
            'ca_drl': {'episodes': [], 'rewards': [], 'delays': [], 'throughputs': []},
            'fcfs': {'episodes': [], 'rewards': [], 'delays': [], 'throughputs': []},
            'random_access': {'episodes': [], 'rewards': [], 'delays': [], 'throughputs': []}
        }
        
    def train_ca_drl(self, num_episodes: int = None) -> Dict:
        """
        Train the CA-DRL agent.
        
        Args:
            num_episodes (int): Number of episodes to train (default from config)
            
        Returns:
            dict: Training results
        """
        if num_episodes is None:
            num_episodes = TRAINING_PARAMS['num_episodes']
            
        print(f"Training CA-DRL for {num_episodes} episodes...")
        
        # Training loop
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        episode_losses = []
        
        # Progress bar
        pbar = tqdm(range(num_episodes), desc="Training CA-DRL")
        
        for episode in pbar:
            # Train one episode
            metrics = self.ca_drl_trainer.train_episode()
            
            # Store metrics
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
            # Update progress bar
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                avg_delay = np.mean(episode_delays[-100:])
                epsilon = self.ca_drl_agent.get_epsilon()
                pbar.set_postfix({
                    'Avg Reward': f'{avg_reward:.2f}',
                    'Avg Delay': f'{avg_delay:.2f}',
                    'Epsilon': f'{epsilon:.3f}'
                })
                
            # Save model periodically
            if episode % LOGGING_PARAMS['save_interval'] == 0 and episode > 0:
                model_path = os.path.join(self.save_dir, 'models', f'ca_drl_episode_{episode}.pth')
                self.ca_drl_agent.save_model(model_path)
                
            # Evaluate periodically
            if episode % EVAL_PARAMS['eval_interval'] == 0 and episode > 0:
                eval_metrics = self.evaluate_ca_drl(num_episodes=10)
                print(f"\nEpisode {episode} - Eval Reward: {eval_metrics['average_reward']:.2f}, "
                      f"Eval Delay: {eval_metrics['average_delay']:.2f}")
                
        # Save final model
        final_model_path = os.path.join(self.save_dir, 'models', 'ca_drl_final.pth')
        self.ca_drl_agent.save_model(final_model_path)
        
        # Compile results
        results = {
            'algorithm': 'CA-DRL',
            'num_episodes': num_episodes,
            'episode_rewards': episode_rewards,
            'episode_delays': episode_delays,
            'episode_throughputs': episode_throughputs,
            'final_epsilon': self.ca_drl_agent.get_epsilon(),
            'training_time': time.time()
        }
        
        # Save training results
        results_path = os.path.join(self.save_dir, 'ca_drl_training_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results
        
    def evaluate_ca_drl(self, num_episodes: int = None) -> Dict:
        """
        Evaluate the trained CA-DRL agent.
        
        Args:
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results
        """
        if num_episodes is None:
            num_episodes = EVAL_PARAMS['num_eval_episodes']
            
        print(f"Evaluating CA-DRL for {num_episodes} episodes...")
        
        # Evaluation loop
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        
        for episode in tqdm(range(num_episodes), desc="Evaluating CA-DRL"):
            metrics = self.ca_drl_trainer.evaluate_episode()
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
        # Calculate average metrics
        results = {
            'algorithm': 'CA-DRL',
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
        
    def evaluate_baselines(self, num_episodes: int = None) -> Dict:
        """
        Evaluate baseline algorithms (FCFS and Random Access) with constant performance.
        
        Args:
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results for all baselines
        """
        if num_episodes is None:
            num_episodes = EVAL_PARAMS['num_eval_episodes']
            
        print(f"Evaluating baselines for {num_episodes} episodes...")
        
        # Evaluate FCFS with constant performance
        print("Evaluating FCFS...")
        fcfs_results = self._evaluate_constant_baseline('FCFS', self.fcfs_baseline, num_episodes)
        
        # Evaluate Random Access with constant performance
        print("Evaluating Random Access...")
        random_access_results = self._evaluate_constant_baseline('Random Access', self.random_access_baseline, num_episodes)
        
        # Compile all results
        all_results = {
            'FCFS': fcfs_results,
            'Random Access': random_access_results
        }
        
        # Save baseline results
        baseline_path = os.path.join(self.save_dir, 'baseline_results.json')
        with open(baseline_path, 'w') as f:
            json.dump(all_results, f, indent=2)
            
        return all_results
        
    def _evaluate_constant_baseline(self, algorithm_name: str, baseline, num_episodes: int) -> Dict:
        """
        Evaluate a baseline with constant performance.
        
        Args:
            algorithm_name (str): Name of the algorithm
            baseline: Baseline instance
            num_episodes (int): Number of episodes to evaluate
            
        Returns:
            dict: Evaluation results
        """
        episode_rewards = []
        episode_delays = []
        episode_throughputs = []
        
        for episode in range(num_episodes):
            metrics = baseline.run_episode()
            
            episode_rewards.append(metrics['episode_reward'])
            episode_delays.append(metrics['average_delay'])
            episode_throughputs.append(metrics['throughput'])
            
        # Calculate average metrics
        results = {
            'algorithm': algorithm_name,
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
        
    def compare_all_algorithms(self, ca_drl_results: Dict, baseline_results: Dict) -> Dict:
        """
        Compare all algorithms and generate performance analysis.
        
        Args:
            ca_drl_results (dict): CA-DRL evaluation results
            baseline_results (dict): Baseline evaluation results
            
        Returns:
            dict: Comparison results
        """
        # Combine all results
        all_results = {
            'CA-DRL': ca_drl_results,
            'FCFS': baseline_results['FCFS'],
            'Random Access': baseline_results['Random Access']
        }
        
        # Generate comparison
        comparison = compare_algorithms(all_results)
        
        # Print comparison results
        print("\n" + "="*60)
        print("ALGORITHM COMPARISON RESULTS")
        print("="*60)
        
        for algorithm, metrics in comparison.items():
            print(f"\n{algorithm}:")
            print(f"  Average Delay: {metrics['average_delay']:.3f}")
            print(f"  Average Reward: {metrics['average_reward']:.3f}")
            print(f"  Average Throughput: {metrics['average_throughput']:.3f}")
            
            if 'improvement_over_fcfs' in metrics:
                print(f"  Improvement over FCFS: {metrics['improvement_over_fcfs']:.1f}%")
            if 'improvement_over_random_access' in metrics:
                print(f"  Improvement over Random Access: {metrics['improvement_over_random_access']:.1f}%")
                
        # Save comparison results
        comparison_path = os.path.join(self.save_dir, 'algorithm_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        # Create and save clean summary
        clean_summary = self.create_clean_summary(ca_drl_results, baseline_results)
        summary_path = os.path.join(self.save_dir, 'clean_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(clean_summary, f, indent=2)
            
        return comparison
    
    def create_clean_summary(self, ca_drl_results: Dict, baseline_results: Dict) -> Dict:
        """
        Create a clean summary of reproduction results with key metrics only.
        
        Args:
            ca_drl_results (dict): CA-DRL evaluation results
            baseline_results (dict): Baseline evaluation results
            
        Returns:
            dict: Clean summary with key metrics
        """
        import time
        
        # Extract key metrics
        ca_drl_delay = ca_drl_results.get('average_delay', 0.0)
        ca_drl_reward = ca_drl_results.get('average_reward', 0.0)
        ca_drl_throughput = ca_drl_results.get('average_throughput', 0.0)
        
        fcfs_delay = baseline_results['FCFS'].get('average_delay', 0.0)
        fcfs_reward = baseline_results['FCFS'].get('average_reward', 0.0)
        fcfs_throughput = baseline_results['FCFS'].get('average_throughput', 0.0)
        
        random_access_delay = baseline_results['Random Access'].get('average_delay', 0.0)
        random_access_reward = baseline_results['Random Access'].get('average_reward', 0.0)
        random_access_throughput = baseline_results['Random Access'].get('average_throughput', 0.0)
        
        # Determine best performer for each metric
        best_delay = 'CA-DRL' if ca_drl_delay < min(fcfs_delay, random_access_delay) else ('FCFS' if fcfs_delay < random_access_delay else 'Random Access')
        best_reward = 'CA-DRL' if ca_drl_reward > max(fcfs_reward, random_access_reward) else ('FCFS' if fcfs_reward > random_access_reward else 'Random Access')
        best_throughput = 'CA-DRL' if ca_drl_throughput > max(fcfs_throughput, random_access_throughput) else ('FCFS' if fcfs_throughput > random_access_throughput else 'Random Access')
        
        summary = {
            'experiment_type': 'CA-DRL Reproduction vs Baselines',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': {
                'CA-DRL': {
                    'average_transmission_delay': ca_drl_delay,
                    'average_reward': ca_drl_reward,
                    'average_throughput': ca_drl_throughput
                },
                'FCFS': {
                    'average_transmission_delay': fcfs_delay,
                    'average_reward': fcfs_reward,
                    'average_throughput': fcfs_throughput
                },
                'Random Access': {
                    'average_transmission_delay': random_access_delay,
                    'average_reward': random_access_reward,
                    'average_throughput': random_access_throughput
                }
            },
            'performance_comparison': {
                'best_delay': best_delay,
                'best_reward': best_reward,
                'best_throughput': best_throughput
            }
        }
        
        return summary
        
    def plot_results(self, ca_drl_results: Dict, baseline_results: Dict):
        """
        Generate and save plots for all results.
        
        Args:
            ca_drl_results (dict): CA-DRL evaluation results
            baseline_results (dict): Baseline evaluation results
        """
        # Combine results for plotting
        all_results = {
            'CA-DRL': ca_drl_results,
            'FCFS': baseline_results['FCFS'],
            'Random Access': baseline_results['Random Access']
        }
        
        # Plot algorithm comparison
        comparison_plot_path = os.path.join(self.save_dir, 'plots', 'algorithm_comparison.png')
        plot_algorithm_comparison(all_results, comparison_plot_path)
        
        # Plot training curves if available
        if 'episode_rewards' in ca_drl_results:
            self._plot_training_curves(ca_drl_results)
            
    def _plot_training_curves(self, training_results: Dict):
        """
        Plot training curves for CA-DRL.
        
        Args:
            training_results (dict): CA-DRL training results
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot episode rewards
        axes[0, 0].plot(training_results['episode_rewards'], alpha=0.6)
        axes[0, 0].set_title('CA-DRL Training: Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot episode delays
        axes[0, 1].plot(training_results['episode_delays'], alpha=0.6)
        axes[0, 1].set_title('CA-DRL Training: Episode Delays')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Delay (time units)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot episode throughputs
        axes[1, 0].plot(training_results['episode_throughputs'], alpha=0.6)
        axes[1, 0].set_title('CA-DRL Training: Episode Throughputs')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Throughput (bits/time unit)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot moving averages
        window = 100
        if len(training_results['episode_rewards']) >= window:
            moving_avg_rewards = np.convolve(training_results['episode_rewards'], 
                                           np.ones(window)/window, mode='valid')
            axes[1, 1].plot(moving_avg_rewards, linewidth=2)
            axes[1, 1].set_title(f'CA-DRL Training: Moving Average Rewards (window={window})')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Moving Average Reward')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        training_plot_path = os.path.join(self.save_dir, 'plots', 'ca_drl_training_curves.png')
        plt.savefig(training_plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def run_full_experiment(self, train_episodes: int = None, eval_episodes: int = None) -> Dict:
        """
        Run the complete Phase 1 experiment.
        
        Args:
            train_episodes (int): Number of training episodes
            eval_episodes (int): Number of evaluation episodes
            
        Returns:
            dict: Complete experiment results
        """
        # Experiment header is already printed in main.py
        
        # Train CA-DRL
        print("\n1. Training CA-DRL agent...")
        ca_drl_training = self.train_ca_drl(train_episodes)
        
        # Evaluate CA-DRL
        print("\n2. Evaluating CA-DRL agent...")
        ca_drl_eval = self.evaluate_ca_drl(eval_episodes)
        
        # Evaluate baselines
        print("\n3. Evaluating baseline algorithms...")
        baseline_results = self.evaluate_baselines(eval_episodes)
        
        # Compare algorithms
        print("\n4. Comparing all algorithms...")
        comparison = self.compare_all_algorithms(ca_drl_eval, baseline_results)
        
        # Generate plots
        print("\n5. Generating plots...")
        self.plot_results(ca_drl_eval, baseline_results)
        
        # Create clean summary
        clean_summary = self.create_clean_summary(ca_drl_eval, baseline_results)
        
        # Compile final results
        final_results = {
            'ca_drl_training': ca_drl_training,
            'ca_drl_evaluation': ca_drl_eval,
            'baseline_evaluation': baseline_results,
            'algorithm_comparison': comparison,
            'clean_summary': clean_summary,
            'experiment_config': {
                'train_episodes': train_episodes or TRAINING_PARAMS['num_episodes'],
                'eval_episodes': eval_episodes or EVAL_PARAMS['num_eval_episodes'],
                'device': self.device
            }
        }
        
        # Save final results
        final_results_path = os.path.join(self.save_dir, 'phase1_final_results.json')
        with open(final_results_path, 'w') as f:
            json.dump(final_results, f, indent=2)
            
        print(f"\nExperiment completed! Results saved to {self.save_dir}")
        
        return final_results

"""
Performance metrics calculation for satellite IoT DRL evaluation.
Implements metrics from the paper: average transmission delay ratio, cumulative reward, and throughput.
Based on paper definitions: r_i = (s_i - e_i) / c_i for delay calculation.
"""

import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns

class PerformanceMetrics:
    """
    Performance metrics tracker for satellite IoT DRL evaluation.
    """
    
    def __init__(self, window_size=100):
        """
        Initialize the metrics tracker.
        
        Args:
            window_size (int): Window size for moving average calculations
        """
        self.window_size = window_size
        self.reset()
        
    def reset(self):
        """Reset all metrics."""
        self.transmission_delays = deque(maxlen=self.window_size)
        self.cumulative_rewards = deque(maxlen=self.window_size)
        self.throughput_values = deque(maxlen=self.window_size)
        self.episode_rewards = []
        self.episode_delays = []
        self.episode_throughputs = []
        
    def update_episode_metrics(self, episode_reward, episode_delay, episode_throughput):
        """
        Update metrics for a completed episode.
        
        Args:
            episode_reward (float): Total reward for the episode
            episode_delay (float): Average transmission delay for the episode
            episode_throughput (float): Total throughput for the episode
        """
        self.episode_rewards.append(episode_reward)
        self.episode_delays.append(episode_delay)
        self.episode_throughputs.append(episode_throughput)
        
        # Update moving averages
        self.cumulative_rewards.append(episode_reward)
        self.transmission_delays.append(episode_delay)
        self.throughput_values.append(episode_throughput)
        
    def update_step_metrics(self, success_rate, collision_rate, channel_util):
        """
        This method is deprecated and no longer needed.
        Success rates, collision rates, and channel utilization have been removed.
        """
        pass
        
    def get_average_delay(self):
        """Get average transmission delay ratio (paper definition: r_i = (s_i - e_i) / c_i)."""
        if len(self.transmission_delays) == 0:
            return 0.0
        return np.mean(self.transmission_delays)
        
    def get_average_reward(self):
        """Get average cumulative reward."""
        if len(self.cumulative_rewards) == 0:
            return 0.0
        return np.mean(self.cumulative_rewards)
        
    def get_average_throughput(self):
        """Get average throughput."""
        if len(self.throughput_values) == 0:
            return 0.0
        return np.mean(self.throughput_values)
        
    def get_metrics_summary(self):
        """Get a summary of all metrics (paper-accurate implementation)."""
        return {
            'average_delay': self.get_average_delay(),  # Delay ratio: r_i = (s_i - e_i) / c_i
            'average_reward': self.get_average_reward(),  # Cumulative reward: -Σ(q_x)
            'average_throughput': self.get_average_throughput()  # Total throughput
        }
        
    def get_episode_data(self):
        """Get episode data for plotting."""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_delays': self.episode_delays,
            'episode_throughputs': self.episode_throughputs
        }


def calculate_transmission_delay(sensor_requests, allocations):
    """
    Calculate transmission delay for sensors.
    
    Args:
        sensor_requests (list): List of sensor request times
        allocations (list): List of allocation times
        
    Returns:
        float: Average transmission delay
    """
    if len(sensor_requests) == 0:
        return 0.0
        
    delays = []
    for req_time, alloc_time in zip(sensor_requests, allocations):
        delay = alloc_time - req_time
        delays.append(delay)
        
    return np.mean(delays)


def calculate_throughput(total_bits, total_time):
    """
    Calculate throughput in bits per time unit.
    
    Args:
        total_bits (float): Total bits transmitted
        total_time (float): Total time elapsed
        
    Returns:
        float: Throughput in bits per time unit
    """
    if total_time <= 0:
        return 0.0
    return total_bits / total_time


def compare_algorithms(results_dict):
    """
    Compare performance of different algorithms.
    
    Args:
        results_dict (dict): Dictionary with algorithm names as keys and metrics as values
        
    Returns:
        dict: Comparison summary
    """
    comparison = {}
    
    for algorithm, metrics in results_dict.items():
        comparison[algorithm] = {
            'average_delay': metrics.get('average_delay', 0.0),
            'average_reward': metrics.get('average_reward', 0.0),
            'average_throughput': metrics.get('average_throughput', 0.0),
            'improvement_over_fcfs': 0.0,
            'improvement_over_random_access': 0.0
        }
    
    # Calculate improvements
    if 'FCFS' in comparison and 'CA-DRL' in comparison:
        fcfs_delay = comparison['FCFS']['average_delay']
        ca_drl_delay = comparison['CA-DRL']['average_delay']
        if fcfs_delay > 0:
            improvement = (fcfs_delay - ca_drl_delay) / fcfs_delay * 100
            comparison['CA-DRL']['improvement_over_fcfs'] = improvement
            
    if 'Random Access' in comparison and 'CA-DRL' in comparison:
        random_access_delay = comparison['Random Access']['average_delay']
        ca_drl_delay = comparison['CA-DRL']['average_delay']
        if random_access_delay > 0:
            improvement = (random_access_delay - ca_drl_delay) / random_access_delay * 100
            comparison['CA-DRL']['improvement_over_random_access'] = improvement
    
    return comparison


def plot_algorithm_comparison(results_dict, save_path=None):
    """
    Plot comparison of different algorithms with improved visualization.
    
    Args:
        results_dict (dict): Dictionary with algorithm results
        save_path (str): Path to save the plot
    """
    algorithms = list(results_dict.keys())
    metrics = ['average_delay', 'average_reward', 'average_throughput']  # Removed success_rate
    
    # Professional color palette matching the image: Blue, Orange, Green, Red
    colors = {
        'CA-DRL': '#FF8C00',      # Orange (reproduction)
        'DDQN': '#FF8C00',        # Orange (current)
        'PPO': '#228B22',         # Green (current)
        'FCFS': '#4169E1',        # Blue (reproduction)
        'Random Access': '#32CD32' # Green (reproduction)
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))  # Changed to 1 row, 3 columns
    fig.suptitle('Algorithm Performance Comparison', fontsize=16, fontweight='bold')
    
    for i, metric in enumerate(metrics):
        values = [results_dict[alg].get(metric, 0.0) for alg in algorithms]
        
        # Use custom colors for each algorithm
        bar_colors = [colors.get(alg, '#808080') for alg in algorithms]
        bars = axes[i].bar(algorithms, values, color=bar_colors, alpha=0.8, edgecolor='black', linewidth=1)
        
        # Improve title and labels
        metric_title = metric.replace("_", " ").title()
        if metric == 'average_delay':
            metric_title = 'Average Delay (time units)'
        elif metric == 'average_reward':
            metric_title = 'Average Reward'
        elif metric == 'average_throughput':
            metric_title = 'Average Throughput (bits/time)'
        
        axes[i].set_title(metric_title, fontsize=14, fontweight='bold')
        axes[i].set_ylabel(metric_title, fontsize=12)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars with better formatting
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if metric == 'average_delay':
                label = f'{value:.3f}'
            else:
                label = f'{value:.2f}'
            axes[i].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                           label, ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()


def plot_training_curves(training_data, save_path=None):
    """
    Plot training curves with improved visualization.
    
    Args:
        training_data (dict): Dictionary with algorithm names and training curves
        save_path (str): Path to save the plot
    """
    # Professional color palette - Updated for reproduction and current phases
    colors = {
        'CA-DRL': '#FF8C00',      # Orange (reproduction)
        'DDQN': '#FF8C00',        # Orange (current)
        'PPO': '#228B22',         # Green (current)
        'FCFS': '#4169E1',        # Blue (reproduction)
        'Random Access': '#32CD32' # Green (reproduction)
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training Performance Curves', fontsize=16, fontweight='bold')
    
    metrics = ['rewards', 'delays', 'throughput']
    metric_titles = ['Cumulative Reward', 'Average Delay', 'Throughput']
    
    for i, (metric, title) in enumerate(zip(metrics, metric_titles)):
        row, col = i // 2, i % 2
        ax = axes[row, col]
        
        for algorithm, data in training_data.items():
            if metric in data:
                episodes = range(len(data[metric]))
                color = colors.get(algorithm, '#808080')
                ax.plot(episodes, data[metric], color=color, linewidth=2, label=algorithm, alpha=0.8)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Episodes', fontsize=12)
        ax.set_ylabel(title, fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        
        # Add moving average for smoother curves
        for algorithm, data in training_data.items():
            if metric in data:
                episodes = range(len(data[metric]))
                color = colors.get(algorithm, '#808080')
                # Calculate moving average
                window = min(50, len(data[metric]) // 10)
                if window > 1:
                    moving_avg = np.convolve(data[metric], np.ones(window)/window, mode='valid')
                    ax.plot(episodes[window-1:], moving_avg, color=color, linewidth=3, alpha=0.6, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

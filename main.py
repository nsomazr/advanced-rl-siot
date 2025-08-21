"""
Main execution script for Satellite IoT DRL implementation.
Orchestrates Phase 1 (CA-DRL reproduction) and Phase 2 (DDQN/PPO enhanced single satellite) experiments.
"""

import argparse
import os
import sys
import torch
import numpy as np
from typing import Dict, Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.reproduction_trainer import ReproductionTrainer
from training.current_trainer import CurrentTrainer
from config.parameters import TRAINING_PARAMS, EVAL_PARAMS

def setup_environment():
    """Setup the execution environment."""
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Check for CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create results directory
    os.makedirs('./results', exist_ok=True)
    
    return device

def run_reproduction_experiment(device: str, train_episodes: Optional[int] = None, 
                         eval_episodes: Optional[int] = None, save_dir: str = './results/reproduction'):
    """
    Run reproduction experiment: CA-DRL reproduction and baseline comparison.
    
    Args:
        device (str): Device to run computations on
        train_episodes (int): Number of training episodes
        eval_episodes (int): Number of evaluation episodes
        save_dir (str): Directory to save results
        
    Returns:
        dict: Experiment results
    """
    print("\n" + "="*80)
    print("REPRODUCTION: CA-DRL EXPERIMENT")
    print("="*80)
    
    # Initialize reproduction trainer
    trainer = ReproductionTrainer(device=device, save_dir=save_dir)
    
    # Run full experiment
    results = trainer.run_full_experiment(
        train_episodes=train_episodes,
        eval_episodes=eval_episodes
    )
    
    return results

def run_current_experiment(device: str, agent_type: str = 'ddqn',
                         train_episodes: Optional[int] = None,
                         eval_episodes: Optional[int] = None, 
                         save_dir: str = './results/current'):
    """
    Run current experiment: Enhanced single satellite DDQN/PPO implementation.
    
    Args:
        device (str): Device to run computations on
        agent_type (str): Type of agent ('ddqn', 'ppo', or 'both')
        train_episodes (int): Number of training episodes
        eval_episodes (int): Number of evaluation episodes
        save_dir (str): Directory to save results
        
    Returns:
        dict: Experiment results
    """
    print("\n" + "="*80)
    print(f"CURRENT: SINGLE SATELLITE {agent_type.upper()} EXPERIMENT")
    print("="*80)
    
    # Initialize current trainer
    trainer = CurrentTrainer(device=device, save_dir=save_dir)
    
    # Run full experiment
    results = trainer.run_full_experiment(
        agent_type=agent_type,
        train_episodes=train_episodes,
        eval_episodes=eval_episodes
    )
    
    return results

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Satellite IoT DRL Implementation')
    
    # Phase selection
    parser.add_argument('--phase', type=str, choices=['reproduce', 'current'], required=True,
                                                          help='Phase to run: reproduce (CA-DRL single satellite) or current (Enhanced single satellite)')
    
    # Agent selection (for Phase 2)
    parser.add_argument('--agent', type=str, choices=['ddqn', 'ppo', 'both'], default='both',
                       help='Agent type for Phase 2 (default: both)')
    
    # Training parameters
    parser.add_argument('--train-episodes', type=int, default=None,
                       help='Number of training episodes (default: from config)')
    parser.add_argument('--eval-episodes', type=int, default=None,
                       help='Number of evaluation episodes (default: from config)')
    
    # Execution flags
    parser.add_argument('--train', action='store_true', default=True,
                       help='Run training (default: True)')
    parser.add_argument('--evaluate', action='store_true', default=True,
                       help='Run evaluation (default: True)')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='Directory to save results')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Setup environment
    device = setup_environment()
    
    # Set default save directory
    if args.save_dir is None:
        args.save_dir = f'./results/{args.phase}'
    
    # Run appropriate phase
    if args.phase == 'reproduce':
        print("Running Phase: CA-DRL Reproduction")
        results = run_reproduction_experiment(
            device=device,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            save_dir=args.save_dir
        )
        
        # Print summary
        if 'algorithm_comparison' in results:
            print("\n" + "="*60)
            print("REPRODUCTION SUMMARY")
            print("="*60)
            comparison = results['algorithm_comparison']
            
            if 'CA-DRL' in comparison:
                ca_drl = comparison['CA-DRL']
                print(f"\nCA-DRL Performance:")
                print(f"  Average Delay: {ca_drl['average_delay']:.3f}")
                print(f"  Average Reward: {ca_drl['average_reward']:.3f}")
                print(f"  Average Throughput: {ca_drl['average_throughput']:.3f}")
            
            # Print clean summary if available
            if 'clean_summary' in results:
                print(f"\nClean Summary saved to: {args.save_dir}/clean_summary.json")
                    
    elif args.phase == 'current':
        print(f"Running Phase: Single Satellite {args.agent.upper()}")
        results = run_current_experiment(
            device=device,
            agent_type=args.agent,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            save_dir=args.save_dir
        )
        
    print(f"\nResults saved to: {args.save_dir}")
    print("Experiment completed successfully!")

if __name__ == "__main__":
    main()

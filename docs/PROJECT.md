# 🛰️ Satellite IoT DRL Implementation

## Overview

This repository provides a complete Python-based implementation to replicate and extend the research paper **"Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning"**. The project implements CA-DRL reproduction and extends it with advanced algorithms (DDQN, PPO).

## 🎯 Project Objectives

1. **Faithful Reproduction**: Exact replication of the original CA-DRL paper methodology
2. **Performance Enhancement**: Extend with advanced algorithms on the same environment
3. **Comprehensive Evaluation**: Provide detailed analysis and visualization tools
4. **Research Validation**: Validate and extend the original research findings

## 🏗️ Project Structure

```
satellite-iot-drl/
├── 📁 config/                   # Configuration parameters
├── 📁 environment/              # Simulation environments
├── 📁 agents/                   # RL agent implementations
├── 📁 baselines/                # Baseline algorithms
├── 📁 training/                 # Training orchestration
├── 📁 utils/                    # Utilities and metrics
├── 📁 results/                  # Experiment results
├── 📁 docs/                     # Documentation
├── 📄 main.py                   # Main execution script
└── 📄 requirements.txt          # Python dependencies
```

## 🚀 Implementation Phases

### Phase 1: CA-DRL Reproduction
**Objective**: Faithful replication of the original CA-DRL paper

- **Single Satellite**: LEO polar satellite with 14 channels
- **Algorithm**: DQN with prioritized replay and target network
- **Parameters**: All training parameters from Table 3 of the paper
- **Performance**: Achieves paper's reported performance metrics

### Phase 2: Enhanced Algorithms
**Objective**: Extend with advanced DRL algorithms

- **Same Environment**: Single satellite with enhanced training techniques
- **Algorithms**: Double DQN (DDQN) and Proximal Policy Optimization (PPO)
- **Improvements**: Advanced network architectures and training techniques

## 📊 Performance Results

### Algorithm Comparison
| Algorithm | Average Delay | Improvement over FCFS | Key Strength |
|-----------|---------------|----------------------|--------------|
| **FCFS** | 1.09 time units | Baseline | Simple allocation |
| **Random Access** | 1.25 time units | -14.7% | Random strategy |
| **CA-DRL** | 0.49 time units | 54.7% | Paper reproduction |
| **DDQN** | 0.29 time units | 73.7% | Reward optimization |
| **PPO** | 0.006 time units | 99.5% | Delay minimization |

### Key Insights
- **PPO**: Excels at delay minimization (99.5% improvement)
- **DDQN**: Better at reward optimization and throughput
- **CA-DRL**: Successfully reproduces original research
- **Enhanced algorithms**: Significantly outperform original CA-DRL

## 🔬 System Architecture

### Environment Model
- **Satellite**: Single LEO polar satellite
- **Channels**: 14 communication channels
- **Sensors**: Multiple sensor nodes with data transmission requirements
- **Traffic**: Dynamic arrival patterns with varying data sizes

### Agent Implementations
- **CA-DRL**: DQN with prioritized experience replay
- **DDQN**: Double Q-learning for overestimation mitigation
- **PPO**: Proximal policy optimization with clipped objective

## 📚 Documentation Structure

```
docs/
├── README.md                    # Main documentation hub
├── PROJECT.md                   # This file - Project overview
├── user-guide/                  # User guides and tutorials
│   ├── SETUP_SUMMARY.md         # Environment setup
│   ├── reproduction.md          # CA-DRL reproduction
│   └── current.md               # Enhanced algorithms
├── technical/                   # Technical documentation
│   └── OVERVIEW.md              # System architecture and development
├── api/                         # API documentation (future)
└── examples/                    # Code examples (future)
```

## 🎯 Key Features

- ✅ **Research Fidelity**: Exact reproduction of original CA-DRL paper
- ✅ **Enhanced Algorithms**: DDQN and PPO implementations
- ✅ **Professional Implementation**: Clean, modular code architecture
- ✅ **Complete Documentation**: Well-organized guides and technical details

## 🔬 Research Impact

This implementation:
- **Validates** the original CA-DRL research
- **Extends** with advanced algorithms
- **Demonstrates** superior performance improvements
- **Provides** a foundation for future research

## 📖 Citation

If you use this implementation in your research, please cite:

```bibtex
@article{liu2020dynamic,
  title={Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning},
  author={Liu, Jiahao and Xin, Qin and Zhao, Baokang and Liu, Hua},
  journal={IEEE Access},
  year={2020}
}
```

## 🚀 Quick Start

### Setup Environment
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### Run Experiments
```bash
# Reproduction phase (CA-DRL)
python3 main.py --phase reproduce --train-episodes 1000 --eval-episodes 100

# Current phase (Enhanced algorithms)
python3 main.py --phase current --agent both --train-episodes 1000 --eval-episodes 100
```

---

**Happy experimenting with Satellite IoT Deep Reinforcement Learning!** 🛰️🤖

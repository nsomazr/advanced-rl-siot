# 📚 Satellite IoT DRL Documentation

Welcome to the comprehensive documentation for the **Satellite IoT Deep Reinforcement Learning** implementation.

## 📖 Documentation Structure

```
docs/
├── README.md                    # This file - Main documentation hub
├── PROJECT.md                   # Project overview and architecture
├── user-guide/                  # User guides and tutorials
│   ├── reproduction.md          # CA-DRL reproduction guide
│   ├── current.md               # Enhanced algorithms guide
│   └── SETUP_SUMMARY.md         # Environment setup guide
├── technical/                   # Technical documentation
│   └── OVERVIEW.md              # System architecture and development
├── api/                         # API documentation (future)
└── examples/                    # Code examples (future)
```

## 🏗️ Documentation Organization

### **User Guides** (`user-guide/`)
- **[Setup Guide](user-guide/SETUP_SUMMARY.md)**: Complete environment setup instructions
- **[Reproduction Guide](user-guide/reproduction.md)**: CA-DRL reproduction implementation
- **[Current Guide](user-guide/current.md)**: Enhanced algorithms (DDQN/PPO) implementation

### **Technical Documentation** (`technical/`)
- **[Technical Overview](technical/OVERVIEW.md)**: System architecture, design patterns, and development guidelines

### **Project Overview**
- **[Project Documentation](PROJECT.md)**: Complete project overview, architecture, and results

## 🎯 Target Audience

### **New Users**
1. **Root README.md**: Quick overview and setup instructions
2. **Documentation Hub**: Comprehensive guides and navigation
3. **Setup Guide**: Step-by-step environment setup

### **Researchers**
1. **Project Overview**: Complete project information and results
2. **Technical Overview**: Implementation details and architecture
3. **Current Implementation**: Enhanced algorithms guide
4. **Performance Results**: Results analysis and comparison

### **Developers**
1. **Technical Overview**: System design and development guidelines
2. **User Guides**: Implementation and usage instructions
3. **Code Examples**: Practical implementation guidance

## 🚀 Quick Start

### 1. **Setup Environment**
```bash
# Create and activate virtual environment
python3 -m venv env
source env/bin/activate  # For bash/zsh
# or source env/bin/activate.fish  # For fish shell
pip install -r requirements.txt
```

### 2. **Run Experiments**

#### Reproduction Phase (CA-DRL)
```bash
python3 main.py --phase reproduce --train-episodes 1000 --eval-episodes 100
```

#### Current Phase (Enhanced Algorithms)
```bash
# DDQN
python3 main.py --phase current --agent ddqn --train-episodes 1000 --eval-episodes 100

# PPO
python3 main.py --phase current --agent ppo --train-episodes 1000 --eval-episodes 100

# Both algorithms
python3 main.py --phase current --agent both --train-episodes 1000 --eval-episodes 100
```

## 🎯 Implementation Phases

### Phase 1: CA-DRL Reproduction
- **Objective**: Reproduce the original CA-DRL paper exactly
- **Environment**: Single LEO satellite with multiple sensor nodes
- **Algorithm**: Deep Q-Network (DQN) with prioritized experience replay
- **Performance**: Achieves paper's reported performance metrics

### Phase 2: Enhanced Single Satellite
- **Objective**: Extend with advanced algorithms on same environment
- **Environment**: Same single satellite with enhanced training techniques
- **Algorithms**: Double DQN (DDQN) and Proximal Policy Optimization (PPO)
- **Performance**: Superior results compared to original CA-DRL

## 🏗️ System Architecture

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

## 📊 Key Features

### ✅ **Research Fidelity**
- Exact reproduction of original CA-DRL paper
- All parameters from Table 2 and Table 3 of the paper
- Baseline comparison with FCFS and Random Access

### ✅ **Enhanced Algorithms**
- DDQN implementation with double Q-learning
- PPO implementation with advanced policy optimization
- Improved training techniques and hyperparameters

### ✅ **Professional Implementation**
- Clean, modular code architecture
- Comprehensive error handling and validation
- Professional visualization and metrics

### ✅ **Complete Documentation**
- Setup and installation guides
- Implementation tutorials
- Technical architecture documentation

## 📖 Research Context

This implementation is based on the research paper:
**"Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning"**

The project provides:
- **Faithful Reproduction**: Exact replication of the original methodology
- **Performance Enhancement**: Advanced algorithms and improved training
- **Comprehensive Analysis**: Detailed performance evaluation and comparison
- **Practical Implementation**: Production-ready code with professional standards

## 🚀 Getting Started

1. **Read the [Setup Guide](user-guide/SETUP_SUMMARY.md)** for environment configuration
2. **Follow the [Reproduction Guide](user-guide/reproduction.md)** to understand the original implementation
3. **Explore the [Current Guide](user-guide/current.md)** for enhanced algorithms
4. **Review the [Project Overview](PROJECT.md)** for complete project understanding
5. **Check the [Technical Overview](technical/OVERVIEW.md)** for development details

## 📞 Support

For questions or issues:
1. Check the relevant documentation sections
2. Review the implementation guides
3. Examine the code examples and architecture

---

**Happy experimenting with Satellite IoT Deep Reinforcement Learning!** 🛰️🤖

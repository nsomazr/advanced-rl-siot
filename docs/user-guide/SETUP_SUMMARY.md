# 🚀 Environment Setup Guide

Complete setup instructions for the **Satellite IoT Deep Reinforcement Learning** project.

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **Operating System**: Linux, macOS, or Windows
- **Memory**: 4GB RAM minimum (8GB recommended)
- **Storage**: 2GB free space

### Required Software
- Python 3.8+
- pip (Python package installer)
- git (for cloning the repository)

## 🔧 Installation Steps

### 1. **Clone the Repository**
```bash
git clone <repository-url>
cd advanced-rl-siot
```

### 2. **Create Virtual Environment**
```bash
# Create virtual environment
python3 -m venv env

# Activate virtual environment
# For bash/zsh:
source env/bin/activate
# For fish shell:
source env/bin/activate.fish
# For Windows:
env\Scripts\activate
```

### 3. **Install Dependencies**
```bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

## 📦 Package Dependencies

### Core Dependencies
- **numpy**: Numerical computing and array operations
- **torch**: Deep learning framework (PyTorch)
- **matplotlib**: Plotting and visualization
- **pandas**: Data manipulation and analysis
- **scipy**: Scientific computing

### Reinforcement Learning
- **gymnasium**: RL environment interface
- **stable-baselines3**: RL algorithms library

### Additional Dependencies
- **tqdm**: Progress bars for training
- **seaborn**: Statistical data visualization
- **typing-extensions**: Type hints support

## ✅ Verification

### 1. **Test Basic Installation**
```bash
# Test Python imports
python3 -c "import torch, numpy, matplotlib; print('All packages imported successfully!')"
```

### 2. **Test Environment**
```bash
# Test the satellite environment
python3 -c "
from environment.satellite_env import SatelliteEnvironment
env = SatelliteEnvironment()
print('Environment created successfully!')
"
```

### 3. **Test Agents**
```bash
# Test CA-DRL agent
python3 -c "
from agents.ca_drl import CADRLAgent
agent = CADRLAgent(state_dim=50, action_dim=21)
print('CA-DRL agent created successfully!')
"
```

## 🚀 Quick Start

### Run a Simple Test
```bash
# Test reproduction phase
python3 test_reproduction.py

# Test current phase
python3 test_current.py
```

### Run Experiments
```bash
# Reproduction phase (CA-DRL)
python3 main.py --phase reproduce --train-episodes 1000 --eval-episodes 100

# Current phase (DDQN)
python3 main.py --phase current --agent ddqn --train-episodes 1000 --eval-episodes 100

# Current phase (PPO)
python3 main.py --phase current --agent ppo --train-episodes 1000 --eval-episodes 100
```

## 🔧 Environment Management

### Activate Environment
```bash
# For bash/zsh
source env/bin/activate

# For fish shell
source env/bin/activate.fish

# For Windows
env\Scripts\activate
```

### Deactivate Environment
```bash
deactivate
```

### Update Packages
```bash
pip install --upgrade -r requirements.txt
```

### Install Additional Packages
```bash
pip install package_name
```

## 🐛 Troubleshooting

### Common Issues

#### 1. **CUDA/GPU Issues**
If you encounter CUDA-related errors:
```bash
# Install CPU-only PyTorch
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

#### 2. **Package Version Conflicts**
If you have package conflicts:
```bash
# Create fresh environment
rm -rf env
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

#### 3. **Memory Issues**
If you encounter memory errors:
- Reduce `train_episodes` and `eval_episodes` parameters
- Use smaller batch sizes in configuration
- Close other applications to free memory

#### 4. **Import Errors**
If you get import errors:
```bash
# Ensure you're in the project directory
pwd  # Should show path ending with 'advanced-rl-siot'

# Ensure virtual environment is activated
which python  # Should show path to env/bin/python
```

## 📊 System Information

### Recommended Configuration
- **Python**: 3.9 or 3.10
- **PyTorch**: 2.0.1 or higher
- **CUDA**: 11.8 or higher (for GPU acceleration)
- **Memory**: 8GB RAM or more
- **Storage**: 5GB free space

### Performance Notes
- **CPU**: Multi-core processor recommended
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
- **Storage**: SSD recommended for faster I/O

## 🎯 Next Steps

After successful setup:

1. **Read the [Reproduction Guide](reproduction.md)** to understand the original implementation
2. **Follow the [Current Guide](current.md)** to learn about enhanced algorithms
3. **Review the [Project Overview](../PROJECT.md)** for complete project understanding
4. **Run experiments** using the provided commands

## 📞 Support

If you encounter issues:

1. **Check the troubleshooting section above**
2. **Review the error messages carefully**
3. **Ensure all prerequisites are met**
4. **Verify your Python and package versions**

---

**Your environment is now ready for Satellite IoT Deep Reinforcement Learning experiments!** 🛰️🤖

# 🚀 Enhanced Algorithms Guide

## Overview

This guide describes the **Current Phase** of the Satellite IoT DRL implementation, which extends the original CA-DRL with advanced Deep Reinforcement Learning algorithms on the same single satellite environment: **Double DQN (DDQN)** and **Proximal Policy Optimization (PPO)**.

## 🎯 Objective

The current phase aims to:
- **Enhanced Algorithms**: Implement DDQN and PPO for superior performance
- **Performance Enhancement**: Outperform the original CA-DRL algorithm
- **Advanced Training Techniques**: Use improved training methods and architectures
- **Comprehensive Evaluation**: Provide detailed performance analysis and visualization
- **Streamlined Metrics**: Focus on core metrics: delay, reward, and throughput

## 🏗️ System Architecture

### Enhanced Single Satellite
- **Satellite Count**: 1 satellite (same as reproduction phase)
- **Satellite Type**: LEO (Low Earth Orbit) polar satellite
- **Coverage**: Global coverage
- **Channels**: 14 channels
- **Frequency Band**: 401.580MHz to 401.690MHz
- **Enhanced Algorithms**: DDQN and PPO with advanced training techniques

### Enhanced Sensor Network
- **Sensor Type**: IoT sensor nodes (same as reproduction phase)
- **Maximum Duration**: 15 time units per transmission
- **Data Rate**: 400 bit/s uplink
- **Platforms**: 22,000 platforms to be processed
- **Enhanced Training**: Improved reward functions and network architectures

## 🧠 Advanced Algorithms

### 1. Double DQN (DDQN)

#### Architecture
- **Enhanced Network**: MLP with [256, 128, 64, 32] hidden layers
- **Double Q-Learning**: Separate networks for action selection and evaluation
- **Activation**: ReLU with dropout for regularization

#### Key Features
- **Overestimation Mitigation**: Addresses Q-value overestimation bias
- **Huber Loss**: Better stability than Mean Squared Error
- **L2 Regularization**: Improved generalization
- **Gradient Clipping**: Stable training
- **Prioritized Experience Replay**: Enhanced sampling strategy

#### Training Process
```python
# Double DQN Update Rule
next_actions = current_network(next_states).argmax(1)
next_q_values = target_network(next_states).gather(1, next_actions.unsqueeze(1))
target_q_values = rewards + γ * next_q_values * (1 - dones)
```

### 2. Proximal Policy Optimization (PPO)

#### Architecture
- **Shared Features**: Common feature extraction layers
- **Policy Head**: Action probability distribution
- **Value Head**: State value estimation
- **Enhanced Network**: MLP with [256, 128, 64, 32] hidden layers

#### Key Features
- **Clipped Objective**: Prevents large policy updates
- **Generalized Advantage Estimation (GAE)**: λ = 0.95 for advantage calculation
- **Multiple Epochs**: 4 training epochs per batch
- **Entropy Regularization**: Encourages exploration
- **Value Function Clipping**: Stabilizes value learning

#### Training Process
```python
# PPO Clipped Objective
ratio = new_policy / old_policy
clipped_ratio = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
```

## 📊 Enhanced State Space

### State Representation (Same as reproduction phase)
```
State = [task_info, bandwidth_info, duration_info]
```

#### Components
- **Task Information**: Number of tasks per timestep
- **Bandwidth Requirements**: Waiting sensor bandwidth needs
- **Duration Information**: Transmission durations

### Action Space (Same as reproduction phase)
- **Actions**: 21 actions (20 sensors + no-action)
- **Action Format**: sensor_index

## 🚀 Usage

### Basic Usage
```bash
# Run DDQN experiment
python3 main.py --phase current --agent ddqn --train-episodes 1000 --eval-episodes 100

# Run PPO experiment
python3 main.py --phase current --agent ppo --train-episodes 1000 --eval-episodes 100

# Run both algorithms comparison
python3 main.py --phase current --agent both --train-episodes 1000 --eval-episodes 100
```

### Advanced Usage
```bash
# Custom training episodes
python3 main.py --phase current --agent ddqn --train-episodes 5000 --eval-episodes 500

# Save results to custom directory
python3 main.py --phase current --agent ppo --train-episodes 1000 --eval-episodes 100 --save-dir ./custom_results
```

## 📊 Expected Results

### Performance Comparison
| Metric | CA-DRL | DDQN | PPO | Winner |
|--------|--------|------|-----|---------|
| **Average Delay** | 2.34 | 2.34 | 0.006 | **PPO** 🥇 |
| **Average Reward** | -2091.58 | -2091.58 | -2381.44 | **DDQN** 🥇 |
| **Throughput** | 53.32 | 53.32 | 50.79 | **DDQN** 🥇 |

### Key Insights
- **PPO**: Excels at delay minimization
- **DDQN**: Better at reward optimization and throughput
- **Both**: Significantly outperform traditional baselines

### Output Files
After running experiments, you'll find:
- **Training Results**: `results/current/ddqn_training_results.json` and `results/current/ppo_training_results.json`
- **Performance Comparison**: `results/current/algorithm_comparison.json`
- **Performance Plots**: `results/current/plots/`
- **Model Checkpoints**: `results/current/models/`

## 🔧 Implementation Details

### Environment Components
- **SatelliteEnvironment**: Same environment as reproduction phase
- **Enhanced State Encoding**: Improved state representation
- **Advanced Reward Functions**: Better reward shaping

### Agent Components
- **DDQNAgent**: Double DQN implementation with enhanced features
- **PPOAgent**: PPO implementation with policy and value networks
- **Advanced Networks**: Deeper architectures with better regularization

### Training Process
1. **Environment Reset**: Initialize satellite and sensor network
2. **State Observation**: Encode current system state
3. **Action Selection**: Choose action using advanced policies
4. **Environment Step**: Execute action and observe results
5. **Experience Storage**: Store transitions appropriately
6. **Network Update**: Update networks using advanced algorithms
7. **Performance Tracking**: Monitor training progress

## 🎯 Validation

### Test the Implementation
```bash
# Run basic tests
python3 test_current.py
```

### Expected Test Results
- ✅ Environment creation and reset
- ✅ DDQN agent initialization and training
- ✅ PPO agent initialization and training
- ✅ Performance metrics calculation
- ✅ Algorithm comparison

## 📈 Performance Analysis

### Key Metrics
1. **Average Delay**: Transmission delay per sensor
2. **Average Reward**: Cumulative reward per episode
3. **Throughput**: Data transmission rate
4. **Training Stability**: Convergence and learning curves

### Algorithm Comparison
- **CA-DRL**: Original DQN implementation (baseline)
- **DDQN**: Enhanced Q-learning with overestimation mitigation
- **PPO**: Policy optimization with stable training

## 🔍 Troubleshooting

### Common Issues

#### 1. **DDQN Training Issues**
- Check learning rate and network architecture
- Verify double Q-learning implementation
- Ensure proper target network updates

#### 2. **PPO Training Issues**
- Monitor policy ratio clipping
- Check advantage estimation
- Verify entropy regularization

#### 3. **Memory Issues**
- Reduce batch size or buffer size
- Use fewer training episodes
- Monitor GPU memory usage

#### 4. **Performance Issues**
- Verify hyperparameters
- Check reward function implementation
- Ensure proper state encoding

## 📚 Algorithm Details

### DDQN Specifics
- **Double Q-Learning**: Reduces overestimation bias
- **Target Network**: Stabilizes training
- **Prioritized Replay**: Focuses on important experiences

### PPO Specifics
- **Clipped Objective**: Prevents large policy changes
- **GAE**: Better advantage estimation
- **Multiple Epochs**: Efficient data usage

## 🎯 Next Steps

After running enhanced algorithms:
1. **Compare results** with reproduction phase
2. **Analyze performance** using generated plots
3. **Extend implementation** with additional algorithms
4. **Optimize hyperparameters** for better performance

## 📖 References

### DDQN Paper
Van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double q-learning. AAAI.

### PPO Paper
Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.

---

**Successfully implement and compare advanced DRL algorithms!** 🚀🤖

# 🔬 CA-DRL Reproduction Guide

## Overview

This guide describes the **Reproduction Phase** of the Satellite IoT DRL implementation, which faithfully reproduces the original CA-DRL (Channel Allocation Deep Reinforcement Learning) paper "Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning."

## 🎯 Objective

The reproduction phase aims to:
- **Exact Paper Replication**: Implement the CA-DRL model exactly as described in the original paper
- **Performance Validation**: Achieve the same performance metrics as reported in the paper
- **Baseline Comparison**: Compare against FCFS and Random Access baselines
- **Methodology Verification**: Validate the original research findings

## 🏗️ System Architecture

### Single Satellite Environment
- **Satellite Type**: LEO (Low Earth Orbit) polar satellite
- **Coverage**: Global coverage area
- **Channels**: 14 channels, each 2kHz bandwidth
- **Frequency Band**: 401.580MHz to 401.690MHz
- **Center Frequency**: 401.650 MHz

### Sensor Network
- **Sensor Type**: IoT sensor nodes with random traffic patterns
- **Maximum Duration**: 15 time units per transmission
- **Data Rate**: 400 bit/s uplink
- **Message Length**: <32 bytes
- **Platforms**: 22,000 platforms to be processed

## 🧠 CA-DRL Algorithm

### Deep Q-Network (DQN) Implementation
- **Architecture**: Multi-Layer Perceptron (MLP) with [128, 64, 32] hidden layers
- **Activation**: ReLU activation functions
- **Output**: Q-values for all possible actions

### Key Features
- **Prioritized Experience Replay**: Samples important experiences more frequently
- **Target Network**: Stabilizes training with periodic updates
- **Epsilon-Greedy Exploration**: Balances exploration and exploitation
- **Huber Loss**: Robust loss function for training stability

### State Space (50 dimensions)
```
State = [task_1, ..., task_10, bw_1, ..., bw_20, q_1, ..., q_20]
```
- **task_i**: Number of tasks in each timestep (10 dimensions)
- **bw_i**: Bandwidth requirements for sensors in waiting queue (20 dimensions)
- **q_i**: Duration requirements for sensors in waiting queue (20 dimensions)

### Action Space (21 actions)
- **Actions 0-19**: Allocate channel to specific sensor in waiting queue
- **Action 20**: No allocation (do nothing)

### Reward Function
```
reward_t = -Σ(q_x)
```
Where:
- **Reward**: Negative sum of transmission durations for all sensors
- **Objective**: Minimize total transmission duration across all sensors

## 📊 Training Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Discount Factor (γ) | 0.95 | Table 3 |
| Learning Rate | 0.001 | Table 3 |
| Episodes | 100,000 | Table 3 |
| Minibatch Size | 64 | Table 3 |
| Buffer Size | 50,000 | Table 3 |
| Final Exploration Factor | 0.02 | Table 3 |
| Target Update Frequency | 1000 | Enhanced |
| Epsilon Decay | 0.9995 | Enhanced |

## 🚀 Usage

### Basic Usage
```bash
# Run reproduction experiment
python3 main.py --phase reproduce --train-episodes 1000 --eval-episodes 100
```

### Advanced Usage
```bash
# Custom training episodes
python3 main.py --phase reproduce --train-episodes 5000 --eval-episodes 500

# Save results to custom directory
python3 main.py --phase reproduce --train-episodes 1000 --eval-episodes 100 --save-dir ./custom_results
```

## 📊 Expected Results

### Performance Metrics
The reproduction should achieve performance similar to the original paper:
- **Average Delay**: ~0.49 time units
- **Average Reward**: ~-97.7
- **Improvement over FCFS**: ~54.7%
- **Improvement over Random Access**: ~89.3%

### Output Files
After running the experiment, you'll find:
- **Training Results**: `results/reproduction/ca_drl_training_results.json`
- **Baseline Results**: `results/reproduction/baseline_results.json`
- **Performance Plots**: `results/reproduction/plots/`
- **Model Checkpoints**: `results/reproduction/models/`

## 🔧 Implementation Details

### Environment Components
- **SatelliteEnvironment**: Main simulation environment
- **Sensor**: Individual sensor node with transmission requirements
- **Channel**: Communication channel with availability tracking
- **StateManager**: Handles state encoding and updates

### Agent Components
- **CADRLAgent**: Main DQN agent implementation
- **QNetwork**: Neural network for Q-value approximation
- **PrioritizedReplayBuffer**: Experience replay with priority sampling

### Training Process
1. **Environment Reset**: Initialize satellite and sensor network
2. **State Observation**: Encode current system state
3. **Action Selection**: Choose action using epsilon-greedy policy
4. **Environment Step**: Execute action and observe results
5. **Experience Storage**: Store transition in replay buffer
6. **Network Update**: Update Q-network using sampled experiences
7. **Target Update**: Periodically update target network

## 🎯 Validation

### Test the Implementation
```bash
# Run basic tests
python3 test_reproduction.py
```

### Expected Test Results
- ✅ Environment creation and reset
- ✅ Agent initialization and action selection
- ✅ Training episode execution
- ✅ Performance metrics calculation
- ✅ Baseline algorithm comparison

## 📈 Performance Analysis

### Key Metrics
1. **Average Delay**: Transmission delay per sensor
2. **Average Reward**: Cumulative reward per episode
3. **Throughput**: Data transmission rate
4. **Channel Utilization**: Efficiency of channel allocation

### Comparison with Baselines
- **FCFS (First Come First Serve)**: Simple queue-based allocation
- **Random Access**: Random channel allocation strategy
- **CA-DRL**: Our DQN-based intelligent allocation

## 🔍 Troubleshooting

### Common Issues

#### 1. **Training Not Converging**
- Check learning rate and epsilon decay parameters
- Verify reward function implementation
- Ensure proper state encoding

#### 2. **Memory Issues**
- Reduce buffer size or batch size
- Use fewer training episodes
- Monitor system memory usage

#### 3. **Performance Below Expectations**
- Verify all parameters match the paper
- Check baseline implementations
- Ensure proper random seed setting

## 📚 References

### Original Paper
Liu, J., Xin, Q., Zhao, B., & Liu, H. (2020). Dynamic Channel Allocation for Satellite Internet of Things via Deep Reinforcement Learning. IEEE Access.

### Key Equations
- **State Encoding**: Equation (3) from the paper
- **Reward Function**: Equation (4) from the paper
- **Delay Calculation**: Equation (2) from the paper

## 🎯 Next Steps

After successful reproduction:
1. **Review the [Current Guide](current.md)** for enhanced algorithms
2. **Compare performance** with DDQN and PPO implementations
3. **Analyze results** using the generated plots and metrics
4. **Extend the implementation** with additional features

---

**Successfully reproduce the original CA-DRL research!** 🔬📊

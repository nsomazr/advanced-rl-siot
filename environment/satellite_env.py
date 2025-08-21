"""
Single Satellite Environment for CA-DRL implementation.
Implements the exact system model described in the paper with one LEO satellite and multiple sensor nodes.

Key Components:
- Sensor nodes with data transmission requirements
- Limited communication channels (14 channels)
- Dynamic channel allocation based on agent decisions
- Reward function based on transmission efficiency and delay minimization
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
from config.parameters import SATELLITE_PARAMS, ENV_PARAMS

class Sensor:
    """
    Represents a sensor node in the satellite IoT network.
    
    Each sensor has:
    - Unique ID and arrival time
    - Data size (bits) to transmit
    - Transmission duration (time units)
    - Current status (waiting/transmitting/completed)
    - Channel allocation and timing information
    """
    
    def __init__(self, sensor_id: int, arrival_time: int, data_size: int, duration: int):
        """
        Initialize a sensor with transmission requirements.
        
        Args:
            sensor_id (int): Unique identifier for the sensor
            arrival_time (int): Time when sensor request arrives
            data_size (int): Size of data to transmit (bits)
            duration (int): Duration of transmission (time units)
        """
        self.sensor_id = sensor_id
        self.arrival_time = arrival_time
        self.data_size = data_size
        self.duration = duration
        self.start_time = None  # When transmission actually starts
        self.end_time = None    # When transmission will complete
        self.allocated_channel = None  # Which channel is allocated
        self.status = 'waiting'  # 'waiting', 'transmitting', 'completed'
        
    def allocate_channel(self, channel_id: int, start_time: int):
        """
        Allocate a channel to this sensor and start transmission.
        
        Args:
            channel_id (int): ID of the allocated channel
            start_time (int): Time when transmission starts
        """
        self.allocated_channel = channel_id
        self.start_time = start_time
        self.end_time = start_time + self.duration
        self.status = 'transmitting'
        
    def update_status(self, current_time: int):
        """
        Update sensor status based on current time.
        Marks sensor as completed when transmission finishes.
        
        Args:
            current_time (int): Current simulation time
        """
        if self.status == 'transmitting' and current_time >= self.end_time:
            self.status = 'completed'
            
    def get_delay_ratio(self) -> float:
        """
        Calculate delay ratio as defined in the paper: r_i = (s_i - e_i) / c_i
        where s_i is start time, e_i is arrival time, c_i is completion time.
        
        Returns:
            float: Delay ratio (0 = no delay, higher = more delay)
        """
        if self.start_time is None:
            return float('inf')  # Sensor hasn't started yet
        return (self.start_time - self.arrival_time) / self.duration


class Channel:
    """
    Represents a communication channel in the satellite system.
    
    Each channel can be occupied by one sensor at a time.
    Channels become available when the current transmission completes.
    """
    
    def __init__(self, channel_id: int):
        """
        Initialize a communication channel.
        
        Args:
            channel_id (int): Unique identifier for the channel
        """
        self.channel_id = channel_id
        self.is_occupied = False
        self.occupied_until = 0  # Time until channel becomes available
        self.current_sensor = None  # Currently transmitting sensor
        
    def is_available(self, current_time: int) -> bool:
        """
        Check if channel is available for new transmission.
        
        Args:
            current_time (int): Current simulation time
            
        Returns:
            bool: True if channel is available, False otherwise
        """
        return not self.is_occupied or current_time >= self.occupied_until
        
    def allocate(self, sensor: Sensor, current_time: int):
        """
        Allocate channel to a sensor and start transmission.
        
        Args:
            sensor (Sensor): Sensor to allocate channel to
            current_time (int): Current simulation time
        """
        self.is_occupied = True
        self.occupied_until = current_time + sensor.duration
        self.current_sensor = sensor
        sensor.allocate_channel(self.channel_id, current_time)
        
    def update(self, current_time: int):
        """
        Update channel status and free it when transmission completes.
        
        Args:
            current_time (int): Current simulation time
        """
        if self.is_occupied and current_time >= self.occupied_until:
            self.is_occupied = False
            self.current_sensor = None


class SatelliteEnvironment:
    """
    Single Satellite Environment for CA-DRL implementation.
    
    This environment simulates a LEO satellite serving multiple IoT sensors
    with limited communication channels. The agent must allocate channels
    efficiently to minimize transmission delays and maximize throughput.
    
    Key Features:
    - 14 communication channels
    - Dynamic sensor arrivals
    - State representation as per paper Equation (3)
    - Reward function based on transmission efficiency
    - Delay calculation using paper's ratio formula
    """
    
    def __init__(self, num_channels: int = None, max_sensors: int = None, 
                 max_traffic_duration: int = None, simulation_steps: int = None):
        """
        Initialize the satellite environment.
        
        Args:
            num_channels (int): Number of available channels (default: from SATELLITE_PARAMS)
            max_sensors (int): Maximum number of sensors in the network (default: from SATELLITE_PARAMS)
            max_traffic_duration (int): Maximum traffic duration (default: from ENV_PARAMS)
            simulation_steps (int): Number of simulation steps per episode (default: from ENV_PARAMS)
        """
        # Environment parameters - use config values if not provided
        self.num_channels = num_channels if num_channels is not None else SATELLITE_PARAMS['num_channels']
        self.max_sensors = max_sensors if max_sensors is not None else SATELLITE_PARAMS['platforms_to_process']
        self.max_traffic_duration = max_traffic_duration if max_traffic_duration is not None else ENV_PARAMS['max_traffic_duration']
        self.simulation_steps = simulation_steps if simulation_steps is not None else ENV_PARAMS['simulation_steps']
        
        # Initialize channels
        self.channels = [Channel(i) for i in range(self.num_channels)]
        
        # Sensor management
        self.sensors = {}  # sensor_id -> Sensor object
        self.sensor_counter = 0
        self.waiting_queue = []  # Queue of sensors waiting for channel allocation
        self.transmitting_sensors = []  # List of sensor IDs currently transmitting
        self.completed_sensors = []  # List of sensor IDs that completed transmission
        
        # Performance tracking
        self.transmission_delays = []  # List of delay ratios for completed transmissions
        self.successful_transmissions = 0
        self.total_transmissions = 0
        self.total_bits_transmitted = 0
        
        # Episode state
        self.current_time = 0
        self.episode_reward = 0
        
        # Calculate state and action dimensions
        self._calculate_dimensions()
        
    def reset(self) -> np.ndarray:
        """
        Reset the environment for a new episode.
        
        Returns:
            np.ndarray: Initial state vector (50-dimensional)
        """
        # Reset episode state
        self.current_time = 0
        self.episode_reward = 0
        
        # Clear all sensors and channels
        self.sensors.clear()
        self.sensor_counter = 0
        self.waiting_queue.clear()
        self.transmitting_sensors.clear()
        self.completed_sensors.clear()
        self.transmission_delays.clear()
        
        # Reset channels
        for channel in self.channels:
            channel.is_occupied = False
            channel.occupied_until = 0
            channel.current_sensor = None
            
        # Reset performance metrics
        self.successful_transmissions = 0
        self.total_transmissions = 0
        self.total_bits_transmitted = 0
        
        # Generate initial sensor requests
        self._generate_sensor_requests()
        
        # Return initial state
        return self._get_state()
        
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take an action in the environment.
        
        The agent selects which sensor from the waiting queue to allocate
        a channel to, or chooses no-action (action = len(waiting_queue)).
        
        Args:
            action (int): Action index (0 to len(waiting_queue))
            
        Returns:
            Tuple[np.ndarray, float, bool, Dict]: (next_state, reward, done, info)
        """
        # Handle action
        if 0 <= action < len(self.waiting_queue):
            # Allocate channel to selected sensor
            sensor_id = self.waiting_queue[action]
            sensor = self.sensors[sensor_id]
            
            # Find available channel
            available_channel = self._find_available_channel()
            
            if available_channel is not None:
                # Allocate channel and start transmission
                available_channel.allocate(sensor, self.current_time)
                self.transmitting_sensors.append(sensor_id)
                self.waiting_queue.pop(action)
                self.successful_transmissions += 1
                self.total_bits_transmitted += sensor.data_size
                
                # Calculate and record delay ratio
                delay_ratio = sensor.get_delay_ratio()
                self.transmission_delays.append(delay_ratio)
            else:
                # No available channel - sensor remains in queue
                pass
        else:
            # No-action taken - still count as transmission attempt
            self.total_transmissions += 1
            
        # Update environment state
        self._update_environment()
        
        # Generate new sensor requests based on arrival rate
        if random.random() < ENV_PARAMS['sensor_arrival_rate']:
            self._generate_sensor_request()
            
        # Calculate reward based on transmission efficiency
        # Use the paper's reward function: reward_t = -Σ(q_x)
        reward = self._calculate_reward()
        self.episode_reward += reward
        
        # Check if episode is done
        done = self.current_time >= self.simulation_steps
        
        # Get next state
        next_state = self._get_state()
        
        # Prepare info dictionary
        info = {
            'current_time': self.current_time,
            'waiting_sensors': len(self.waiting_queue),
            'transmitting_sensors': len(self.transmitting_sensors),
            'completed_sensors': len(self.completed_sensors),
            'successful_transmissions': self.successful_transmissions,
            'total_transmissions': self.total_transmissions,
            'average_delay': np.mean(self.transmission_delays) if self.transmission_delays else 0.0,
            'throughput': self.total_bits_transmitted / max(1, self.current_time)
        }
        
        return next_state, reward, done, info
        
    def _get_state(self) -> np.ndarray:
        """
        Get the current state representation as described in the paper.
        
        State vector structure (Equation 3 from paper):
        State = [task_1, ..., task_T, bw_1, ..., bw_N, q_1, ..., q_N]
        
        Where:
        - task_i: Number of tasks in timestep i (current time to T steps forward)
        - bw_i: Bandwidth requirement for sensor i in waiting queue
        - q_i: Duration requirement for sensor i in waiting queue
        
        Returns:
            np.ndarray: 50-dimensional state vector
        """
        # Initialize state vector with fixed size
        window_size = 10  # T timesteps forward
        max_waiting = 20  # Maximum sensors in waiting queue
        state_size = window_size + 2 * max_waiting
        state = np.zeros(state_size, dtype=np.float32)
        
        # Task information (task_1, ..., task_T)
        # Count number of tasks in each timestep from current time to T timesteps forward
        for i in range(window_size):
            time_step = self.current_time + i
            tasks_at_time = sum(1 for sensor_id in self.transmitting_sensors 
                              if self.sensors[sensor_id].start_time <= time_step < self.sensors[sensor_id].end_time)
            state[i] = float(tasks_at_time)
            
        # Bandwidth requirements (bw_1, ..., bw_N)
        # Data size requirements for sensors in waiting queue
        for i in range(max_waiting):
            idx = window_size + i
            if i < len(self.waiting_queue):
                sensor = self.sensors[self.waiting_queue[i]]
                state[idx] = float(sensor.data_size)  # Raw bandwidth requirement in bits
            else:
                state[idx] = 0.0
                
        # Duration requirements (q_1, ..., q_N)
        # Transmission duration requirements for sensors in waiting queue
        for i in range(max_waiting):
            idx = window_size + max_waiting + i
            if i < len(self.waiting_queue):
                sensor = self.sensors[self.waiting_queue[i]]
                state[idx] = float(sensor.duration)  # Raw duration requirement in time units
            else:
                state[idx] = 0.0
                
        return state
        
    def _calculate_reward(self) -> float:
        """
        Calculate reward according to paper specification: reward_t = -Σ(q_x)
        
        The reward should reflect the efficiency of channel allocation decisions.
        We calculate the reward as the negative sum of transmission durations
        for sensors that are currently active (waiting or transmitting).
        
        Returns:
            float: Reward value (negative sum of transmission durations)
        """
        # Calculate sum of transmission durations for active sensors only
        total_duration = 0.0
        
        # Add durations for sensors in waiting queue
        for sensor_id in self.waiting_queue:
            sensor = self.sensors[sensor_id]
            total_duration += sensor.duration
            
        # Add durations for currently transmitting sensors
        for sensor_id in self.transmitting_sensors:
            sensor = self.sensors[sensor_id]
            total_duration += sensor.duration
            
        # Return negative sum as per paper: reward_t = -Σ(q_x)
        # This encourages minimizing the total duration of active sensors
        return -total_duration
        
    def _find_available_channel(self) -> Optional[Channel]:
        """
        Find an available channel at current time.
        
        Returns:
            Optional[Channel]: Available channel or None if all occupied
        """
        for channel in self.channels:
            if channel.is_available(self.current_time):
                return channel
        return None
        
    def _update_environment(self):
        """
        Update environment state for the next timestep.
        
        This includes:
        - Updating channel status
        - Updating sensor status
        - Advancing simulation time
        """
        # Update channels (free completed transmissions)
        for channel in self.channels:
            channel.update(self.current_time)
            
        # Update sensors (mark completed transmissions)
        for sensor_id in list(self.transmitting_sensors):
            sensor = self.sensors[sensor_id]
            sensor.update_status(self.current_time)
            
            if sensor.status == 'completed':
                self.transmitting_sensors.remove(sensor_id)
                self.completed_sensors.append(sensor_id)
                
        # Advance simulation time
        self.current_time += 1
        
    def _generate_sensor_requests(self):
        """
        Generate initial sensor requests for the episode.
        
        Creates a moderate number of sensors to start with,
        avoiding overwhelming the system initially.
        """
        # Generate initial sensors according to paper specifications
        # Start with moderate number of sensors to avoid overwhelming the system
        num_initial_sensors = random.randint(3, 8)  # Reduced from 5-15
        
        for _ in range(num_initial_sensors):
            self._generate_sensor_request()
            
    def _generate_sensor_request(self):
        """
        Generate a new sensor request with random parameters.
        
        Creates a sensor with:
        - Random arrival time (current time)
        - Random data size (100-1000 bits)
        - Random duration (1-15 time units)
        """
        if len(self.sensors) >= self.max_sensors:
            return  # Maximum sensors reached
            
        # Generate sensor parameters according to paper specifications
        arrival_time = self.current_time
        data_size = random.randint(100, 1000)  # bits (as per paper)
        duration = random.randint(1, self.max_traffic_duration)  # 1-15 time units
        
        # Create sensor and add to waiting queue
        sensor = Sensor(self.sensor_counter, arrival_time, data_size, duration)
        self.sensors[self.sensor_counter] = sensor
        self.waiting_queue.append(self.sensor_counter)
        self.sensor_counter += 1
        
        # Increment total transmissions for new arrivals
        self.total_transmissions += 1
        
        # Limit waiting queue to prevent overwhelming the system
        if len(self.waiting_queue) > 20:  # Reduced from unlimited
            # Remove oldest sensor from queue (simulating timeout)
            if self.waiting_queue:
                self.waiting_queue.pop(0)
                
    def _calculate_dimensions(self):
        """
        Calculate state and action space dimensions.
        
        State space: 50 dimensions (10 task + 20 bandwidth + 20 duration)
        Action space: 21 actions (20 sensors + 1 no-action)
        """
        # Fixed dimensions for consistency
        window_size = 10
        max_waiting = 20
        self.state_dim = window_size + 2 * max_waiting  # 50 dimensions
        
        # Action dimension: max_waiting + 1 (including no-action)
        self.action_dim = max_waiting + 1  # 21 actions
        
    def get_metrics(self) -> Dict:
        """
        Get current episode performance metrics.
        
        Returns:
            Dict: Dictionary containing performance metrics
        """
        return {
            'average_delay': np.mean(self.transmission_delays) if self.transmission_delays else 0.0,
            'total_reward': self.episode_reward,
            'successful_transmissions': self.successful_transmissions,
            'total_transmissions': self.total_transmissions,
            'throughput': self.total_bits_transmitted / max(1, self.current_time)
        }
        
    def render(self):
        """
        Render the current state of the environment for debugging.
        
        Displays:
        - Channel utilization
        - Queue status
        - Performance metrics
        """
        print(f"\n=== Satellite Environment State (Time: {self.current_time}) ===")
        print(f"Channels: {sum(1 for c in self.channels if c.is_occupied)}/{self.num_channels} occupied")
        print(f"Waiting sensors: {len(self.waiting_queue)}")
        print(f"Transmitting sensors: {len(self.transmitting_sensors)}")
        print(f"Completed sensors: {len(self.completed_sensors)}")
        print(f"Episode reward: {self.episode_reward:.2f}")
        print(f"Average delay: {np.mean(self.transmission_delays) if self.transmission_delays else 0.0:.2f}")
        print("=" * 50)

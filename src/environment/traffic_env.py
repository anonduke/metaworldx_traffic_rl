import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any

from .intersection import Intersection
from .traffic_light import Phase
from config import sim_config as cfg, rl_config as rl_cfg


class TrafficEnv(gym.Env):
    """
    Custom Gym Environment for Traffic Signal Control
    
    State Space: 20-dimensional continuous vector
    Action Space: Discrete(3)
        0: Keep current phase
        1: Switch to North-South green
        2: Switch to East-West green
    """
    
    metadata = {'render.modes': ['human', 'rgb_array']}
    
    def __init__(self, render_mode: str = None):
        super().__init__()
        
        self.render_mode = render_mode
        
        # Create intersection
        self.intersection = Intersection()
        
        # Define action and observation space
        self.action_space = spaces.Discrete(rl_cfg.ACTION_DIM)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=10.0,
            shape=(rl_cfg.STATE_DIM,),
            dtype=np.float32
        )
        
        # Episode management
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_reward = 0.0
        
        # Simulation parameters
        self.dt = 1.0 / cfg.FPS
        self.steps_per_action = 10  # RL agent acts every 10 simulation steps
        
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state
        
        Returns:
            observation: Initial state
            info: Additional information
        """
        super().reset(seed=seed)
        
        # Reset intersection
        self.intersection.reset()
        
        # Reset episode tracking
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_reward = 0.0
        
        # Get initial state
        observation = self.intersection.get_state_vector()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one time step within the environment
        
        Args:
            action: Action to take (0: keep, 1: switch to NS, 2: switch to EW)
            
        Returns:
            observation: New state
            reward: Reward for the action
            terminated: Whether episode ended
            truncated: Whether episode was truncated
            info: Additional information
        """
        # Execute action
        self._execute_action(action)
        
        # Run simulation for multiple steps (to allow traffic to flow)
        for _ in range(self.steps_per_action):
            self.intersection.update(self.dt)
        
        # Get new state
        observation = self.intersection.get_state_vector()
        
        # Calculate reward
        reward = self._calculate_step_reward()
        self.episode_reward += reward
        self.last_reward = reward
        
        # Check if episode is done
        self.current_step += 1
        terminated = False
        truncated = self.current_step >= rl_cfg.MAX_STEPS_PER_EPISODE
        
        # Get info
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_action(self, action: int):
        """
        Execute the chosen action
        
        Args:
            action: 0 (keep), 1 (switch to NS green), 2 (switch to EW green)
        """
        if action == 0:
            # Keep current phase - do nothing
            pass
        elif action == 1:
            # Request switch to North-South green
            self.intersection.traffic_lights.request_phase_change(Phase.NS_GREEN)
        elif action == 2:
            # Request switch to East-West green
            self.intersection.traffic_lights.request_phase_change(Phase.EW_GREEN)
    
    def _calculate_step_reward(self) -> float:
        """
        Calculate reward for current step
        Uses the intersection's reward function
        """
        return self.intersection.calculate_reward()
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the environment state"""
        metrics = self.intersection.get_metrics()
        return {
            'step': self.current_step,
            'episode_reward': self.episode_reward,
            'last_reward': self.last_reward,
            **metrics
        }
    
    def render(self):
        """
        Render the environment
        Note: Actual rendering is handled by the separate Renderer class
        """
        if self.render_mode == "human":
            # Rendering is handled externally
            pass
    
    def close(self):
        """Clean up resources"""
        pass
    
    def get_intersection(self) -> Intersection:
        """Get the intersection object (for rendering)"""
        return self.intersection


class TrafficEnvWrapper:
    """
    Wrapper for TrafficEnv that provides additional functionality
    for training and evaluation
    """
    
    def __init__(self, render_mode: str = None):
        self.env = TrafficEnv(render_mode=render_mode)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_metrics = []
    
    def reset(self, **kwargs):
        """Reset environment and tracking"""
        return self.env.reset(**kwargs)
    
    def step(self, action):
        """Step environment and track metrics"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Track episode completion
        if terminated or truncated:
            self.episode_rewards.append(info['episode_reward'])
            self.episode_lengths.append(info['step'])
            self.episode_metrics.append({
                'avg_waiting_time': info['avg_waiting_time'],
                'throughput': info['throughput'],
                'throughput_rate': info['throughput_rate'],
                'total_switches': info['total_switches']
            })
        
        return obs, reward, terminated, truncated, info
    
    def get_statistics(self) -> Dict:
        """Get statistics about recent episodes"""
        if not self.episode_rewards:
            return {}
        
        recent_n = 100
        recent_rewards = self.episode_rewards[-recent_n:]
        recent_lengths = self.episode_lengths[-recent_n:]
        
        return {
            'mean_reward': np.mean(recent_rewards),
            'std_reward': np.std(recent_rewards),
            'mean_length': np.mean(recent_lengths),
            'total_episodes': len(self.episode_rewards)
        }
    
    @property
    def action_space(self):
        return self.env.action_space
    
    @property
    def observation_space(self):
        return self.env.observation_space
    
    def close(self):
        self.env.close()


if __name__ == "__main__":
    # Test environment
    print("Testing TrafficEnv...")
    
    env = TrafficEnv()
    obs, info = env.reset()
    
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Run a few steps
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i}: action={action}, reward={reward:.2f}, "
              f"vehicles={info['total_vehicles']}")
        
        if terminated or truncated:
            break
    
    print("\nEnvironment test complete!")
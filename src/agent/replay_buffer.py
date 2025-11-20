import numpy as np
import torch
from typing import Tuple, List
from collections import namedtuple

from config import rl_config as cfg


# Experience tuple
Experience = namedtuple('Experience', 
                       ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Standard Experience Replay Buffer
    Stores transitions and samples uniformly
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = Experience(state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = np.random.choice(self.buffer, batch_size, replace=False)
        
        states = np.stack([e.state for e in batch])
        actions = np.array([e.action for e in batch])
        rewards = np.array([e.reward for e in batch])
        next_states = np.stack([e.next_state for e in batch])
        dones = np.array([e.done for e in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER)
    
    Samples transitions based on their TD-error priority
    Improves sample efficiency by focusing on "surprising" transitions
    
    Reference: Schaul et al. (2016) - Prioritized Experience Replay
    """
    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6, beta: float = 0.4):
        """
        Initialize prioritized replay buffer
        
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = 0.001  # Anneal beta to 1.0 over training
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
    
    def push(self, state, action, reward, next_state, done):
        """Add transition with maximum priority"""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = Experience(state, action, reward, next_state, done)
        
        # Assign maximum priority to new experiences
        self.priorities[self.position] = self.max_priority
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample batch according to priorities
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        buffer_size = len(self.buffer)
        
        # Calculate sampling probabilities
        priorities = self.priorities[:buffer_size]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices
        indices = np.random.choice(buffer_size, batch_size, p=probabilities, replace=False)
        
        # Calculate importance sampling weights
        weights = (buffer_size * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        # Get experiences
        batch = [self.buffer[idx] for idx in indices]
        
        states = np.stack([e.state for e in batch])
        actions = np.array([e.action for e in batch])
        rewards = np.array([e.reward for e in batch])
        next_states = np.stack([e.next_state for e in batch])
        dones = np.array([e.done for e in batch])
        
        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        Update priorities based on TD errors
        
        Args:
            indices: Indices of sampled experiences
            td_errors: TD errors for those experiences
        """
        for idx, error in zip(indices, td_errors):
            # Priority = |TD error| + small epsilon to avoid zero priority
            priority = (abs(error) + 1e-5) ** self.alpha
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self):
        return len(self.buffer)


def create_replay_buffer(buffer_type: str = "prioritized") -> ReplayBuffer:
    """
    Factory function to create replay buffers
    
    Args:
        buffer_type: "standard" or "prioritized"
        
    Returns:
        Replay buffer instance
    """
    if buffer_type == "prioritized":
        return PrioritizedReplayBuffer(capacity=cfg.REPLAY_BUFFER_SIZE)
    elif buffer_type == "standard":
        return ReplayBuffer(capacity=cfg.REPLAY_BUFFER_SIZE)
    else:
        raise ValueError(f"Unknown buffer type: {buffer_type}")


if __name__ == "__main__":
    # Test replay buffers
    print("Testing Replay Buffers...")
    
    # Create prioritized buffer
    buffer = PrioritizedReplayBuffer(capacity=1000)
    
    # Add some experiences
    for i in range(100):
        state = np.random.randn(20)
        action = np.random.randint(3)
        reward = np.random.randn()
        next_state = np.random.randn(20)
        done = False
        
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(buffer)}")
    
    # Sample a batch
    batch = buffer.sample(32)
    states, actions, rewards, next_states, dones, indices, weights = batch
    
    print(f"Batch shapes:")
    print(f"  States: {states.shape}")
    print(f"  Actions: {actions.shape}")
    print(f"  Rewards: {rewards.shape}")
    print(f"  Next states: {next_states.shape}")
    print(f"  Dones: {dones.shape}")
    print(f"  Indices: {indices.shape}")
    print(f"  Weights: {weights.shape}")
    
    # Update priorities
    td_errors = np.random.randn(32)
    buffer.update_priorities(indices, td_errors)
    
    print("\nReplay buffer test complete!")
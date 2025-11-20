import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple

from config import rl_config as cfg


class DuelingDQN(nn.Module):
    """
    Dueling DQN Architecture
    
    Separates value and advantage streams for better learning
    Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
    
    This architecture is particularly good for traffic control because:
    - It learns which states are inherently valuable (V)
    - It learns which actions are better than average (A)
    - Faster convergence in environments where actions don't always matter
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...] = (128, 128)):
        """
        Initialize Dueling DQN
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            hidden_dims: Tuple of hidden layer sizes
        """
        super(DuelingDQN, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Shared feature extraction layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU()
        )
        
        # Value stream V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[1] // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims[1] // 2, 1)
        )
        
        # Advantage stream A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[1] // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims[1] // 2, action_dim)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights using Xavier initialization"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            state: State tensor [batch_size, state_dim]
            
        Returns:
            Q-values [batch_size, action_dim]
        """
        # Extract features
        features = self.feature_layer(state)
        
        # Compute value and advantage
        value = self.value_stream(features)  # [batch_size, 1]
        advantage = self.advantage_stream(features)  # [batch_size, action_dim]
        
        # Combine using dueling architecture formula
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values
    
    def get_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            epsilon: Exploration rate
            
        Returns:
            Selected action
        """
        if np.random.random() < epsilon:
            # Explore: random action
            return np.random.randint(self.action_dim)
        else:
            # Exploit: best action according to Q-network
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(cfg.DEVICE)
                q_values = self.forward(state_tensor)
                return q_values.argmax(dim=1).item()


class StandardDQN(nn.Module):
    """
    Standard DQN for comparison
    Simple feed-forward network without dueling architecture
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...] = (128, 128)):
        super(StandardDQN, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU()
            ])
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)
    
    def get_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(cfg.DEVICE)
                q_values = self.forward(state_tensor)
                return q_values.argmax(dim=1).item()


def create_network(network_type: str = "dueling") -> nn.Module:
    """
    Factory function to create neural networks
    
    Args:
        network_type: "dueling" or "standard"
        
    Returns:
        Neural network module
    """
    if network_type == "dueling":
        return DuelingDQN(
            state_dim=cfg.STATE_DIM,
            action_dim=cfg.ACTION_DIM,
            hidden_dims=cfg.HIDDEN_DIMS
        )
    elif network_type == "standard":
        return StandardDQN(
            state_dim=cfg.STATE_DIM,
            action_dim=cfg.ACTION_DIM,
            hidden_dims=cfg.HIDDEN_DIMS
        )
    else:
        raise ValueError(f"Unknown network type: {network_type}")


if __name__ == "__main__":
    # Test networks
    print("Testing Neural Networks...")
    
    # Test Dueling DQN
    dueling_net = DuelingDQN(state_dim=20, action_dim=3)
    dueling_net.to(cfg.DEVICE)
    
    # Create dummy input
    dummy_state = torch.randn(32, 20).to(cfg.DEVICE)
    
    # Forward pass
    q_values = dueling_net(dummy_state)
    print(f"Dueling DQN output shape: {q_values.shape}")
    print(f"Sample Q-values: {q_values[0].detach().cpu().numpy()}")
    
    # Test action selection
    state = np.random.randn(20)
    action = dueling_net.get_action(state, epsilon=0.1)
    print(f"Selected action: {action}")
    
    # Count parameters
    total_params = sum(p.numel() for p in dueling_net.parameters())
    print(f"Total parameters: {total_params:,}")
    
    print("\nNetwork test complete!")
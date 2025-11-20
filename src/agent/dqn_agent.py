import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import torch.nn.functional as F

from .networks import DuelingDQN, create_network
from .replay_buffer import PrioritizedReplayBuffer, create_replay_buffer
from config import rl_config as cfg


class DQNAgent:
    """
    Deep Q-Network Agent with:
    - Double DQN: Reduces overestimation bias
    - Dueling Architecture: Separates value and advantage
    - Prioritized Experience Replay: Better sample efficiency
    
    Algorithm Choice Justification:
    --------------------------------
    For traffic signal control, we use Dueling DDQN because:
    
    1. DISCRETE ACTION SPACE: Traffic lights have clear discrete actions
       (keep/switch NS/switch EW), making DQN family ideal
    
    2. VALUE DECOMPOSITION: Dueling architecture learns:
       - V(s): How good is the current traffic state?
       - A(s,a): How much better is each action than average?
       This is perfect for traffic where some states are inherently bad
       (heavy congestion) regardless of action
    
    3. SAMPLE EFFICIENCY: PER focuses learning on surprising transitions
       (e.g., when switching lights has unexpected effects)
    
    4. STABILITY: Double DQN prevents overoptimistic Q-value estimates
       which is crucial when actions have delayed effects on traffic
    
    Alternatives considered:
    - PPO/A2C: Better for continuous control, overkill for 3 actions
    - SAC: Requires continuous actions, not applicable here
    - Q-Learning: Would work but doesn't scale to continuous state space
    """
    
    def __init__(self, 
                 state_dim: int,
                 action_dim: int,
                 learning_rate: float = 1e-4,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: int = 50000):
        """
        Initialize DQN Agent
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Steps to decay epsilon
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        # Exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Networks
        self.policy_net = create_network("dueling").to(cfg.DEVICE)
        self.target_net = create_network("dueling").to(cfg.DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.memory = create_replay_buffer("prioritized")
        
        # Training tracking
        self.steps_done = 0
        self.episodes_done = 0
        self.losses = []
        
    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            eval_mode: If True, no exploration
            
        Returns:
            Selected action
        """
        if eval_mode:
            epsilon = 0.0
        else:
            # Epsilon decay
            epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                     np.exp(-1. * self.steps_done / self.epsilon_decay)
            self.epsilon = epsilon
            self.steps_done += 1
        
        return self.policy_net.get_action(state, epsilon)
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.memory.push(state, action, reward, next_state, done)
    
    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """
        Perform one training step
        
        Args:
            batch_size: Batch size for training
            
        Returns:
            Loss value if training occurred, None otherwise
        """
        if len(self.memory) < cfg.MIN_REPLAY_SIZE:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones, indices, weights = \
            self.memory.sample(batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(cfg.DEVICE)
        actions = torch.LongTensor(actions).to(cfg.DEVICE)
        rewards = torch.FloatTensor(rewards).to(cfg.DEVICE)
        next_states = torch.FloatTensor(next_states).to(cfg.DEVICE)
        dones = torch.FloatTensor(dones).to(cfg.DEVICE)
        weights = torch.FloatTensor(weights).to(cfg.DEVICE)
        
        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Double DQN: Use policy network to select actions, target network to evaluate
        with torch.no_grad():
            # Select best actions using policy network
            next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            # Evaluate using target network
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            # Compute target Q-values
            target_q_values = rewards.unsqueeze(1) + \
                            (1 - dones.unsqueeze(1)) * self.gamma * next_q_values
        
        # Compute TD errors for priority update
        td_errors = (target_q_values - current_q_values).squeeze().detach().cpu().numpy()
        self.memory.update_priorities(indices, td_errors)
        
        # Compute weighted loss (importance sampling)
        loss = (weights * F.mse_loss(current_q_values, target_q_values, reduction='none').squeeze()).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        
        self.losses.append(loss.item())
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from policy network to target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def save_checkpoint(self, filepath: str, episode: int, metrics: Dict):
        """
        Save agent checkpoint
        
        Args:
            filepath: Path to save checkpoint
            episode: Current episode number
            metrics: Training metrics
        """
        checkpoint = {
            'episode': episode,
            'steps_done': self.steps_done,
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'metrics': metrics
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, filepath)
        print(f"✓ Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """
        Load agent checkpoint
        
        Args:
            filepath: Path to checkpoint
        """
        checkpoint = torch.load(filepath, map_location=cfg.DEVICE)
        
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        self.episodes_done = checkpoint['episode']
        
        print(f"✓ Checkpoint loaded: {filepath}")
        print(f"  Episode: {self.episodes_done}")
        print(f"  Steps: {self.steps_done}")
        print(f"  Epsilon: {self.epsilon:.4f}")
    
    def get_statistics(self) -> Dict:
        """Get training statistics"""
        recent_losses = self.losses[-100:] if self.losses else [0]
        
        return {
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'memory_size': len(self.memory),
            'avg_loss': np.mean(recent_losses),
            'total_losses': len(self.losses)
        }


if __name__ == "__main__":
    # Test agent
    print("Testing DQN Agent...")
    
    agent = DQNAgent(
        state_dim=20,
        action_dim=3,
        learning_rate=1e-4,
        gamma=0.99
    )
    
    print(f"Agent initialized on device: {cfg.DEVICE}")
    print(f"Policy network parameters: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
    
    # Test action selection
    state = np.random.randn(20)
    action = agent.select_action(state)
    print(f"Selected action: {action}")
    
    # Test training step (add some dummy experiences first)
    for _ in range(1000):
        s = np.random.randn(20)
        a = np.random.randint(3)
        r = np.random.randn()
        s_next = np.random.randn(20)
        done = False
        agent.store_transition(s, a, r, s_next, done)
    
    loss = agent.train_step(batch_size=32)
    print(f"Training loss: {loss:.4f}")
    
    # Test checkpoint saving
    agent.save_checkpoint("test_checkpoint.pth", episode=1, metrics={})
    
    print("\nAgent test complete!")
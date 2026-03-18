"""
MetaWorldX Traffic RL - Training Script
Train the DQN agent on traffic signal control
"""

import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

import sys
sys.path.append('src')

from src.environment.traffic_env import TrafficEnvWrapper
from src.agent.dqn_agent import DQNAgent
from config import rl_config as cfg, log_config as log_cfg, print_config


def train(num_episodes: int = 1000,
          render: bool = False,
          checkpoint_path: str = None,
          log_dir: str = None):
    """
    Train the DQN agent
    
    Args:
        num_episodes: Number of episodes to train
        render: Whether to render during training
        checkpoint_path: Path to load checkpoint from
        log_dir: Directory for logs
    """
    # Print configuration
    print_config()
    
    # Setup logging
    if log_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = f"{log_cfg.TENSORBOARD_DIR}/train_{timestamp}"
    
    writer = SummaryWriter(log_dir)
    print(f"\n📊 TensorBoard logging to: {log_dir}")
    print(f"   Start TensorBoard with: tensorboard --logdir {log_cfg.TENSORBOARD_DIR}\n")
    
    # Create environment
    render_mode = "human" if render else None
    env = TrafficEnvWrapper(render_mode=render_mode)
    
    print(f"Environment created:")
    print(f"  State dim: {env.observation_space.shape[0]}")
    print(f"  Action dim: {env.action_space.n}")
    
    # Create agent
    agent = DQNAgent(
        state_dim=cfg.STATE_DIM,
        action_dim=cfg.ACTION_DIM,
        learning_rate=cfg.LEARNING_RATE,
        gamma=cfg.GAMMA,
        epsilon_start=cfg.EPSILON_START,
        epsilon_end=cfg.EPSILON_END,
        epsilon_decay=cfg.EPSILON_DECAY
    )
    
    # Load checkpoint if provided
    if checkpoint_path:
        agent.load_checkpoint(checkpoint_path)
        start_episode = agent.episodes_done
    else:
        start_episode = 0
    
    print(f"\n🤖 Agent initialized")
    print(f"   Network parameters: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
    print(f"   Starting from episode: {start_episode}")
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    episode_losses = []
    best_reward = -float('inf')
    
    print(f"\n🚀 Starting training for {num_episodes} episodes...")
    print("=" * 80)
    
    try:
        for episode in range(start_episode, start_episode + num_episodes):
            # Reset environment
            state, info = env.reset()
            episode_reward = 0
            episode_loss = []
            
            # Episode loop
            done = False
            step = 0
            
            with tqdm(total=cfg.MAX_STEPS_PER_EPISODE, 
                     desc=f"Episode {episode+1}/{start_episode+num_episodes}",
                     leave=False) as pbar:
                
                while not done and step < cfg.MAX_STEPS_PER_EPISODE:
                    # Select action
                    action = agent.select_action(state)
                    
                    # Execute action
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    
                    # Store transition
                    agent.store_transition(state, action, reward, next_state, done)
                    
                    # Train
                    if step % cfg.TRAIN_FREQ == 0:
                        loss = agent.train_step(cfg.BATCH_SIZE)
                        if loss is not None:
                            episode_loss.append(loss)
                    
                    # Update target network
                    if agent.steps_done % cfg.TARGET_UPDATE_FREQ == 0:
                        agent.update_target_network()
                    
                    state = next_state
                    episode_reward += reward
                    step += 1
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        'reward': f'{episode_reward:.1f}',
                        'epsilon': f'{agent.epsilon:.3f}',
                        'vehicles': info['total_vehicles']
                    })
            
            # Episode complete
            agent.episodes_done += 1
            episode_rewards.append(episode_reward)
            episode_lengths.append(step)
            
            avg_loss = np.mean(episode_loss) if episode_loss else 0
            episode_losses.append(avg_loss)
            
            # Logging
            if (episode + 1) % log_cfg.LOG_INTERVAL == 0:
                recent_rewards = episode_rewards[-log_cfg.LOG_INTERVAL:]
                avg_reward = np.mean(recent_rewards)
                std_reward = np.std(recent_rewards)
                
                print(f"\n📈 Episode {episode+1}")
                print(f"   Reward: {episode_reward:.2f} (Avg: {avg_reward:.2f} ± {std_reward:.2f})")
                print(f"   Steps: {step}")
                print(f"   Loss: {avg_loss:.4f}")
                print(f"   Epsilon: {agent.epsilon:.4f}")
                print(f"   Avg Wait: {info['avg_waiting_time']:.1f}s")
                print(f"   Throughput: {info['throughput']} vehicles ({info['throughput_rate']:.1f} veh/min)")
                print(f"   Switches: {info['total_switches']}")
                print(f"   Memory: {len(agent.memory)}/{cfg.REPLAY_BUFFER_SIZE}")
            
            # TensorBoard logging
            writer.add_scalar('Train/EpisodeReward', episode_reward, episode)
            writer.add_scalar('Train/EpisodeLength', step, episode)
            writer.add_scalar('Train/AverageLoss', avg_loss, episode)
            writer.add_scalar('Train/Epsilon', agent.epsilon, episode)
            writer.add_scalar('Metrics/AvgWaitTime', info['avg_waiting_time'], episode)
            writer.add_scalar('Metrics/Throughput', info['throughput'], episode)
            writer.add_scalar('Metrics/ThroughputRate', info['throughput_rate'], episode)
            writer.add_scalar('Metrics/TotalSwitches', info['total_switches'], episode)
            
            # Save best model
            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save_checkpoint(
                    f"{cfg.CHECKPOINT_DIR}/best_model.pth",
                    episode,
                    {'reward': best_reward}
                )
            
            # Regular checkpoints
            if (episode + 1) % cfg.SAVE_FREQ == 0:
                agent.save_checkpoint(
                    f"{cfg.CHECKPOINT_DIR}/checkpoint_ep{episode+1}.pth",
                    episode,
                    {
                        'avg_reward': np.mean(episode_rewards[-100:]),
                        'avg_wait_time': info['avg_waiting_time'],
                        'throughput': info['throughput']
                    }
                )
            
            # Plot training curves
            if (episode + 1) % log_cfg.PLOT_INTERVAL == 0:
                plot_training_curves(episode_rewards, episode_losses, episode)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    
    finally:
        # Save final model
        agent.save_checkpoint(
            f"{cfg.CHECKPOINT_DIR}/final_model.pth",
            agent.episodes_done,
            {
                'avg_reward': np.mean(episode_rewards[-100:]) if episode_rewards else 0,
                'total_episodes': len(episode_rewards)
            }
        )
        
        # Close environment
        env.close()
        writer.close()
        
        print("\n✅ Training complete!")
        print(f"   Total episodes: {len(episode_rewards)}")
        print(f"   Best reward: {best_reward:.2f}")
        print(f"   Final model saved to: {cfg.CHECKPOINT_DIR}/final_model.pth")


def plot_training_curves(rewards, losses, episode):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Rewards
    axes[0].plot(rewards, alpha=0.3, color='blue')
    if len(rewards) >= 50:
        window = 50
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        axes[0].plot(range(window-1, len(rewards)), moving_avg, 
                    color='red', linewidth=2, label='Moving Average (50)')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title('Training Rewards')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Losses
    axes[1].plot(losses, alpha=0.5, color='green')
    if len(losses) >= 50:
        window = 50
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        axes[1].plot(range(window-1, len(losses)), moving_avg,
                    color='red', linewidth=2, label='Moving Average (50)')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Training Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    Path(log_cfg.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{log_cfg.RESULTS_DIR}/training_curves_ep{episode}.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train DQN agent for traffic control')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--render', action='store_true', help='Render during training')
    parser.add_argument('--checkpoint', type=str, default=None, help='Load checkpoint')
    parser.add_argument('--log-dir', type=str, default=None, help='Log directory')
    
    args = parser.parse_args()
    
    train(
        num_episodes=args.episodes,
        render=args.render,
        checkpoint_path=args.checkpoint,
        log_dir=args.log_dir
    )
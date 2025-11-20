import sys
sys.path.append('src')

import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.environment.traffic_env import TrafficEnv
from src.agent.dqn_agent import DQNAgent
from src.rendering.renderer import TrafficRenderer
from config import rl_config as cfg, sim_config as sim_cfg, print_config


def run_simulation(checkpoint_path: str = None, 
                   num_episodes: int = 10,
                   eval_mode: bool = True):
    """
    Run traffic simulation with visualization
    
    Args:
        checkpoint_path: Path to trained model checkpoint
        num_episodes: Number of episodes to run
        eval_mode: If True, no exploration (epsilon=0)
    """
    print_config()
    
    # Create environment
    print("\n🏙️  Initializing MetaWorldX Traffic Simulation...")
    env = TrafficEnv()
    
    # Create agent
    print("🤖 Loading DQN Agent...")
    agent = DQNAgent(
        state_dim=cfg.STATE_DIM,
        action_dim=cfg.ACTION_DIM
    )
    
    # Load trained model
    if checkpoint_path and Path(checkpoint_path).exists():
        agent.load_checkpoint(checkpoint_path)
        print(f"✅ Loaded trained model from: {checkpoint_path}")
    else:
        print("⚠️  No checkpoint loaded - using random policy")
    
    # Create renderer
    print("🎨 Initializing GPU Renderer...")
    renderer = TrafficRenderer(
        width=sim_cfg.WINDOW_WIDTH,
        height=sim_cfg.WINDOW_HEIGHT
    )
    print(f"   Resolution: {sim_cfg.WINDOW_WIDTH}x{sim_cfg.WINDOW_HEIGHT}")
    print(f"   Target FPS: {sim_cfg.FPS}")
    
    # Statistics tracking
    episode_stats = []
    
    print(f"\n▶️  Starting simulation ({num_episodes} episodes)...")
    print("=" * 80)
    
    try:
        for episode in range(num_episodes):
            # Reset environment
            state, info = env.reset()
            episode_reward = 0
            step = 0
            done = False
            
            print(f"\n📍 Episode {episode + 1}/{num_episodes}")
            
            while not done:
                # Handle events
                if not renderer.handle_events():
                    print("\n👋 User requested quit")
                    return
                
                # Skip frame if paused
                if renderer.paused:
                    renderer.render_frame(
                        env.get_intersection(),
                        agent_info={
                            'episode': episode + 1,
                            'step': step,
                            'episode_reward': episode_reward,
                            'epsilon': agent.epsilon if not eval_mode else 0.0,
                            'status': 'PAUSED'
                        }
                    )
                    continue
                
                # Select action
                action = agent.select_action(state, eval_mode=eval_mode)
                
                # Map action to human-readable
                action_names = ['KEEP CURRENT', 'SWITCH TO NS GREEN', 'SWITCH TO EW GREEN']
                
                # Execute action
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Update state
                state = next_state
                episode_reward += reward
                step += 1
                
                # Render frame
                renderer.render_frame(
                    env.get_intersection(),
                    agent_info={
                        'episode': episode + 1,
                        'step': step,
                        'episode_reward': episode_reward,
                        'epsilon': agent.epsilon if not eval_mode else 0.0,
                        'last_action': action_names[action],
                        'reward': reward
                    }
                )
                
                # Episode termination
                if done:
                    break
            
            # Episode complete - collect statistics
            stats = {
                'episode': episode + 1,
                'reward': episode_reward,
                'steps': step,
                'avg_wait_time': info['avg_waiting_time'],
                'throughput': info['throughput'],
                'throughput_rate': info['throughput_rate'],
                'total_switches': info['total_switches']
            }
            episode_stats.append(stats)
            
            # Print episode summary
            print(f"\n✅ Episode {episode + 1} Complete:")
            print(f"   Total Reward: {episode_reward:.2f}")
            print(f"   Steps: {step}")
            print(f"   Avg Wait Time: {info['avg_waiting_time']:.2f}s")
            print(f"   Throughput: {info['throughput']} vehicles ({info['throughput_rate']:.1f} veh/min)")
            print(f"   Total Switches: {info['total_switches']}")
            
    except KeyboardInterrupt:
        print("\n\n⚠️  Simulation interrupted")
    
    finally:
        # Print summary statistics
        if episode_stats:
            print("\n" + "=" * 80)
            print("📊 SIMULATION SUMMARY")
            print("=" * 80)
            
            avg_reward = np.mean([s['reward'] for s in episode_stats])
            avg_wait = np.mean([s['avg_wait_time'] for s in episode_stats])
            avg_throughput = np.mean([s['throughput_rate'] for s in episode_stats])
            avg_switches = np.mean([s['total_switches'] for s in episode_stats])
            
            print(f"\nPerformance Metrics (Average over {len(episode_stats)} episodes):")
            print(f"  Total Reward: {avg_reward:.2f}")
            print(f"  Waiting Time: {avg_wait:.2f}s")
            print(f"  Throughput Rate: {avg_throughput:.1f} vehicles/min")
            print(f"  Light Switches: {avg_switches:.1f}")
            print("\n" + "=" * 80)
        
        # Cleanup
        renderer.close()
        env.close()
        print("\n✅ Simulation complete!")


def run_training_with_rendering(num_episodes: int = 100):
    """
    Run training with real-time visualization
    Useful for debugging and demonstrations
    """
    print_config()
    
    print("\n🏋️  Training with Real-Time Rendering")
    print("⚠️  Note: Rendering during training is slower")
    print("=" * 80)
    
    # Create environment
    env = TrafficEnv()
    
    # Create agent
    agent = DQNAgent(
        state_dim=cfg.STATE_DIM,
        action_dim=cfg.ACTION_DIM,
        learning_rate=cfg.LEARNING_RATE,
        gamma=cfg.GAMMA
    )
    
    # Create renderer
    renderer = TrafficRenderer()
    
    try:
        for episode in range(num_episodes):
            state, info = env.reset()
            episode_reward = 0
            step = 0
            done = False
            
            print(f"\n📍 Training Episode {episode + 1}/{num_episodes}")
            
            while not done and step < cfg.MAX_STEPS_PER_EPISODE:
                # Handle events
                if not renderer.handle_events():
                    return
                
                if renderer.paused:
                    renderer.render_frame(env.get_intersection(), {
                        'episode': episode + 1,
                        'step': step,
                        'episode_reward': episode_reward,
                        'epsilon': agent.epsilon,
                        'status': 'PAUSED'
                    })
                    continue
                
                # Select and execute action
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Store transition
                agent.store_transition(state, action, reward, next_state, done)
                
                # Train
                if step % cfg.TRAIN_FREQ == 0:
                    loss = agent.train_step(cfg.BATCH_SIZE)
                
                # Update target network
                if agent.steps_done % cfg.TARGET_UPDATE_FREQ == 0:
                    agent.update_target_network()
                
                # Render
                renderer.render_frame(env.get_intersection(), {
                    'episode': episode + 1,
                    'step': step,
                    'episode_reward': episode_reward,
                    'epsilon': agent.epsilon,
                    'memory_size': len(agent.memory)
                })
                
                state = next_state
                episode_reward += reward
                step += 1
            
            agent.episodes_done += 1
            
            print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, "
                  f"Steps = {step}, Epsilon = {agent.epsilon:.4f}")
            
            # Save checkpoint periodically
            if (episode + 1) % 50 == 0:
                agent.save_checkpoint(
                    f"{cfg.CHECKPOINT_DIR}/training_checkpoint_ep{episode+1}.pth",
                    episode,
                    {'reward': episode_reward}
                )
    
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
    
    finally:
        # Save final model
        agent.save_checkpoint(
            f"{cfg.CHECKPOINT_DIR}/final_model_rendered.pth",
            agent.episodes_done,
            {}
        )
        renderer.close()
        env.close()
        print("\n✅ Training complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='MetaWorldX Traffic Simulation')
    parser.add_argument('--mode', type=str, default='eval', 
                       choices=['eval', 'train'],
                       help='Run mode: eval (with trained model) or train (with rendering)')
    parser.add_argument('--checkpoint', type=str, 
                       default='models/checkpoints/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of episodes to run')
    
    args = parser.parse_args()
    
    if args.mode == 'eval':
        run_simulation(
            checkpoint_path=args.checkpoint,
            num_episodes=args.episodes,
            eval_mode=True
        )
    else:
        run_training_with_rendering(num_episodes=args.episodes)
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append('src')


def print_banner():
    """Print project banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                                                                   ║
    ║             MetaWorldX Smart Cities Traffic Control              ║
    ║                                                                   ║
    ║          AI-Powered Traffic Signal Optimization using            ║
    ║              Deep Reinforcement Learning (DQN)                   ║
    ║                                                                   ║
    ║                    RTX 4070 GPU-Accelerated                      ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def setup_project():
    """Setup project directories and configuration"""
    from config import create_directories, print_config
    
    print("\n🔧 Setting up project...")
    create_directories()
    print_config()
    
    print("\n✅ Setup complete!")
    print("\nNext steps:")
    print("  1. Run training: python run.py train --episodes 1000")
    print("  2. Evaluate model: python run.py eval --checkpoint models/checkpoints/best_model.pth")
    print("  3. Compare with baseline: python run.py compare")


def run_training(args):
    """Run training"""
    print("\n🚀 Starting training...")
    
    # Import here to avoid loading heavy modules if not needed
    from train import train
    
    train(
        num_episodes=args.episodes,
        render=args.render,
        checkpoint_path=args.checkpoint,
        log_dir=args.log_dir
    )


def run_evaluation(args):
    """Run evaluation with visualization"""
    print("\n📊 Starting evaluation...")
    
    from main import run_simulation
    
    run_simulation(
        checkpoint_path=args.checkpoint,
        num_episodes=args.episodes,
        eval_mode=True
    )


def run_comparison(args):
    """Run comparison with baseline"""
    print("\n🏁 Running controller comparison...")
    
    from evaluate import compare_controllers
    
    compare_controllers(
        checkpoint_path=args.checkpoint,
        num_episodes=args.episodes
    )


def run_demo(args):
    """Run quick demo"""
    print("\n🎮 Running quick demo...")
    print("This will train for 50 episodes with visualization")
    
    from main import run_training_with_rendering
    
    run_training_with_rendering(num_episodes=50)


def run_tests():
    """Run all tests"""
    print("\n🧪 Running tests...")
    
    tests = [
        ("Configuration", "config.py"),
        ("Vehicle Physics", "src/environment/vehicle.py"),
        ("Traffic Lights", "src/environment/traffic_light.py"),
        ("Environment", "src/environment/traffic_env.py"),
        ("Neural Networks", "src/agent/networks.py"),
        ("Replay Buffer", "src/agent/replay_buffer.py"),
        ("Logger", "src/utils/logger.py"),
        ("Metrics", "src/utils/metrics.py"),
        ("Shaders", "src/rendering/shaders.py"),
    ]
    
    failed = []
    
    for name, filepath in tests:
        print(f"\nTesting {name}...", end=" ")
        try:
            exec(open(filepath).read())
            print("✅ PASSED")
        except Exception as e:
            print(f"❌ FAILED: {e}")
            failed.append(name)
    
    print("\n" + "="*60)
    if not failed:
        print("✅ All tests passed!")
    else:
        print(f"❌ {len(failed)} test(s) failed:")
        for name in failed:
            print(f"   - {name}")


def show_status():
    """Show project status"""
    print("\n📊 Project Status")
    print("="*60)
    
    # Check directories
    print("\n📁 Directories:")
    dirs = [
        "models/checkpoints",
        "logs/tensorboard",
        "results/plots"
    ]
    
    for d in dirs:
        exists = Path(d).exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {d}")
    
    # Check for trained models
    print("\n🤖 Trained Models:")
    checkpoint_dir = Path("models/checkpoints")
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob("*.pth"))
        if checkpoints:
            for cp in checkpoints:
                size = cp.stat().st_size / (1024 * 1024)  # MB
                print(f"  ✓ {cp.name} ({size:.2f} MB)")
        else:
            print("  No trained models found")
    else:
        print("  Checkpoint directory not found")
    
    # Check GPU
    print("\n🖥️  Hardware:")
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"  CUDA Available: {'✓' if cuda_available else '✗'}")
        if cuda_available:
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
    except Exception as e:
        print(f"  Error checking GPU: {e}")
    
    print("\n" + "="*60)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="MetaWorldX Traffic RL - Unified Project Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py setup                                    # Setup project
  python run.py train --episodes 1000                    # Train agent
  python run.py eval --checkpoint models/checkpoints/best_model.pth
  python run.py compare --episodes 100                   # Compare with baseline
  python run.py demo                                     # Quick demo
  python run.py test                                     # Run all tests
  python run.py status                                   # Show project status
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Setup command
    subparsers.add_parser('setup', help='Setup project directories and configuration')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train RL agent')
    train_parser.add_argument('--episodes', type=int, default=1000, 
                             help='Number of episodes to train')
    train_parser.add_argument('--render', action='store_true',
                             help='Render during training (slower)')
    train_parser.add_argument('--checkpoint', type=str, default=None,
                             help='Resume from checkpoint')
    train_parser.add_argument('--log-dir', type=str, default=None,
                             help='TensorBoard log directory')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained agent')
    eval_parser.add_argument('--checkpoint', type=str,
                            default='models/checkpoints/best_model.pth',
                            help='Path to model checkpoint')
    eval_parser.add_argument('--episodes', type=int, default=10,
                            help='Number of episodes to evaluate')
    
    # Compare command
    compare_parser = subparsers.add_parser('compare', 
                                          help='Compare with baseline controllers')
    compare_parser.add_argument('--checkpoint', type=str,
                               default='models/checkpoints/best_model.pth',
                               help='Path to trained model')
    compare_parser.add_argument('--episodes', type=int, default=100,
                               help='Number of episodes for comparison')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run quick demo (50 episodes)')
    
    # Test command
    subparsers.add_parser('test', help='Run all tests')
    
    # Status command
    subparsers.add_parser('status', help='Show project status')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Execute command
    if args.command == 'setup':
        setup_project()
    
    elif args.command == 'train':
        run_training(args)
    
    elif args.command == 'eval':
        run_evaluation(args)
    
    elif args.command == 'compare':
        run_comparison(args)
    
    elif args.command == 'demo':
        run_demo(args)
    
    elif args.command == 'test':
        run_tests()
    
    elif args.command == 'status':
        show_status()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
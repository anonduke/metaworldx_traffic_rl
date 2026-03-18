import torch
from dataclasses import dataclass
from typing import Tuple
from pathlib import Path



# ==================== GLOBAL GPU DEVICE ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 [MetaWorldX Config] Using device: {DEVICE}")



@dataclass
class SimulationConfig:
    """Traffic Simulation Configuration"""
    
    # ==================== DISPLAY SETTINGS ====================
    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 720

    FPS: int = 60
    SIMULATION_SPEED: float = 1.0  # 1x real-time, can be increased to 5x-10x
    
    # ==================== VEHICLE SPAWN PARAMETERS ====================
    SPAWN_RATE: float = 0.3           # Base spawn rate: vehicles per second per direction
    MAX_VEHICLES: int = 200           # Maximum vehicles in simulation at once
    VEHICLE_LENGTH: float = 4.5       # Average vehicle length (meters)
    VEHICLE_WIDTH: float = 2.0        # Average vehicle width (meters)
    
    # ==================== VEHICLE PHYSICS ====================
    MAX_SPEED: float = 15.0           # Maximum speed (m/s ≈ 54 km/h)
    ACCELERATION: float = 2.0         # Acceleration rate (m/s²)
    DECELERATION: float = 8.0         # Braking/deceleration rate (m/s²)
    SAFE_DISTANCE: float = 2.0        # Minimum safe following distance (meters)
    
    # ==================== TRAFFIC LIGHT TIMING ====================
    MIN_GREEN_TIME: float = 10.0      # Minimum green phase duration (seconds)
    MAX_GREEN_TIME: float = 60.0      # Maximum green phase duration (seconds)
    YELLOW_TIME: float = 6.0          # Yellow phase duration (seconds)
    
    # ==================== WORLD BOUNDS ====================
    WORLD_SIZE: float = 300.0         # Size of simulation world (meters from center)
    LANE_WIDTH: float = 7             # Real road lane width (3.5m standard)
    ROAD_WIDTH: float = 14            # 2 lanes = 7m total
    INTERSECTION_SIZE: float = 50.0   # Smaller, realistic intersection
    

@dataclass
class RLConfig:
    """Reinforcement Learning Configuration"""
    
    # ==================== STATE & ACTION SPACE ====================
    STATE_DIM: int = 20               # Dimension of state space
    ACTION_DIM: int = 3               # Number of discrete actions
    
    # ==================== REWARD FUNCTION WEIGHTS ====================
    # These weights control the multi-objective optimization
    REWARD_WAIT_TIME_WEIGHT: float = -1.0     # Penalize waiting time
    REWARD_QUEUE_WEIGHT: float = -0.5         # Penalize queue length
    REWARD_THROUGHPUT_WEIGHT: float = 2.0     # Reward completed vehicles
    REWARD_SWITCH_PENALTY: float = -1.0       # Penalize frequent switching
    
    # Optional CO2 estimation (if implemented)
    REWARD_CO2_WEIGHT: float = -0.1           # Penalize emissions
    
    # ==================== TRAINING HYPERPARAMETERS ====================
    BATCH_SIZE: int = 64              # Training batch size (optimize for RTX 4070)
    GAMMA: float = 0.99               # Discount factor for future rewards
    LEARNING_RATE: float = 1e-4       # Adam optimizer learning rate
    
    # ==================== EXPLORATION (EPSILON-GREEDY) ====================
    EPSILON_START: float = 1.0        # Initial exploration rate
    EPSILON_END: float = 0.01         # Final exploration rate
    EPSILON_DECAY: int = 50000        # Steps to decay from start to end
    
    # ==================== EXPERIENCE REPLAY ====================
    REPLAY_BUFFER_SIZE: int = 100000  # Maximum replay buffer size
    MIN_REPLAY_SIZE: int = 1000       # Minimum experiences before training
    PRIORITIZED_REPLAY: bool = True   # Use prioritized experience replay
    
    # Prioritized replay parameters
    ALPHA: float = 0.6                # Priority exponent (0=uniform, 1=full priority)
    BETA_START: float = 0.4           # Initial importance sampling weight
    BETA_FRAMES: int = 100000         # Frames to anneal beta to 1.0
    
    # ==================== NETWORK ARCHITECTURE ====================
    HIDDEN_DIMS: Tuple[int, ...] = (128, 128)  # Hidden layer sizes
    USE_DUELING: bool = True          # Use dueling architecture
    USE_DOUBLE_DQN: bool = True       # Use double DQN
    
    # ==================== TARGET NETWORK ====================
    TARGET_UPDATE_FREQ: int = 1000    # Steps between target network updates
    SOFT_UPDATE: bool = False         # Use soft updates (tau blending)
    TAU: float = 0.001                # Soft update parameter (if SOFT_UPDATE=True)
    
    # ==================== TRAINING SCHEDULE ====================
    TRAIN_FREQ: int = 4               # Train every N steps
    MAX_EPISODES: int = 1000          # Maximum training episodes
    MAX_STEPS_PER_EPISODE: int = 3000 # Maximum steps per episode
    
    # ==================== GRADIENT CLIPPING ====================
    GRAD_CLIP: float = 10.0           # Gradient clipping threshold
    
    # ==================== CHECKPOINTING ====================
    SAVE_FREQ: int = 50               # Save checkpoint every N episodes
    CHECKPOINT_DIR: str = "models/checkpoints"
    KEEP_LAST_N: int = 5              # Keep only last N checkpoints (0 = keep all)
    
    # ==================== EVALUATION ====================
    EVAL_FREQ: int = 100              # Evaluate every N episodes during training
    EVAL_EPISODES: int = 10           # Number of episodes for evaluation
    
    # ==================== DEVICE CONFIGURATION ====================
    # @property
    # def DEVICE(self) -> torch.device:
    #     """Automatically detect and use GPU if available"""
    #     if torch.cuda.is_available():
    #         return torch.device("cuda:0")
    #     else:
    #         return torch.device("cpu")
    
    # @property
    # def USE_CUDA(self) -> bool:
    #     """Check if CUDA is available"""
    #     return torch.cuda.is_available()
    # ==================== DEVICE CONFIGURATION ====================
    DEVICE: torch.device = DEVICE
    USE_CUDA: bool = torch.cuda.is_available()

@dataclass
class RenderConfig:
    """Rendering Configuration for GPU-Accelerated Visualization"""
    
    # ==================== COLORS (RGB NORMALIZED 0-1) ====================
    # Road colors
    ROAD_COLOR: Tuple[float, ...] = (0.15, 0.15, 0.15)
    LANE_MARKING_COLOR: Tuple[float, ...] = (0.95, 0.95, 0.0)
    LANE_DIVIDER_COLOR: Tuple[float, ...] = (1.0, 1.0, 1.0)
    CROSSWALK_COLOR: Tuple[float, ...] = (0.95, 0.95, 0.95)
    GRASS_COLOR: Tuple[float, ...] = (0.15, 0.45, 0.15)
    INTERSECTION_COLOR: Tuple[float, ...] = (0.18, 0.18, 0.18)
    
    # Traffic light colors
    RED_COLOR: Tuple[float, ...] = (0.9, 0.1, 0.1)
    YELLOW_COLOR: Tuple[float, ...] = (1.0, 0.8, 0.0)
    GREEN_COLOR: Tuple[float, ...] = (0.1, 0.9, 0.2)
    LIGHT_OFF_COLOR: Tuple[float, ...] = (0.2, 0.2, 0.2)
    
    # Vehicle colors (will be randomly assigned)
    VEHICLE_COLORS: list = None  # ADD THIS LINE
    
    def __post_init__(self):
        """Initialize vehicle color palette"""
        if self.VEHICLE_COLORS is None:
            self.VEHICLE_COLORS = [
                (0.85, 0.15, 0.15),  # Red
                (0.15, 0.35, 0.75),  # Blue
                (0.95, 0.95, 0.95),  # White
                (0.15, 0.15, 0.15),  # Black
                (0.5, 0.5, 0.5),     # Gray
                (0.75, 0.75, 0.25),  # Yellow/Gold
                (0.2, 0.6, 0.3),     # Green
                (0.6, 0.3, 0.1),     # Brown/Bronze
            ]
    
    # ... rest of the config ...
@dataclass
class LoggingConfig:
    """Logging and Monitoring Configuration"""
    
    # ==================== DIRECTORIES ====================
    LOG_DIR: str = "logs"
    TENSORBOARD_DIR: str = "logs/tensorboard"
    RESULTS_DIR: str = "results"
    PLOTS_DIR: str = "results/plots"
    
    # ==================== LOGGING FREQUENCY ====================
    LOG_INTERVAL: int = 10            # Log to console every N episodes
    TENSORBOARD_INTERVAL: int = 1     # Log to TensorBoard every N episodes
    PLOT_INTERVAL: int = 50           # Generate plots every N episodes
    
    # ==================== METRICS TO TRACK ====================
    METRICS: list = None
    
    def __post_init__(self):
        """Initialize metrics list"""
        if self.METRICS is None:
            self.METRICS = [
                "episode_reward",
                "episode_length",
                "avg_wait_time",
                "avg_queue_length",
                "throughput",
                "throughput_rate",
                "total_switches",
                "epsilon",
                "loss",
                "q_value_mean",
                "q_value_std",
            ]
    
    # ==================== LOGGING VERBOSITY ====================
    VERBOSE: bool = True              # Print detailed logs
    DEBUG: bool = False               # Enable debug logging
    
    # ==================== PLOT SETTINGS ====================
    PLOT_DPI: int = 150              # DPI for saved plots
    PLOT_FORMAT: str = "png"         # Format for plots (png, jpg, pdf)
    MOVING_AVERAGE_WINDOW: int = 50  # Window size for moving averages


# ==================== GLOBAL CONFIGURATION INSTANCES ====================
sim_config = SimulationConfig()
rl_config = RLConfig()
render_config = RenderConfig()
log_config = LoggingConfig()


# ==================== HELPER FUNCTIONS ====================

def create_directories():
    """Create all necessary directories"""
    directories = [
        rl_config.CHECKPOINT_DIR,
        log_config.LOG_DIR,
        log_config.TENSORBOARD_DIR,
        log_config.RESULTS_DIR,
        log_config.PLOTS_DIR,
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✓ All directories created")


def print_config():
    """Print all configuration parameters"""
    print("\n" + "="*80)
    print("MetaWorldX Smart Cities Traffic RL - Configuration")
    print("="*80)
    
    # Device information
    print(f"\n🖥️  HARDWARE CONFIGURATION")
    print(f"   Device: {rl_config.DEVICE}")
    print(f"   CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Simulation config
    print(f"\n📊 SIMULATION CONFIGURATION")
    print(f"   Resolution: {sim_config.WINDOW_WIDTH}x{sim_config.WINDOW_HEIGHT}")
    print(f"   Target FPS: {sim_config.FPS}")
    print(f"   Spawn Rate: {sim_config.SPAWN_RATE} vehicles/sec/direction")
    print(f"   Max Vehicles: {sim_config.MAX_VEHICLES}")
    print(f"   Max Speed: {sim_config.MAX_SPEED} m/s ({sim_config.MAX_SPEED * 3.6:.1f} km/h)")
    print(f"   Green Time Range: {sim_config.MIN_GREEN_TIME}-{sim_config.MAX_GREEN_TIME}s")
    
    # RL config
    print(f"\n🤖 REINFORCEMENT LEARNING CONFIGURATION")
    print(f"   Algorithm: {'Dueling ' if rl_config.USE_DUELING else ''}{'Double ' if rl_config.USE_DOUBLE_DQN else ''}DQN")
    print(f"   State Dimension: {rl_config.STATE_DIM}")
    print(f"   Action Dimension: {rl_config.ACTION_DIM}")
    print(f"   Network: {' -> '.join(map(str, [rl_config.STATE_DIM] + list(rl_config.HIDDEN_DIMS) + [rl_config.ACTION_DIM]))}")
    print(f"   Batch Size: {rl_config.BATCH_SIZE}")
    print(f"   Learning Rate: {rl_config.LEARNING_RATE}")
    print(f"   Gamma: {rl_config.GAMMA}")
    print(f"   Epsilon: {rl_config.EPSILON_START} → {rl_config.EPSILON_END} over {rl_config.EPSILON_DECAY} steps")
    print(f"   Replay Buffer: {rl_config.REPLAY_BUFFER_SIZE:,}")
    print(f"   Target Update: Every {rl_config.TARGET_UPDATE_FREQ} steps")
    print(f"   Prioritized Replay: {rl_config.PRIORITIZED_REPLAY}")
    
    # Reward weights
    print(f"\n🎯 REWARD FUNCTION WEIGHTS")
    print(f"   Wait Time: {rl_config.REWARD_WAIT_TIME_WEIGHT}")
    print(f"   Queue Length: {rl_config.REWARD_QUEUE_WEIGHT}")
    print(f"   Throughput: {rl_config.REWARD_THROUGHPUT_WEIGHT}")
    print(f"   Switch Penalty: {rl_config.REWARD_SWITCH_PENALTY}")
    
    # Training schedule
    print(f"\n📅 TRAINING SCHEDULE")
    print(f"   Max Episodes: {rl_config.MAX_EPISODES}")
    print(f"   Max Steps/Episode: {rl_config.MAX_STEPS_PER_EPISODE}")
    print(f"   Train Frequency: Every {rl_config.TRAIN_FREQ} steps")
    print(f"   Save Frequency: Every {rl_config.SAVE_FREQ} episodes")
    print(f"   Eval Frequency: Every {rl_config.EVAL_FREQ} episodes")
    
    # Paths
    print(f"\n📁 DIRECTORIES")
    print(f"   Checkpoints: {rl_config.CHECKPOINT_DIR}")
    print(f"   TensorBoard: {log_config.TENSORBOARD_DIR}")
    print(f"   Results: {log_config.RESULTS_DIR}")
    
    print("\n" + "="*80 + "\n")


def save_config(filepath: str = "config_backup.txt"):
    """Save current configuration to file"""
    with open(filepath, 'w') as f:
        f.write("="*80 + "\n")
        f.write("MetaWorldX Traffic RL - Configuration Backup\n")
        f.write("="*80 + "\n\n")
        
        f.write("SIMULATION CONFIG\n")
        f.write("-"*80 + "\n")
        for key, value in sim_config.__dict__.items():
            f.write(f"{key}: {value}\n")
        
        f.write("\n\nRL CONFIG\n")
        f.write("-"*80 + "\n")
        for key, value in rl_config.__dict__.items():
            if not key.startswith('_'):
                f.write(f"{key}: {value}\n")
        
        f.write("\n\nRENDER CONFIG\n")
        f.write("-"*80 + "\n")
        for key, value in render_config.__dict__.items():
            if key != 'VEHICLE_COLORS':
                f.write(f"{key}: {value}\n")
        
        f.write("\n\nLOGGING CONFIG\n")
        f.write("-"*80 + "\n")
        for key, value in log_config.__dict__.items():
            if key != 'METRICS':
                f.write(f"{key}: {value}\n")
    
    print(f"✓ Configuration saved to {filepath}")


def get_summary() -> dict:
    """Get a summary of all configurations"""
    return {
        'simulation': {
            'resolution': f"{sim_config.WINDOW_WIDTH}x{sim_config.WINDOW_HEIGHT}",
            'fps': sim_config.FPS,
            'spawn_rate': sim_config.SPAWN_RATE,
            'max_vehicles': sim_config.MAX_VEHICLES,
        },
        'rl': {
            'algorithm': f"{'Dueling ' if rl_config.USE_DUELING else ''}{'Double ' if rl_config.USE_DOUBLE_DQN else ''}DQN",
            'state_dim': rl_config.STATE_DIM,
            'action_dim': rl_config.ACTION_DIM,
            'batch_size': rl_config.BATCH_SIZE,
            'replay_buffer': rl_config.REPLAY_BUFFER_SIZE,
        },
        'device': {
            'type': str(rl_config.DEVICE),
            'cuda_available': torch.cuda.is_available(),
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    }


# ==================== MAIN ====================

if __name__ == "__main__":
    # Test configuration
    print("Testing configuration...")
    
    # Create directories
    create_directories()
    
    # Print configuration
    print_config()
    
    # Save configuration
    save_config()
    
    # Test PyTorch CUDA
    print("\n🔍 Testing PyTorch CUDA...")
    if torch.cuda.is_available():
        # Create a small tensor on GPU
        x = torch.randn(100, 100).to(rl_config.DEVICE)
        y = torch.randn(100, 100).to(rl_config.DEVICE)
        z = torch.matmul(x, y)
        print(f"✓ CUDA test successful! Result shape: {z.shape}")
        print(f"✓ GPU Memory Allocated: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
    else:
        print("⚠️  CUDA not available. Will use CPU.")
    
    # Get summary
    summary = get_summary()
    print("\n📋 Configuration Summary:")
    import json
    print(json.dumps(summary, indent=2))
    
    print("\n✅ Configuration test complete!")
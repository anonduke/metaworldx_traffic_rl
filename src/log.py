import csv
import os
from src.environment.traffic_env import TrafficEnv
from src.agent.dqn_agent import DQNAgent
from src.environment.vehicle import Direction  # <-- IMPORTANT

LOG_FILE = "evaluation_logs.csv"


def init_csv():
    """Create CSV with headers if not exists."""
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode",
                "step",
                "phase",
                "queue_N",
                "queue_S",
                "queue_E",
                "queue_W",
                "action"
            ])
        print(f"[LOG] Created: {LOG_FILE}")
    else:
        print(f"[LOG] Appending to: {LOG_FILE}")


def append_log(episode, step, phase, queues, action):
    """Append a single step to CSV."""
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            episode,
            step,
            phase,
            queues["N"],
            queues["S"],
            queues["E"],
            queues["W"],
            action
        ])


def evaluate_and_log(checkpoint_path: str, episodes: int = 5):
    """Run evaluation episodes with the trained agent and log each step to CSV."""
    
    env = TrafficEnv(render_mode=None)

    # Create agent and load checkpoint
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load_checkpoint(checkpoint_path)

    init_csv()

    for ep in range(episodes):
        obs, info = env.reset()
        step = 0
        print(f"[RUN] Episode {ep}")

        while True:
            action = agent.select_action(obs, eval_mode=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Correct keys from `get_metrics()`
            phase = info.get("current_phase", "unknown")

            # Queue lengths are inside a dictionary
            q = info.get("queue_lengths", {})
            queues = {
                "N": q.get(Direction.NORTH, 0),
                "S": q.get(Direction.SOUTH, 0),
                "E": q.get(Direction.EAST, 0),
                "W": q.get(Direction.WEST, 0),
            }

            append_log(ep, step, phase, queues, action)
            step += 1

            if done:
                break

    env.close()
    print("\n[LOG] Logging completed successfully!")
    print(f"[LOG] CSV file saved: {LOG_FILE}")


if __name__ == "__main__":
    evaluate_and_log(
        checkpoint_path="models/checkpoints/best_model.pth",
        episodes=10
    )

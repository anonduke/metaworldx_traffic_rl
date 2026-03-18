import csv
import os
from environment.traffic_env import TrafficEnv
from agent.dqn_agent import DQNAgent


LOG_FILE = "evaluation_logs.csv"


def init_csv():
    """Create CSV with headers if not exists"""
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode", "step", "phase",
                "queue_N", "queue_S", "queue_E", "queue_W",
                "action"
            ])
        print(f"[LOG] Created: {LOG_FILE}")
    else:
        print(f"[LOG] Appending to: {LOG_FILE}")


def append_log(episode, step, phase, queues, action):
    """Log each step to CSV"""
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            episode, step, phase,
            queues["N"], queues["S"], queues["E"], queues["W"],
            action
        ])


def evaluate_and_log(model_path, episodes=5):
    env = TrafficEnv(render=False)  # Disable render for speed
    agent = DQNAgent(env.observation_space, env.action_space)
    agent.load(model_path)

    init_csv()

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        step = 0

        print(f"[RUN] Episode {ep}")

        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, reward, done, info = env.step(action)

            phase = info.get("phase", "unknown")
            queues = {
                "N": info.get("queue_N", 0),
                "S": info.get("queue_S", 0),
                "E": info.get("queue_E", 0),
                "W": info.get("queue_W", 0),
            }

            append_log(ep, step, phase, queues, action)
            step += 1

    env.close()
    print("\n[LOG] Logging completed successfully!")
    print(f"[LOG] CSV file saved: {LOG_FILE}")


if __name__ == "__main__":
    # Update with your trained model file name
    evaluate_and_log(model_path="best_model.pth", episodes=10)

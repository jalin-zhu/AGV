"""DQN 训练入口脚本"""

import argparse
from algorithms.rl.dqn_model import DQNAgent


def main():
    parser = argparse.ArgumentParser(description="Train DQN for AGV Scheduling")
    parser.add_argument("--episodes", type=int, default=200, help="Training episodes")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--buffer-size", type=int, default=20000, help="Replay buffer size")
    parser.add_argument("--epochs", type=int, default=10, help="Max epochs")
    args = parser.parse_args()

    agent = DQNAgent()
    print(f"Starting DQN training on device: {agent.device}")
    print(f"Hyperparameters: lr={args.lr}, gamma={args.gamma}, buffer={args.buffer_size}")

    result = agent.train(
        episodes=args.episodes,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        max_epoch=args.epochs,
        step_per_epoch=500,
        step_per_collect=50,
        episode_per_test=3,
    )

    print("\nTraining completed!")
    print(result)


if __name__ == "__main__":
    main()

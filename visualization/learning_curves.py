"""Visualization: Learning curves for DQN and PPO training."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def smooth(data, window=50):
    """Rolling average smoothing."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode='valid')


def plot_dqn_learning_curves(results_path="outputs/logs/dqn_results.npz",
                              save_dir="outputs/plots"):
    """Plot DQN training learning curves with confidence intervals."""
    os.makedirs(save_dir, exist_ok=True)
    data = np.load(results_path, allow_pickle=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("DQN Source Selection - Training Analysis", fontsize=16, fontweight='bold')
    sns.set_style("whitegrid")

    # 1. Episode rewards
    ax = axes[0, 0]
    seeds = [42, 123, 456]
    all_rewards = []
    for s in seeds:
        key = f"seed{s}_rewards"
        if key in data:
            rewards = data[key]
            smoothed = smooth(rewards, 100)
            ax.plot(smoothed, alpha=0.3)
            all_rewards.append(rewards)

    if all_rewards:
        min_len = min(len(r) for r in all_rewards)
        stacked = np.array([r[:min_len] for r in all_rewards])
        mean_r = smooth(np.mean(stacked, axis=0), 100)
        std_r = smooth(np.std(stacked, axis=0), 100)
        x = np.arange(len(mean_r))
        ax.plot(x, mean_r, 'b-', linewidth=2, label='Mean')
        ax.fill_between(x, mean_r - std_r, mean_r + std_r, alpha=0.2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Training Reward")
    ax.legend()

    # 2. Evaluation rewards
    ax = axes[0, 1]
    eval_episodes = data.get("eval_episodes", np.array([]))
    for s in seeds:
        key = f"seed{s}_eval"
        if key in data:
            ax.plot(eval_episodes[:len(data[key])], data[key], marker='o', markersize=3, label=f"Seed {s}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Eval Reward")
    ax.set_title("Evaluation Reward")
    ax.legend()

    # 3. Training loss
    ax = axes[1, 0]
    for s in seeds:
        key = f"seed{s}_losses"
        if key in data and len(data[key]) > 0:
            losses = smooth(data[key], 200)
            ax.plot(losses, alpha=0.7, label=f"Seed {s}")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.set_title("TD Loss")
    ax.legend()

    # 4. Reward distribution (final 500 episodes)
    ax = axes[1, 1]
    final_rewards = []
    for s in seeds:
        key = f"seed{s}_rewards"
        if key in data:
            final_rewards.extend(data[key][-500:])
    if final_rewards:
        ax.hist(final_rewards, bins=30, edgecolor='black', alpha=0.7)
    ax.set_xlabel("Episode Reward")
    ax.set_ylabel("Count")
    ax.set_title("Reward Distribution (Last 500 Episodes)")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dqn_learning_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/dqn_learning_curves.png")


def plot_ppo_learning_curves(results_path="outputs/logs/ppo_results.npz",
                              save_dir="outputs/plots"):
    """Plot PPO training learning curves."""
    os.makedirs(save_dir, exist_ok=True)
    data = np.load(results_path, allow_pickle=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("PPO Workflow Planning - Training Analysis", fontsize=16, fontweight='bold')
    sns.set_style("whitegrid")

    seeds = [42, 123, 456]

    # 1. Episode rewards
    ax = axes[0, 0]
    all_rewards = []
    for s in seeds:
        key = f"seed{s}_rewards"
        if key in data and len(data[key]) > 0:
            rewards = data[key]
            smoothed = smooth(rewards, 50)
            ax.plot(smoothed, alpha=0.3)
            all_rewards.append(rewards)

    if all_rewards:
        min_len = min(len(r) for r in all_rewards)
        stacked = np.array([r[:min_len] for r in all_rewards])
        mean_r = smooth(np.mean(stacked, axis=0), 50)
        std_r = smooth(np.std(stacked, axis=0), 50)
        x = np.arange(len(mean_r))
        ax.plot(x, mean_r, 'r-', linewidth=2, label='Mean')
        ax.fill_between(x, mean_r - std_r, mean_r + std_r, alpha=0.2, color='red')
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Training Reward")
    ax.legend()

    # 2. Policy loss
    ax = axes[0, 1]
    for s in seeds:
        key = f"seed{s}_ploss"
        if key in data and len(data[key]) > 0:
            ax.plot(data[key], alpha=0.7, label=f"Seed {s}")
    ax.set_xlabel("Update")
    ax.set_ylabel("Policy Loss")
    ax.set_title("Policy Loss")
    ax.legend()

    # 3. Value loss
    ax = axes[1, 0]
    for s in seeds:
        key = f"seed{s}_vloss"
        if key in data and len(data[key]) > 0:
            ax.plot(data[key], alpha=0.7, label=f"Seed {s}")
    ax.set_xlabel("Update")
    ax.set_ylabel("Value Loss")
    ax.set_title("Value Loss")
    ax.legend()

    # 4. Entropy
    ax = axes[1, 1]
    for s in seeds:
        key = f"seed{s}_entropy"
        if key in data and len(data[key]) > 0:
            ax.plot(data[key], alpha=0.7, label=f"Seed {s}")
    ax.set_xlabel("Update")
    ax.set_ylabel("Entropy")
    ax.set_title("Policy Entropy")
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "ppo_learning_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/ppo_learning_curves.png")


if __name__ == "__main__":
    plot_dqn_learning_curves()
    plot_ppo_learning_curves()

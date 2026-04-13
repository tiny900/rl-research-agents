"""Visualization: RL vs Baseline comparison plots."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def plot_source_selection_comparison(
    baseline_path="outputs/logs/baseline_results.npz",
    dqn_path="outputs/logs/dqn_results.npz",
    save_dir="outputs/plots",
):
    """Bar chart + box plot comparing DQN vs baselines on source selection."""
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("whitegrid")

    baselines = np.load(baseline_path, allow_pickle=True)
    dqn_data = np.load(dqn_path, allow_pickle=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Source Selection: DQN vs Baselines", fontsize=16, fontweight='bold')

    # Collect data
    methods = {}
    for key in ["random_source", "heuristic_source", "greedy_source"]:
        if key in baselines:
            methods[key.replace("_source", "").title()] = baselines[key]

    # DQN final performance
    dqn_rewards = []
    for s in [42, 123, 456]:
        key = f"seed{s}_rewards"
        if key in dqn_data:
            dqn_rewards.extend(dqn_data[key][-200:])
    if dqn_rewards:
        methods["DQN (Ours)"] = np.array(dqn_rewards)

    # Bar chart with error bars
    ax = axes[0]
    names = list(methods.keys())
    means = [np.mean(methods[n]) for n in names]
    stds = [np.std(methods[n]) for n in names]
    colors = ['#95a5a6', '#3498db', '#e74c3c', '#2ecc71'][:len(names)]

    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("Mean Performance Comparison")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold')

    # Box plot
    ax = axes[1]
    data_list = [methods[n][-500:] for n in names]
    bp = ax.boxplot(data_list, labels=names, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Episode Reward")
    ax.set_title("Reward Distribution")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "source_selection_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/source_selection_comparison.png")


def plot_workflow_comparison(
    baseline_path="outputs/logs/baseline_results.npz",
    ppo_path="outputs/logs/ppo_results.npz",
    save_dir="outputs/plots",
):
    """Compare PPO workflow planning vs baselines."""
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("whitegrid")

    baselines = np.load(baseline_path, allow_pickle=True)
    ppo_data = np.load(ppo_path, allow_pickle=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Workflow Planning: PPO vs Baselines", fontsize=16, fontweight='bold')

    methods = {}
    for key in ["random_workflow", "heuristic_workflow"]:
        if key in baselines:
            methods[key.replace("_workflow", "").title()] = baselines[key]

    ppo_rewards = []
    for s in [42, 123, 456]:
        key = f"seed{s}_rewards"
        if key in ppo_data:
            ppo_rewards.extend(ppo_data[key][-200:])
    if ppo_rewards:
        methods["PPO (Ours)"] = np.array(ppo_rewards)

    # Bar chart
    ax = axes[0]
    names = list(methods.keys())
    means = [np.mean(methods[n]) for n in names]
    stds = [np.std(methods[n]) for n in names]
    colors = ['#95a5a6', '#3498db', '#2ecc71'][:len(names)]

    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("Mean Performance")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold')

    # Box plot
    ax = axes[1]
    data_list = [methods[n][-500:] for n in names]
    bp = ax.boxplot(data_list, labels=names, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Episode Reward")
    ax.set_title("Reward Distribution")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "workflow_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/workflow_comparison.png")


def plot_combined_vs_ablation(
    combined_path="outputs/logs/combined_results.npz",
    ablation_path="outputs/logs/ablation_results.npz",
    save_dir="outputs/plots",
):
    """Compare combined system vs ablation (DQN-only, PPO-only)."""
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("whitegrid")

    methods = {}

    if os.path.exists(ablation_path):
        ablation = np.load(ablation_path, allow_pickle=True)
        if "dqn_only_eval" in ablation:
            methods["DQN Only"] = ablation["dqn_only_eval"]
        if "ppo_only_eval" in ablation:
            methods["PPO Only"] = ablation["ppo_only_eval"]

    if os.path.exists(combined_path):
        combined = np.load(combined_path, allow_pickle=True)
        if "eval_rewards" in combined:
            methods["Combined (DQN+PPO)"] = combined["eval_rewards"]

    if not methods:
        print("No data available for combined vs ablation plot")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Ablation Study: Combined vs Individual Components", fontsize=16, fontweight='bold')

    names = list(methods.keys())
    means = [np.mean(methods[n]) for n in names]
    stds = [np.std(methods[n]) for n in names]
    colors = ['#e74c3c', '#3498db', '#2ecc71'][:len(names)]

    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    ax.set_ylabel("Mean Evaluation Reward")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{mean:.1f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "ablation_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/ablation_comparison.png")


if __name__ == "__main__":
    plot_source_selection_comparison()
    plot_workflow_comparison()
    plot_combined_vs_ablation()

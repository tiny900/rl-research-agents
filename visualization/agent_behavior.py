"""Visualization: Agent behavior analysis - action distributions, heatmaps."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


SOURCE_ACTION_NAMES = [
    "Academic DB", "News API", "Wiki", "Forum",
    "Patent DB", "Gov Data", "Preprint", "Industry",
    "Text Proc", "Citation", "Synthesize", "Stop"
]

WORKFLOW_ACTION_NAMES = [
    "Research", "Evaluate", "Synthesize",
    "Revise", "Adjust", "Finalize"
]


def plot_action_distribution_evolution(
    results_path="outputs/logs/dqn_results.npz",
    save_dir="outputs/plots",
):
    """Heatmap showing how DQN action distribution changes over training."""
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("whitegrid")

    # Train a quick DQN and record action distributions
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from environments.source_selection_env import SourceSelectionEnv
    from rl.dqn.agent import DQNAgent
    from tqdm import tqdm

    env = SourceSelectionEnv(seed=42)
    agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
    )
    agent.rng = np.random.default_rng(42)

    checkpoints = [0, 500, 1000, 2000, 3000, 5000]
    action_dists = {}

    for ep in tqdm(range(5001), desc="Recording action distributions"):
        if ep in checkpoints:
            # Record action distribution over 50 eval episodes
            counts = np.zeros(SourceSelectionEnv.NUM_ACTIONS)
            for _ in range(50):
                obs, _ = env.reset()
                done = False
                while not done:
                    action = agent.select_action(obs, evaluate=True)
                    counts[action] += 1
                    obs, _, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
            action_dists[ep] = counts / counts.sum()

        # Train one episode
        obs, _ = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, next_obs, done)
            agent.train_step()
            obs = next_obs

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(14, 6))
    matrix = np.array([action_dists[c] for c in checkpoints])

    im = sns.heatmap(matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                     xticklabels=SOURCE_ACTION_NAMES,
                     yticklabels=[f"Ep {c}" for c in checkpoints],
                     ax=ax)
    ax.set_title("DQN Action Distribution Evolution", fontsize=14, fontweight='bold')
    ax.set_xlabel("Action")
    ax.set_ylabel("Training Episode")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dqn_action_evolution.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/dqn_action_evolution.png")


def plot_task_difficulty_analysis(save_dir="outputs/plots"):
    """Performance breakdown by task difficulty."""
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("whitegrid")

    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from environments.source_selection_env import SourceSelectionEnv
    from rl.dqn.agent import DQNAgent
    from tqdm import tqdm

    # Train agent
    env = SourceSelectionEnv(seed=42)
    agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
    )
    agent.rng = np.random.default_rng(42)

    for _ in tqdm(range(3000), desc="Training for difficulty analysis"):
        obs, _ = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, next_obs, done)
            agent.train_step()
            obs = next_obs

    # Evaluate per difficulty
    difficulties = ["simple", "medium", "complex"]
    results = {d: [] for d in difficulties}

    for diff in difficulties:
        eval_env = SourceSelectionEnv(seed=99)
        for _ in range(100):
            obs, _ = eval_env.reset(options={"difficulty": diff})
            ep_reward, done = 0.0, False
            while not done:
                action = agent.select_action(obs, evaluate=True)
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                ep_reward += reward
            results[diff].append(ep_reward)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Performance by Task Difficulty", fontsize=14, fontweight='bold')

    # Bar chart
    ax = axes[0]
    means = [np.mean(results[d]) for d in difficulties]
    stds = [np.std(results[d]) for d in difficulties]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    ax.bar(difficulties, means, yerr=stds, capsize=5, color=colors, edgecolor='black')
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("Mean Reward by Difficulty")

    # Violin plot
    ax = axes[1]
    data = [results[d] for d in difficulties]
    parts = ax.violinplot(data, positions=range(len(difficulties)), showmeans=True, showmedians=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(difficulties)))
    ax.set_xticklabels(difficulties)
    ax.set_ylabel("Episode Reward")
    ax.set_title("Reward Distribution by Difficulty")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "difficulty_analysis.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/difficulty_analysis.png")


def plot_architecture_diagram(save_dir="outputs/plots"):
    """Generate system architecture diagram."""
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Title
    ax.text(8, 9.5, "RL-Enhanced Research Agent System Architecture",
            ha='center', fontsize=18, fontweight='bold')

    # Orchestrator (PPO)
    rect = plt.Rectangle((5.5, 7), 5, 1.5, fill=True, facecolor='#3498db',
                          edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(rect)
    ax.text(8, 7.9, "Orchestrator", ha='center', fontsize=14, fontweight='bold', color='white')
    ax.text(8, 7.4, "PPO Policy (Workflow Planning)", ha='center', fontsize=10, color='white')

    # Researcher (DQN)
    rect = plt.Rectangle((0.5, 4), 4, 1.5, fill=True, facecolor='#2ecc71',
                          edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(rect)
    ax.text(2.5, 4.9, "Researcher Agent", ha='center', fontsize=12, fontweight='bold', color='white')
    ax.text(2.5, 4.4, "DQN Policy (Source Selection)", ha='center', fontsize=9, color='white')

    # Evaluator
    rect = plt.Rectangle((5.5, 4), 4, 1.5, fill=True, facecolor='#e74c3c',
                          edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(rect)
    ax.text(7.5, 4.9, "Evaluator Agent", ha='center', fontsize=12, fontweight='bold', color='white')
    ax.text(7.5, 4.4, "Rule-Based Quality Scoring", ha='center', fontsize=9, color='white')

    # Synthesizer
    rect = plt.Rectangle((10.5, 4), 4, 1.5, fill=True, facecolor='#9b59b6',
                          edgecolor='black', linewidth=2, alpha=0.8)
    ax.add_patch(rect)
    ax.text(12.5, 4.9, "Synthesizer Agent", ha='center', fontsize=12, fontweight='bold', color='white')
    ax.text(12.5, 4.4, "Report Generation", ha='center', fontsize=9, color='white')

    # Tools
    tools = [
        (0.5, 1.5, "Search Tool\n(8 Sources)"),
        (3.5, 1.5, "Database Tool\n(Structured Data)"),
        (6.5, 1.5, "Text Processor\n(NLP Analysis)"),
        (9.5, 1.5, "Citation Analyzer\n(Custom - PageRank)"),
    ]
    for x, y, label in tools:
        rect = plt.Rectangle((x, y), 2.5, 1.2, fill=True, facecolor='#f39c12',
                              edgecolor='black', linewidth=1.5, alpha=0.8)
        ax.add_patch(rect)
        ax.text(x + 1.25, y + 0.6, label, ha='center', fontsize=9, fontweight='bold')

    # Environment
    rect = plt.Rectangle((12.5, 1.5, ), 3, 1.2, fill=True, facecolor='#1abc9c',
                          edgecolor='black', linewidth=1.5, alpha=0.8)
    ax.add_patch(rect)
    ax.text(14, 2.1, "Simulated Research\nEnvironment", ha='center', fontsize=9, fontweight='bold')

    # Arrows
    arrow_style = dict(arrowstyle='->', color='black', linewidth=2)
    ax.annotate('', xy=(2.5, 5.5), xytext=(6.5, 7), arrowprops=arrow_style)
    ax.annotate('', xy=(7.5, 5.5), xytext=(8, 7), arrowprops=arrow_style)
    ax.annotate('', xy=(12.5, 5.5), xytext=(9.5, 7), arrowprops=arrow_style)

    # Tool connections
    ax.annotate('', xy=(1.75, 2.7), xytext=(1.75, 4), arrowprops=dict(arrowstyle='->', color='gray', linewidth=1))
    ax.annotate('', xy=(4.75, 2.7), xytext=(3.5, 4), arrowprops=dict(arrowstyle='->', color='gray', linewidth=1))
    ax.annotate('', xy=(7.75, 2.7), xytext=(7.75, 4), arrowprops=dict(arrowstyle='->', color='gray', linewidth=1))
    ax.annotate('', xy=(10.75, 2.7), xytext=(10.75, 4), arrowprops=dict(arrowstyle='->', color='gray', linewidth=1))

    # Legend
    ax.text(0.5, 0.5, "Blue = PPO-controlled  |  Green = DQN-controlled  |  Red = Rule-based  |  Orange = Tools",
            fontsize=10, style='italic')

    plt.savefig(os.path.join(save_dir, "architecture_diagram.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_dir}/architecture_diagram.png")


if __name__ == "__main__":
    plot_architecture_diagram()
    plot_action_distribution_evolution()
    plot_task_difficulty_analysis()

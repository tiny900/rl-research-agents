"""Experiment: Baseline comparisons (random, heuristic, greedy)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tqdm import tqdm

from environments.source_selection_env import SourceSelectionEnv
from environments.workflow_planning_env import WorkflowPlanningEnv


def run_random_source_baseline(num_episodes=1000, seed=42):
    """Random source selection baseline."""
    env = SourceSelectionEnv(seed=seed)
    rng = np.random.default_rng(seed)
    rewards = []

    for _ in tqdm(range(num_episodes), desc="Random Source"):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = int(rng.integers(0, env.NUM_ACTIONS))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        rewards.append(ep_reward)

    return rewards


def run_heuristic_source_baseline(num_episodes=1000, seed=42):
    """Heuristic: query high-reliability sources first, stop when coverage is high."""
    env = SourceSelectionEnv(seed=seed)
    # Priority order: gov_data(5), academic_db(0), patent_db(4), industry(7), wiki(2), preprint(6), news(1), forum(3)
    priority = [5, 0, 4, 7, 2, 6, 1, 3]
    rewards = []

    for _ in tqdm(range(num_episodes), desc="Heuristic Source"):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        step = 0
        while not done:
            if step < len(priority):
                action = priority[step]
            elif step == len(priority):
                action = 9  # Citation analysis
            else:
                action = 11  # Stop
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            step += 1
        rewards.append(ep_reward)

    return rewards


def run_greedy_source_baseline(num_episodes=1000, seed=42):
    """Greedy: always pick the source with highest base reliability."""
    env = SourceSelectionEnv(seed=seed)
    from tools.search_tool import SearchTool
    # Sort sources by reliability
    sorted_sources = sorted(range(8), key=lambda i: SearchTool.SOURCE_PROFILES[i]["base_reliability"], reverse=True)
    rewards = []

    for _ in tqdm(range(num_episodes), desc="Greedy Source"):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        step = 0
        while not done:
            if step < len(sorted_sources):
                action = sorted_sources[step]
            else:
                action = 11  # Stop
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            step += 1
        rewards.append(ep_reward)

    return rewards


def run_random_workflow_baseline(num_episodes=1000, seed=42):
    """Random workflow planning baseline."""
    env = WorkflowPlanningEnv(seed=seed)
    rng = np.random.default_rng(seed)
    rewards = []

    for _ in tqdm(range(num_episodes), desc="Random Workflow"):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = int(rng.integers(0, env.NUM_ACTIONS))
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        rewards.append(ep_reward)

    return rewards


def run_heuristic_workflow_baseline(num_episodes=1000, seed=42):
    """Heuristic workflow: Research x5 -> Evaluate -> Research x3 -> Evaluate -> Synthesize -> Finalize."""
    env = WorkflowPlanningEnv(seed=seed)
    pattern = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 2, 5]
    rewards = []

    for _ in tqdm(range(num_episodes), desc="Heuristic Workflow"):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        step = 0
        while not done:
            action = pattern[step % len(pattern)]
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            step += 1
        rewards.append(ep_reward)

    return rewards


def main():
    print("=" * 60)
    print("Baseline Experiments")
    print("=" * 60)

    results = {}

    # Source selection baselines
    print("\n--- Source Selection Baselines ---")
    results["random_source"] = run_random_source_baseline()
    results["heuristic_source"] = run_heuristic_source_baseline()
    results["greedy_source"] = run_greedy_source_baseline()

    # Workflow baselines
    print("\n--- Workflow Planning Baselines ---")
    results["random_workflow"] = run_random_workflow_baseline()
    results["heuristic_workflow"] = run_heuristic_workflow_baseline()

    # Print summary
    print("\n" + "=" * 60)
    print("Baseline Results Summary:")
    print("-" * 60)
    for name, rewards in results.items():
        print(f"  {name:25s}: mean={np.mean(rewards):8.2f}, std={np.std(rewards):8.2f}")

    # Save
    os.makedirs("outputs/logs", exist_ok=True)
    np.savez("outputs/logs/baseline_results.npz",
             **{k: np.array(v) for k, v in results.items()})
    print("\nResults saved to outputs/logs/baseline_results.npz")


if __name__ == "__main__":
    main()

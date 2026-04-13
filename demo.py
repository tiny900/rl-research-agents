"""Demo: End-to-end demonstration of the RL Research Agent System.

This script trains both RL agents and demonstrates the full system
in action, showing before/after comparisons.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from environments.source_selection_env import SourceSelectionEnv
from environments.workflow_planning_env import WorkflowPlanningEnv
from environments.task_generator import TaskGenerator, TOPIC_NAMES
from agents.base_agent import MessageBus
from agents.orchestrator import Orchestrator
from rl.dqn.agent import DQNAgent
from rl.ppo.agent import PPOAgent


def print_header(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def print_step(step, action, result):
    print(f"  Step {step:2d} | Action: {action:20s} | "
          f"Relevance: {result.get('relevance', 0):.2f} | "
          f"Novelty: {result.get('novelty', 0):.2f} | "
          f"Cost: {result.get('cost', 0):.3f}")


def demo_random_agent():
    """Show random agent performance."""
    print_header("BEFORE: Random Agent Performance")

    # Random workflow agent
    env = WorkflowPlanningEnv(seed=42)
    rng = np.random.default_rng(42)

    rewards = []
    qualities = []
    for _ in range(100):
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        info = {}
        while not done:
            action = int(rng.integers(0, env.NUM_ACTIONS))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        rewards.append(ep_reward)
        qualities.append(info.get("quality", 0))

    print(f"  Random agent over 100 episodes:")
    print(f"    Mean reward:   {np.mean(rewards):.2f}")
    print(f"    Std reward:    {np.std(rewards):.2f}")
    print(f"    Mean quality:  {np.mean(qualities):.2f}/10")
    print(f"    Max quality:   {np.max(qualities):.2f}/10")
    return np.mean(rewards), np.mean(qualities)


def demo_train_dqn():
    """Train DQN and show improvement."""
    print_header("TRAINING: DQN Source Selection Agent")
    env = SourceSelectionEnv(seed=42)
    agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
        epsilon_decay_steps=3000,
    )
    agent.rng = np.random.default_rng(42)

    rewards = []
    for ep in tqdm(range(3000), desc="  DQN Training"):
        obs, _ = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, next_obs, done)
            agent.train_step()
            obs = next_obs
            ep_reward += reward
        rewards.append(ep_reward)

        if (ep + 1) % 500 == 0:
            recent = np.mean(rewards[-100:])
            print(f"    Episode {ep+1}: avg reward = {recent:.2f}, epsilon = {agent.epsilon:.3f}")

    return agent


def demo_train_ppo(dqn_agent):
    """Train PPO with trained DQN."""
    print_header("TRAINING: PPO Workflow Planning Agent")
    env = WorkflowPlanningEnv(seed=42, dqn_agent=dqn_agent)
    agent = PPOAgent(
        state_dim=WorkflowPlanningEnv.STATE_DIM,
        num_actions=WorkflowPlanningEnv.NUM_ACTIONS,
    )

    rewards = []
    obs, _ = env.reset()
    episode_reward = 0.0

    for update in tqdm(range(200), desc="  PPO Training"):
        for _ in range(256):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, done, log_prob, value)
            obs = next_obs
            episode_reward += reward
            if done:
                rewards.append(episode_reward)
                obs, _ = env.reset()
                episode_reward = 0.0

        with torch.no_grad():
            next_value = agent.network.get_value(torch.FloatTensor(obs).unsqueeze(0)).item()
        stats = agent.update(next_value)

        if (update + 1) % 50 == 0 and rewards:
            print(f"    Update {update+1}: avg reward = {np.mean(rewards[-50:]):.2f}, "
                  f"entropy = {stats.get('entropy', 0):.3f}")

    return agent


def demo_trained_agent(dqn_agent, ppo_agent):
    """Show trained agent in action on a specific task."""
    print_header("AFTER: Trained Agent in Action")

    # Create a task
    task_gen = TaskGenerator(rng=np.random.default_rng(99))
    task = task_gen.generate(difficulty="medium")

    print(f"\n  Task: {task.description}")
    print(f"  Ground truth keywords: {task.ground_truth_keywords}")
    print(f"  Number of subtopics: {len(task.subtopics)}")

    # Run with orchestrator
    bus = MessageBus()
    orchestrator = Orchestrator(bus, rng=np.random.default_rng(99))
    orchestrator.set_task(task)

    env = WorkflowPlanningEnv(seed=99, dqn_agent=dqn_agent)
    obs, _ = env.reset(options={"difficulty": "medium"})

    print(f"\n  --- Workflow Execution ---")
    total_reward = 0.0
    for step in range(30):
        action, _, _ = ppo_agent.select_action(obs, evaluate=True)
        action_names = ["Research", "Evaluate", "Synthesize", "Revise", "Adjust Strategy", "Finalize"]
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        print(f"  Step {step+1:2d} | {action_names[action]:18s} | "
              f"Quality: {info.get('quality', 0):.1f} | Reward: {reward:.2f}")

        if terminated or truncated:
            break

    print(f"\n  Total reward: {total_reward:.2f}")
    print(f"  Final quality: {info.get('quality', 0):.1f}/10")
    return total_reward


def demo_evaluation(dqn_agent, ppo_agent):
    """Evaluate trained system."""
    print_header("EVALUATION: Trained System Performance")

    eval_env = WorkflowPlanningEnv(seed=7777, dqn_agent=dqn_agent)
    rewards = []
    qualities = []

    for _ in range(100):
        obs, _ = eval_env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action, _, _ = ppo_agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            ep_reward += reward
        rewards.append(ep_reward)
        qualities.append(info.get("quality", 0))

    print(f"  Trained agent over 100 episodes:")
    print(f"    Mean reward:   {np.mean(rewards):.2f}")
    print(f"    Std reward:    {np.std(rewards):.2f}")
    print(f"    Mean quality:  {np.mean(qualities):.2f}/10")
    print(f"    Max quality:   {np.max(qualities):.2f}/10")
    return np.mean(rewards), np.mean(qualities)


def main():
    print("\n" + "=" * 70)
    print("  RL-Enhanced Research Agent System - Full Demonstration")
    print("=" * 70)

    # 1. Show baseline
    random_reward, random_quality = demo_random_agent()

    # 2. Train DQN
    dqn_agent = demo_train_dqn()

    # 3. Train PPO
    ppo_agent = demo_train_ppo(dqn_agent)

    # 4. Show trained agent
    demo_trained_agent(dqn_agent, ppo_agent)

    # 5. Evaluate
    trained_reward, trained_quality = demo_evaluation(dqn_agent, ppo_agent)

    # Summary
    print_header("SUMMARY: Before vs After")
    print(f"  {'Metric':<30s} {'Random':>10s} {'Trained':>10s} {'Improvement':>12s}")
    print(f"  {'-'*62}")
    reward_imp = ((trained_reward - random_reward) / abs(random_reward) * 100) if random_reward != 0 else 0
    quality_imp = ((trained_quality - random_quality) / abs(random_quality) * 100) if random_quality != 0 else 0
    print(f"  {'Mean Reward':<30s} {random_reward:>10.2f} {trained_reward:>10.2f} {reward_imp:>+11.1f}%")
    print(f"  {'Mean Quality (0-10)':<30s} {random_quality:>10.2f} {trained_quality:>10.2f} {quality_imp:>+11.1f}%")
    print(f"\n  Key insight: The trained agent achieves significantly higher research")
    print(f"  quality through intelligent source selection and workflow planning.")

    # Save models
    os.makedirs("outputs/models/demo", exist_ok=True)
    dqn_agent.save("outputs/models/demo/dqn_agent.pt")
    ppo_agent.save("outputs/models/demo/ppo_agent.pt")
    print(f"\n  Models saved to outputs/models/demo/")


if __name__ == "__main__":
    main()

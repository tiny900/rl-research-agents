"""Experiment: Ablation studies - DQN only, PPO only, combined."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import tqdm

from environments.source_selection_env import SourceSelectionEnv
from environments.workflow_planning_env import WorkflowPlanningEnv
from rl.dqn.agent import DQNAgent
from rl.ppo.agent import PPOAgent


def train_and_eval_dqn_only(num_episodes=2000, eval_episodes=100, seed=42):
    """DQN only: optimized source selection, fixed workflow."""
    env = SourceSelectionEnv(seed=seed)
    agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
    )
    agent.rng = np.random.default_rng(seed)

    train_rewards = []
    for ep in tqdm(range(num_episodes), desc="DQN-only Training"):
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
        train_rewards.append(ep_reward)

    # Evaluate
    eval_env = SourceSelectionEnv(seed=seed + 5000)
    eval_rewards = []
    for _ in range(eval_episodes):
        obs, _ = eval_env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            ep_reward += reward
        eval_rewards.append(ep_reward)

    return train_rewards, eval_rewards


def train_and_eval_ppo_only(num_updates=200, rollout_steps=256, eval_episodes=100, seed=42):
    """PPO only: optimized workflow, random source selection."""
    env = WorkflowPlanningEnv(seed=seed, dqn_agent=None)  # No DQN = random source
    agent = PPOAgent(
        state_dim=WorkflowPlanningEnv.STATE_DIM,
        num_actions=WorkflowPlanningEnv.NUM_ACTIONS,
    )

    train_rewards = []
    obs, _ = env.reset()
    episode_reward = 0.0

    for update in tqdm(range(num_updates), desc="PPO-only Training"):
        for _ in range(rollout_steps):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, done, log_prob, value)
            obs = next_obs
            episode_reward += reward
            if done:
                train_rewards.append(episode_reward)
                obs, _ = env.reset()
                episode_reward = 0.0

        with torch.no_grad():
            next_value = agent.network.get_value(torch.FloatTensor(obs).unsqueeze(0)).item()
        agent.update(next_value)

    # Evaluate
    eval_env = WorkflowPlanningEnv(seed=seed + 5000, dqn_agent=None)
    eval_rewards = []
    for _ in range(eval_episodes):
        obs, _ = eval_env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action, _, _ = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            ep_reward += reward
        eval_rewards.append(ep_reward)

    return train_rewards, eval_rewards


def main():
    print("=" * 60)
    print("Ablation Studies")
    print("=" * 60)

    print("\n--- DQN Only ---")
    dqn_train, dqn_eval = train_and_eval_dqn_only()
    print(f"  DQN-only eval: mean={np.mean(dqn_eval):.2f}, std={np.std(dqn_eval):.2f}")

    print("\n--- PPO Only ---")
    ppo_train, ppo_eval = train_and_eval_ppo_only()
    print(f"  PPO-only eval: mean={np.mean(ppo_eval):.2f}, std={np.std(ppo_eval):.2f}")

    # Save
    os.makedirs("outputs/logs", exist_ok=True)
    np.savez(
        "outputs/logs/ablation_results.npz",
        dqn_only_train=np.array(dqn_train),
        dqn_only_eval=np.array(dqn_eval),
        ppo_only_train=np.array(ppo_train),
        ppo_only_eval=np.array(ppo_eval),
    )
    print("\nResults saved to outputs/logs/ablation_results.npz")


if __name__ == "__main__":
    main()

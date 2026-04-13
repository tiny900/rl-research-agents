"""Experiment: Combined DQN + PPO end-to-end training."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from tqdm import tqdm

from environments.source_selection_env import SourceSelectionEnv
from environments.workflow_planning_env import WorkflowPlanningEnv
from rl.dqn.agent import DQNAgent
from rl.ppo.agent import PPOAgent
import torch


def train_combined(
    dqn_episodes: int = 3000,
    ppo_updates: int = 300,
    ppo_rollout_steps: int = 256,
    eval_episodes: int = 20,
    seed: int = 42,
    save_dir: str = "outputs/models/combined",
):
    """Train DQN first, then PPO with trained DQN, then fine-tune together."""
    print("\n=== Phase 1: Pre-train DQN on source selection ===")

    # Phase 1: Train DQN
    source_env = SourceSelectionEnv(seed=seed)
    dqn_agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
    )
    dqn_agent.rng = np.random.default_rng(seed)

    dqn_rewards = []
    for ep in tqdm(range(dqn_episodes), desc="DQN Pre-training"):
        obs, _ = source_env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action = dqn_agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = source_env.step(action)
            done = terminated or truncated
            dqn_agent.store_transition(obs, action, reward, next_obs, done)
            dqn_agent.train_step()
            obs = next_obs
            ep_reward += reward
        dqn_rewards.append(ep_reward)

    print(f"DQN mean reward (last 100): {np.mean(dqn_rewards[-100:]):.2f}")

    print("\n=== Phase 2: Train PPO with trained DQN ===")

    # Phase 2: Train PPO with DQN
    workflow_env = WorkflowPlanningEnv(seed=seed, dqn_agent=dqn_agent)
    ppo_agent = PPOAgent(
        state_dim=WorkflowPlanningEnv.STATE_DIM,
        num_actions=WorkflowPlanningEnv.NUM_ACTIONS,
    )

    ppo_rewards = []
    obs, _ = workflow_env.reset()
    episode_reward = 0.0

    for update in tqdm(range(ppo_updates), desc="PPO Training"):
        for _ in range(ppo_rollout_steps):
            action, log_prob, value = ppo_agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = workflow_env.step(action)
            done = terminated or truncated
            ppo_agent.store_transition(obs, action, reward, done, log_prob, value)
            obs = next_obs
            episode_reward += reward
            if done:
                ppo_rewards.append(episode_reward)
                obs, _ = workflow_env.reset()
                episode_reward = 0.0

        with torch.no_grad():
            next_value = ppo_agent.network.get_value(
                torch.FloatTensor(obs).unsqueeze(0)
            ).item()
        ppo_agent.update(next_value)

    if ppo_rewards:
        print(f"PPO mean reward (last 50): {np.mean(ppo_rewards[-50:]):.2f}")

    # Evaluation
    print("\n=== Evaluation ===")
    eval_env = WorkflowPlanningEnv(seed=seed + 2000, dqn_agent=dqn_agent)
    eval_rewards = []
    for _ in range(eval_episodes):
        obs, _ = eval_env.reset()
        ep_reward = 0.0
        done = False
        while not done:
            action, _, _ = ppo_agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            ep_reward += reward
        eval_rewards.append(ep_reward)

    print(f"Combined eval reward: {np.mean(eval_rewards):.2f} +/- {np.std(eval_rewards):.2f}")

    # Save
    os.makedirs(save_dir, exist_ok=True)
    dqn_agent.save(os.path.join(save_dir, "dqn_agent.pt"))
    ppo_agent.save(os.path.join(save_dir, "ppo_agent.pt"))

    os.makedirs("outputs/logs", exist_ok=True)
    np.savez(
        "outputs/logs/combined_results.npz",
        dqn_rewards=np.array(dqn_rewards),
        ppo_rewards=np.array(ppo_rewards),
        eval_rewards=np.array(eval_rewards),
    )

    return {
        "dqn_agent": dqn_agent,
        "ppo_agent": ppo_agent,
        "dqn_rewards": dqn_rewards,
        "ppo_rewards": ppo_rewards,
        "eval_rewards": eval_rewards,
    }


def main():
    print("=" * 60)
    print("Combined DQN + PPO Training")
    print("=" * 60)

    seeds = [42, 123, 456]
    all_eval_rewards = []

    for seed in seeds:
        print(f"\n{'='*40} Seed {seed} {'='*40}")
        result = train_combined(seed=seed, save_dir=f"outputs/models/combined_seed{seed}")
        all_eval_rewards.append(result["eval_rewards"])

    print("\n" + "=" * 60)
    print("Overall Results:")
    all_flat = [r for rewards in all_eval_rewards for r in rewards]
    print(f"  Mean: {np.mean(all_flat):.2f}, Std: {np.std(all_flat):.2f}")


if __name__ == "__main__":
    main()

"""PPO Training Loop."""

import os
import numpy as np
import torch
from tqdm import tqdm

from .agent import PPOAgent
from environments.workflow_planning_env import WorkflowPlanningEnv


def train_ppo(
    num_updates: int = 3000,
    rollout_steps: int = 2048,
    eval_freq: int = 20,
    eval_episodes: int = 20,
    config: dict | None = None,
    seed: int = 42,
    save_dir: str = "outputs/models",
    dqn_agent=None,
    log_callback=None,
) -> dict:
    """Train a PPO agent on the workflow planning environment.

    Returns:
        Training history dict.
    """
    config = config or {}

    env = WorkflowPlanningEnv(config=config, seed=seed, dqn_agent=dqn_agent)
    eval_env = WorkflowPlanningEnv(config=config, seed=seed + 1000, dqn_agent=dqn_agent)

    agent = PPOAgent(
        state_dim=WorkflowPlanningEnv.STATE_DIM,
        num_actions=WorkflowPlanningEnv.NUM_ACTIONS,
        hidden_dim=config.get("hidden_dim", 128),
        lr=config.get("lr", 3e-4),
        gamma=config.get("gamma", 0.99),
        gae_lambda=config.get("gae_lambda", 0.95),
        clip_ratio=config.get("clip_ratio", 0.2),
        entropy_coeff=config.get("entropy_coeff", 0.01),
        value_loss_coeff=config.get("value_loss_coeff", 0.5),
        max_grad_norm=config.get("max_grad_norm", 0.5),
        ppo_epochs=config.get("ppo_epochs", 4),
        batch_size=config.get("batch_size", 32),
    )

    history = {
        "episode_rewards": [],
        "eval_rewards": [],
        "policy_losses": [],
        "value_losses": [],
        "entropies": [],
        "eval_episodes": [],
        "action_distributions": [],
    }

    obs, _ = env.reset()
    episode_reward = 0.0
    episode_count = 0

    for update in tqdm(range(num_updates), desc="PPO Training"):
        # Collect rollout
        for _ in range(rollout_steps):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(obs, action, reward, done, log_prob, value)
            obs = next_obs
            episode_reward += reward

            if done:
                history["episode_rewards"].append(episode_reward)
                episode_count += 1

                # Track action distribution periodically
                if episode_count % 50 == 0:
                    sample_obs, _ = eval_env.reset()
                    probs = agent.get_action_probs(sample_obs)
                    history["action_distributions"].append({
                        "episode": episode_count,
                        "probs": probs.tolist(),
                    })

                obs, _ = env.reset()
                episode_reward = 0.0

        # Compute next value for GAE
        with torch.no_grad():
            state_t = torch.FloatTensor(obs).unsqueeze(0)
            next_value = agent.network.get_value(state_t).item()

        # PPO update
        update_stats = agent.update(next_value)
        if update_stats:
            history["policy_losses"].append(update_stats["policy_loss"])
            history["value_losses"].append(update_stats["value_loss"])
            history["entropies"].append(update_stats["entropy"])

        # Evaluation
        if (update + 1) % eval_freq == 0:
            eval_rewards = []
            for _ in range(eval_episodes):
                eval_obs, _ = eval_env.reset()
                ep_reward = 0.0
                done = False
                while not done:
                    action, _, _ = agent.select_action(eval_obs, evaluate=True)
                    eval_obs, reward, terminated, truncated, _ = eval_env.step(action)
                    done = terminated or truncated
                    ep_reward += reward
                eval_rewards.append(ep_reward)

            mean_eval = np.mean(eval_rewards)
            history["eval_rewards"].append(mean_eval)
            history["eval_episodes"].append(update + 1)

            if log_callback:
                log_callback(update + 1, mean_eval, update_stats.get("entropy", 0))

    # Save model
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, "ppo_agent.pt"))

    return {"agent": agent, "history": history}

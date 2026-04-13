"""DQN Training Loop."""

import os
import numpy as np
from tqdm import tqdm

from .agent import DQNAgent
from environments.source_selection_env import SourceSelectionEnv


def train_dqn(
    num_episodes: int = 5000,
    eval_freq: int = 50,
    eval_episodes: int = 20,
    config: dict | None = None,
    seed: int = 42,
    save_dir: str = "outputs/models",
    log_callback=None,
) -> dict:
    """Train a DQN agent on the source selection environment.

    Returns:
        Training history dict with rewards, losses, etc.
    """
    config = config or {}
    rng = np.random.default_rng(seed)

    env = SourceSelectionEnv(config=config, seed=seed)
    eval_env = SourceSelectionEnv(config=config, seed=seed + 1000)

    agent = DQNAgent(
        state_dim=SourceSelectionEnv.STATE_DIM,
        num_actions=SourceSelectionEnv.NUM_ACTIONS,
        hidden_dim=config.get("hidden_dim", 128),
        lr=config.get("lr", 1e-3),
        gamma=config.get("gamma", 0.99),
        epsilon_start=config.get("epsilon_start", 1.0),
        epsilon_end=config.get("epsilon_end", 0.05),
        epsilon_decay_steps=config.get("epsilon_decay_steps", 5000),
        batch_size=config.get("batch_size", 64),
        buffer_size=config.get("replay_buffer_size", 50000),
        target_update_freq=config.get("target_update_freq", 500),
        double_dqn=config.get("double_dqn", True),
    )
    agent.rng = rng

    history = {
        "episode_rewards": [],
        "eval_rewards": [],
        "losses": [],
        "epsilons": [],
        "eval_episodes": [],
        "action_distributions": [],
    }

    for episode in tqdm(range(num_episodes), desc="DQN Training"):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_actions = []
        done = False

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(obs, action, reward, next_obs, done)
            loss = agent.train_step()

            if loss is not None:
                history["losses"].append(loss)

            obs = next_obs
            episode_reward += reward
            episode_actions.append(action)

        history["episode_rewards"].append(episode_reward)
        history["epsilons"].append(agent.epsilon)

        # Track action distribution every 100 episodes
        if episode % 100 == 0:
            action_counts = np.bincount(episode_actions, minlength=SourceSelectionEnv.NUM_ACTIONS)
            history["action_distributions"].append({
                "episode": episode,
                "counts": action_counts.tolist(),
            })

        # Evaluation
        if (episode + 1) % eval_freq == 0:
            eval_rewards = []
            for _ in range(eval_episodes):
                obs, _ = eval_env.reset()
                ep_reward = 0.0
                done = False
                while not done:
                    action = agent.select_action(obs, evaluate=True)
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    done = terminated or truncated
                    ep_reward += reward
                eval_rewards.append(ep_reward)

            mean_eval = np.mean(eval_rewards)
            history["eval_rewards"].append(mean_eval)
            history["eval_episodes"].append(episode + 1)

            if log_callback:
                log_callback(episode + 1, mean_eval, agent.epsilon)

    # Save model
    os.makedirs(save_dir, exist_ok=True)
    agent.save(os.path.join(save_dir, "dqn_agent.pt"))

    return {"agent": agent, "history": history}

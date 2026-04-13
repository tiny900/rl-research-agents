"""Global configuration for the RL Research Agents system."""

from pydantic import BaseModel


class DQNConfig(BaseModel):
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000
    batch_size: int = 64
    replay_buffer_size: int = 50000
    target_update_freq: int = 500
    hidden_dim: int = 128
    num_episodes: int = 5000
    eval_freq: int = 50
    double_dqn: bool = True


class PPOConfig(BaseModel):
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    batch_size: int = 32
    rollout_steps: int = 2048
    hidden_dim: int = 128
    num_updates: int = 3000
    eval_freq: int = 20


class EnvConfig(BaseModel):
    num_sources: int = 8
    max_steps_source_selection: int = 20
    max_steps_workflow: int = 30
    num_topic_categories: int = 5
    task_difficulties: list[str] = ["simple", "medium", "complex"]
    source_cost_range: tuple[float, float] = (0.01, 0.1)
    relevance_reward_weight: float = 1.0
    novelty_reward_weight: float = 0.5
    cost_penalty_weight: float = 0.3
    time_penalty_weight: float = 0.05
    terminal_quality_weight: float = 2.0


class Settings(BaseModel):
    dqn: DQNConfig = DQNConfig()
    ppo: PPOConfig = PPOConfig()
    env: EnvConfig = EnvConfig()
    seed: int = 42
    device: str = "cpu"
    output_dir: str = "outputs"
    log_dir: str = "outputs/logs"
    model_dir: str = "outputs/models"
    plot_dir: str = "outputs/plots"

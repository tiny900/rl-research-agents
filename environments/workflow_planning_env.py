"""Workflow Planning Environment: Gymnasium env for PPO-based orchestration."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .task_generator import TaskGenerator, ResearchTask
from .reward import RewardCalculator
from agents.base_agent import MessageBus
from agents.orchestrator import Orchestrator


class WorkflowPlanningEnv(gym.Env):
    """Gymnasium environment for training PPO on workflow orchestration.

    The Orchestrator decides which agent to activate and when, learning
    the optimal research workflow sequence.

    State space (~23 dims):
        - Topic onehot (5) + complexity (1) + deadline_pressure (1)
        - Phase progress: research (1), evaluation (1), synthesis (1)
        - Quality signals: quality (1), coverage (1), revisions (1)
        - Resources: steps_used (1), steps_remaining (1), cost (1)
        - Strategy (1)
        - Last actions onehot (6)

    Action space (6 discrete):
        0: Assign Researcher
        1: Assign Evaluator
        2: Assign Synthesizer
        3: Request revision
        4: Adjust strategy
        5: Finalize and submit
    """

    metadata = {"render_modes": ["human"]}

    NUM_ACTIONS = 6
    STATE_DIM = 23

    def __init__(self, config=None, seed=None, dqn_agent=None):
        super().__init__()

        self.rng = np.random.default_rng(seed)
        self.config = config or {}
        self.max_steps = self.config.get("max_steps", 30)

        self.action_space = spaces.Discrete(self.NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.STATE_DIM,), dtype=np.float32
        )

        self.task_generator = TaskGenerator(rng=self.rng)
        self.reward_calculator = RewardCalculator(
            time_weight=self.config.get("time_weight", 0.05),
            terminal_quality_weight=self.config.get("terminal_quality_weight", 2.0),
        )

        # Agent system
        self.bus = MessageBus()
        self.orchestrator = Orchestrator(self.bus, rng=self.rng)

        # Optional: trained DQN agent for source selection
        self.dqn_agent = dqn_agent

        # Episode state
        self.task: ResearchTask | None = None
        self.step_count = 0
        self.episode_reward = 0.0

    def set_dqn_agent(self, dqn_agent):
        """Set a trained DQN agent for source selection decisions."""
        self.dqn_agent = dqn_agent

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        difficulty = options.get("difficulty") if options else None
        self.task = self.task_generator.generate(difficulty=difficulty)
        self.orchestrator.reset()
        self.orchestrator.set_task(self.task)
        self.step_count = 0
        self.episode_reward = 0.0

        return self._get_obs(), {"task": self.task.description}

    def step(self, action: int):
        assert self.task is not None, "Must call reset() before step()"

        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        # Get DQN action if researcher is being assigned
        dqn_action = None
        if action in (0, 3) and self.dqn_agent is not None:
            # Get source selection observation
            source_obs = self._get_source_selection_obs()
            dqn_action = self.dqn_agent.select_action(source_obs, evaluate=True)
        elif action in (0, 3):
            # Random source selection if no DQN agent
            dqn_action = int(self.rng.integers(0, 8))

        # Execute workflow action
        result = self.orchestrator.act(action=action, dqn_action=dqn_action)
        terminated = result.get("done", False)

        # Compute reward
        if not terminated and not truncated:
            reward = self.reward_calculator.workflow_step_reward(
                quality_delta=result["quality_delta"] / 10.0,
            )
        else:
            # Terminal reward
            final_quality = self.orchestrator.current_quality / 10.0
            reward = self.reward_calculator.workflow_terminal_reward(
                final_quality=final_quality,
                steps_used=self.step_count,
                max_steps=self.max_steps,
                num_revisions=self.orchestrator.num_revisions,
            )
            terminated = True

        self.episode_reward += reward
        obs = self._get_obs()

        info = {
            "action_type": result["action_type"],
            "quality": self.orchestrator.current_quality,
            "step_reward": reward,
            "episode_reward": self.episode_reward,
            "steps_used": self.step_count,
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Get observation from orchestrator state."""
        if self.orchestrator.current_task is None:
            return np.zeros(self.STATE_DIM, dtype=np.float32)
        features = self.orchestrator.get_state_features()
        # Pad or truncate to STATE_DIM
        obs = np.zeros(self.STATE_DIM, dtype=np.float32)
        obs[:min(len(features), self.STATE_DIM)] = features[:self.STATE_DIM]
        return obs

    def _get_source_selection_obs(self) -> np.ndarray:
        """Build an observation vector compatible with the DQN source selection env."""
        from .source_selection_env import SourceSelectionEnv
        obs = np.zeros(SourceSelectionEnv.STATE_DIM, dtype=np.float32)

        task = self.task
        if task is None:
            return obs

        idx = 0
        obs[task.topic] = 1.0
        idx = 5

        complexity_map = {"simple": 0.2, "medium": 0.5, "complex": 1.0}
        obs[idx] = complexity_map.get(task.difficulty, 0.5)
        idx += 1
        obs[idx] = 1.0 - self.step_count / self.max_steps
        idx += 1
        obs[idx] = max(0.0, 1.0 - self.orchestrator.researcher.total_cost)
        idx += 1

        # Knowledge state
        all_kws = set()
        for kw_list in self.orchestrator.researcher.collected_keywords:
            all_kws.update(kw_list)
        gt = task.ground_truth_keywords
        coverage = len(all_kws & gt) / max(len(gt), 1)
        accuracy = len(all_kws & gt) / max(len(all_kws), 1) if all_kws else 0
        obs[idx] = coverage
        obs[idx + 1] = accuracy
        num_sources = len(self.orchestrator.researcher.sources_used)
        obs[idx + 2] = num_sources / 8.0
        obs[idx + 3] = num_sources / 8.0
        idx += 4

        for finding in self.orchestrator.researcher.collected_findings:
            sid = finding["source_id"]
            if sid < 8:
                obs[idx + sid * 2] = 1.0
                obs[idx + sid * 2 + 1] = finding["reliability"]

        return obs

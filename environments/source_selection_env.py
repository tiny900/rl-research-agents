"""Source Selection Environment: Gymnasium env for DQN-based source/tool selection."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .task_generator import TaskGenerator, ResearchTask
from .reward import RewardCalculator
from agents.base_agent import MessageBus
from agents.researcher import ResearcherAgent
from agents.evaluator import EvaluatorAgent
from tools.text_processor import TextProcessor


class SourceSelectionEnv(gym.Env):
    """Gymnasium environment for training DQN on source/tool selection.

    The agent (Researcher) must decide which information source or tool
    to query at each step to maximize research quality while minimizing cost.

    State space (~30 dims):
        - Task embedding: topic_onehot(5) + complexity(1) + time_remaining(1) + budget_remaining(1)
        - Knowledge state: coverage(1) + confidence(1) + num_sources_queried(1) + source_diversity(1)
        - Per-source features: was_queried(8) + estimated_reliability(8)
        - Last action result: relevance(1) + quality(1)

    Action space (12 discrete):
        0-7: Query source 0-7
        8: Use text processor
        9: Use citation analyzer
        10: Synthesize findings
        11: Stop research
    """

    metadata = {"render_modes": ["human"]}

    NUM_ACTIONS = 12
    STATE_DIM = 30

    def __init__(self, config=None, seed=None):
        super().__init__()

        self.rng = np.random.default_rng(seed)
        self.config = config or {}

        self.max_steps = self.config.get("max_steps", 20)
        self.num_sources = self.config.get("num_sources", 8)

        self.action_space = spaces.Discrete(self.NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.STATE_DIM,), dtype=np.float32
        )

        self.task_generator = TaskGenerator(rng=self.rng)
        self.reward_calculator = RewardCalculator(
            relevance_weight=self.config.get("relevance_weight", 1.0),
            novelty_weight=self.config.get("novelty_weight", 0.5),
            cost_weight=self.config.get("cost_weight", 0.3),
            time_weight=self.config.get("time_weight", 0.05),
            terminal_quality_weight=self.config.get("terminal_quality_weight", 2.0),
        )

        # Agent components
        self.bus = MessageBus()
        self.researcher = ResearcherAgent(self.bus, rng=self.rng)
        self.evaluator = EvaluatorAgent(self.bus, rng=self.rng)
        self.text_processor = TextProcessor(rng=self.rng)

        # Episode state
        self.task: ResearchTask | None = None
        self.step_count = 0
        self.last_relevance = 0.0
        self.last_quality = 0.0
        self.episode_reward = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        difficulty = options.get("difficulty") if options else None
        self.task = self.task_generator.generate(difficulty=difficulty)
        self.researcher.reset()
        self.bus.clear()
        self.step_count = 0
        self.last_relevance = 0.0
        self.last_quality = 0.0
        self.episode_reward = 0.0

        return self._get_obs(), {"task": self.task.description}

    def step(self, action: int):
        assert self.task is not None, "Must call reset() before step()"

        self.step_count += 1
        truncated = self.step_count >= self.task.max_steps

        # Execute action via researcher
        result = self.researcher.act(
            action=action,
            task_topic=self.task.topic,
            task_subtopics=self.task.subtopics,
            ground_truth_keywords=self.task.ground_truth_keywords,
            ground_truth_facts=self.task.ground_truth_facts,
        )

        # Handle text processor action
        if action == 8 and self.researcher.collected_keywords:
            redundancy = self.text_processor.detect_redundancy(
                self.researcher.collected_keywords[-1] if self.researcher.collected_keywords else [],
                self.researcher.collected_keywords[:-1] if len(self.researcher.collected_keywords) > 1 else [],
            )
            result["novelty"] = redundancy.output["novelty_score"]

        # Compute step reward
        terminated = result.get("done", False) or (action == 11)

        if not terminated and not truncated:
            reward = self.reward_calculator.source_selection_step_reward(
                relevance_gain=result["relevance"],
                novelty_score=result["novelty"],
                query_cost=result["cost"],
            )
        else:
            # Terminal reward
            all_kws = set()
            for kw_list in self.researcher.collected_keywords:
                all_kws.update(kw_list)

            coverage = self.reward_calculator.compute_coverage(all_kws, self.task.ground_truth_keywords)
            accuracy = self.reward_calculator.compute_accuracy(all_kws, self.task.ground_truth_keywords)
            diversity = self.reward_calculator.compute_source_diversity(
                self.researcher.sources_used, self.num_sources
            )

            reward = self.reward_calculator.source_selection_terminal_reward(
                coverage=coverage, accuracy=accuracy, source_diversity=diversity,
            )
            terminated = True

        self.last_relevance = result["relevance"]
        self.last_quality = self.evaluator.quick_evaluate(
            self.researcher.collected_keywords, self.task.ground_truth_keywords
        )
        self.episode_reward += reward

        obs = self._get_obs()
        info = {
            "action_type": result["action_type"],
            "step_reward": reward,
            "episode_reward": self.episode_reward,
            "cost": result["cost"],
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Construct the observation vector."""
        obs = np.zeros(self.STATE_DIM, dtype=np.float32)
        if self.task is None:
            return obs

        idx = 0

        # Task embedding: topic onehot (5)
        obs[self.task.topic] = 1.0
        idx = 5

        # Complexity (1)
        complexity_map = {"simple": 0.2, "medium": 0.5, "complex": 1.0}
        obs[idx] = complexity_map.get(self.task.difficulty, 0.5)
        idx += 1

        # Time remaining (1)
        obs[idx] = 1.0 - self.step_count / self.task.max_steps
        idx += 1

        # Budget remaining (1)
        obs[idx] = max(0.0, 1.0 - self.researcher.total_cost)
        idx += 1

        # Knowledge state (4)
        all_kws = set()
        for kw_list in self.researcher.collected_keywords:
            all_kws.update(kw_list)
        coverage = len(all_kws & self.task.ground_truth_keywords) / max(len(self.task.ground_truth_keywords), 1)
        accuracy = len(all_kws & self.task.ground_truth_keywords) / max(len(all_kws), 1) if all_kws else 0
        obs[idx] = coverage
        obs[idx + 1] = accuracy
        obs[idx + 2] = len(self.researcher.sources_used) / self.num_sources
        obs[idx + 3] = len(self.researcher.sources_used) / self.num_sources
        idx += 4

        # Per-source features: was_queried + reliability (16)
        for finding in self.researcher.collected_findings:
            sid = finding["source_id"]
            if sid < self.num_sources:
                obs[idx + sid * 2] = 1.0
                obs[idx + sid * 2 + 1] = finding["reliability"]
        idx += self.num_sources * 2

        # Last action result (2)
        obs[idx] = self.last_relevance
        obs[idx + 1] = self.last_quality

        return obs

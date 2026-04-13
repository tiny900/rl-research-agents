"""Tests for Gymnasium environments."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from environments.source_selection_env import SourceSelectionEnv
from environments.workflow_planning_env import WorkflowPlanningEnv
from environments.task_generator import TaskGenerator
from environments.reward import RewardCalculator


class TestTaskGenerator:
    def test_generate_task(self):
        gen = TaskGenerator(rng=np.random.default_rng(42))
        task = gen.generate()
        assert task.topic in range(5)
        assert task.difficulty in ["simple", "medium", "complex"]
        assert len(task.ground_truth_keywords) > 0

    def test_difficulty_levels(self):
        gen = TaskGenerator(rng=np.random.default_rng(42))
        simple = gen.generate("simple")
        complex_ = gen.generate("complex")
        assert len(simple.subtopics) < len(complex_.subtopics)
        assert simple.max_steps < complex_.max_steps


class TestRewardCalculator:
    def test_step_reward(self):
        calc = RewardCalculator()
        reward = calc.source_selection_step_reward(0.5, 0.3, 0.05)
        assert isinstance(reward, float)

    def test_coverage_computation(self):
        assert RewardCalculator.compute_coverage({"a", "b"}, {"a", "b", "c"}) == pytest.approx(2/3)
        assert RewardCalculator.compute_coverage(set(), {"a"}) == 0.0

    def test_accuracy_computation(self):
        assert RewardCalculator.compute_accuracy({"a", "b", "noise"}, {"a", "b"}) == pytest.approx(2/3)


class TestSourceSelectionEnv:
    def test_reset(self):
        env = SourceSelectionEnv(seed=42)
        obs, info = env.reset()
        assert obs.shape == (SourceSelectionEnv.STATE_DIM,)
        assert "task" in info

    def test_step(self):
        env = SourceSelectionEnv(seed=42)
        obs, _ = env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.shape == (SourceSelectionEnv.STATE_DIM,)
        assert isinstance(reward, float)

    def test_episode_completes(self):
        env = SourceSelectionEnv(seed=42)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(0)
            done = terminated or truncated
            steps += 1
        assert steps > 0

    def test_stop_action_terminates(self):
        env = SourceSelectionEnv(seed=42)
        env.reset()
        _, _, terminated, _, _ = env.step(11)  # Stop action
        assert terminated


class TestWorkflowPlanningEnv:
    def test_reset(self):
        env = WorkflowPlanningEnv(seed=42)
        obs, info = env.reset()
        assert obs.shape == (WorkflowPlanningEnv.STATE_DIM,)

    def test_step(self):
        env = WorkflowPlanningEnv(seed=42)
        obs, _ = env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert isinstance(reward, float)

    def test_finalize_terminates(self):
        env = WorkflowPlanningEnv(seed=42)
        env.reset()
        _, _, terminated, _, _ = env.step(5)  # Finalize
        assert terminated


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

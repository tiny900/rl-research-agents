"""Reward Calculator: Modular reward functions for RL environments."""

import numpy as np


class RewardCalculator:
    """Computes rewards for the source selection and workflow planning environments."""

    def __init__(
        self,
        relevance_weight: float = 1.0,
        novelty_weight: float = 0.5,
        cost_weight: float = 0.5,
        time_weight: float = 0.1,
        terminal_quality_weight: float = 2.0,
    ):
        self.relevance_weight = relevance_weight
        self.novelty_weight = novelty_weight
        self.cost_weight = cost_weight
        self.time_weight = time_weight
        self.terminal_quality_weight = terminal_quality_weight

    def source_selection_step_reward(
        self,
        relevance_gain: float,
        novelty_score: float,
        query_cost: float,
    ) -> float:
        """Step reward for source selection environment."""
        reward = (
            self.relevance_weight * relevance_gain
            + self.novelty_weight * novelty_score
            - self.cost_weight * query_cost
            - self.time_weight
        )
        return reward

    def source_selection_terminal_reward(
        self,
        coverage: float,
        accuracy: float,
        source_diversity: float,
    ) -> float:
        """Terminal reward based on final research quality.

        Accuracy is weighted heavily to penalize noise accumulation,
        ensuring agents that query selectively outperform brute-force approaches.
        """
        quality = 0.3 * coverage + 0.5 * accuracy + 0.2 * source_diversity
        return self.terminal_quality_weight * quality * 10  # Scale to 0-20

    def workflow_step_reward(
        self,
        quality_delta: float,
        efficiency_bonus: float = 0.0,
    ) -> float:
        """Step reward for workflow planning."""
        return -self.time_weight + 0.5 * quality_delta + efficiency_bonus

    def workflow_terminal_reward(
        self,
        final_quality: float,
        steps_used: int,
        max_steps: int,
        num_revisions: int,
    ) -> float:
        """Terminal reward for workflow planning."""
        efficiency = (max_steps - steps_used) / max_steps
        revision_penalty = max(0, num_revisions - 2) * 0.5  # Allow 2 free revisions

        reward = (
            self.terminal_quality_weight * final_quality * 5  # 0-10
            + 2.0 * efficiency
            - revision_penalty
        )
        return reward

    @staticmethod
    def compute_coverage(found_keywords: set[str], ground_truth: set[str]) -> float:
        """Fraction of ground truth keywords found."""
        if not ground_truth:
            return 0.0
        return len(found_keywords & ground_truth) / len(ground_truth)

    @staticmethod
    def compute_accuracy(found_keywords: set[str], ground_truth: set[str]) -> float:
        """Fraction of found keywords that are actually correct."""
        if not found_keywords:
            return 0.0
        return len(found_keywords & ground_truth) / len(found_keywords)

    @staticmethod
    def compute_source_diversity(sources_used: set[int], total_sources: int) -> float:
        """Diversity score based on how many different sources were consulted."""
        return len(sources_used) / max(total_sources, 1)

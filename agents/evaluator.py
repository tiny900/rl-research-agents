"""Evaluator Agent: Scores research findings for quality and reliability."""

import numpy as np
from typing import Any

from .base_agent import BaseAgent, MessageBus
from tools.text_processor import TextProcessor
from tools.citation_analyzer import CitationAnalyzer


class EvaluatorAgent(BaseAgent):
    """Evaluates research findings using rule-based quality metrics.

    Provides the reward signal for the RL system by scoring:
    - Coverage: how many ground truth topics are covered
    - Accuracy: ratio of relevant vs irrelevant information
    - Source diversity: variety of sources consulted
    - Coherence: internal consistency of findings
    """

    def __init__(self, message_bus: MessageBus, rng: np.random.Generator | None = None):
        super().__init__("evaluator", message_bus)
        self.rng = rng or np.random.default_rng()
        self.text_processor = TextProcessor(rng=self.rng)
        self.citation_analyzer = CitationAnalyzer(rng=self.rng)

    def act(self, findings: list[dict[str, Any]], keywords: list[list[str]],
            ground_truth: set[str], num_sources: int = 8) -> dict[str, Any]:
        """Evaluate the quality of collected research findings.

        Returns a comprehensive evaluation report.
        """
        # Flatten all collected keywords
        all_keywords = set()
        for kw_list in keywords:
            all_keywords.update(kw_list)

        # Coverage: what fraction of ground truth was found
        relevant = all_keywords & ground_truth
        coverage = len(relevant) / max(len(ground_truth), 1)

        # Accuracy: what fraction of collected info is actually relevant
        accuracy = len(relevant) / max(len(all_keywords), 1)

        # Source diversity
        unique_sources = set()
        for f in findings:
            unique_sources.add(f["source_id"])
        diversity = len(unique_sources) / num_sources

        # Coherence via citation analysis
        coherence = 0.5  # default
        if len(findings) >= 2:
            analysis = self.citation_analyzer.analyze(findings, ground_truth)
            coherence = 0.3 + 0.7 * (1.0 - len(analysis.conflicts) / max(len(findings), 1))

        # Summarization quality
        summary = self.text_processor.summarize(keywords, ground_truth)
        noise_penalty = summary.output["noise_ratio"] * 0.3

        # Overall quality score (0-10)
        quality = (
            3.0 * coverage
            + 3.0 * accuracy
            + 2.0 * diversity
            + 2.0 * coherence
            - noise_penalty * 10
        )
        quality = float(np.clip(quality, 0.0, 10.0))

        evaluation = {
            "coverage": coverage,
            "accuracy": accuracy,
            "diversity": diversity,
            "coherence": coherence,
            "noise_ratio": summary.output["noise_ratio"],
            "quality_score": quality,
            "num_relevant_keywords": len(relevant),
            "num_total_keywords": len(all_keywords),
            "num_sources_used": len(unique_sources),
        }

        self.send_message("orchestrator", "evaluation_complete", evaluation)
        self.remember(evaluation)

        return evaluation

    def quick_evaluate(self, keywords: list[list[str]], ground_truth: set[str]) -> float:
        """Quick quality estimate without full analysis."""
        all_kws = set()
        for kw_list in keywords:
            all_kws.update(kw_list)
        coverage = len(all_kws & ground_truth) / max(len(ground_truth), 1)
        accuracy = len(all_kws & ground_truth) / max(len(all_kws), 1)
        return (coverage + accuracy) / 2.0

    def reset(self):
        super().reset()

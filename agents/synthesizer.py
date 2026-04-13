"""Synthesizer Agent: Produces final research reports from findings."""

import numpy as np
from typing import Any

from .base_agent import BaseAgent, MessageBus
from tools.text_processor import TextProcessor


class SynthesizerAgent(BaseAgent):
    """Combines evaluated research findings into a coherent report.

    Takes the collected keywords and findings, filters noise,
    and produces a structured research output.
    """

    def __init__(self, message_bus: MessageBus, rng: np.random.Generator | None = None):
        super().__init__("synthesizer", message_bus)
        self.rng = rng or np.random.default_rng()
        self.text_processor = TextProcessor(rng=self.rng)

    def act(self, findings: list[dict[str, Any]], keywords: list[list[str]],
            evaluation: dict[str, Any], ground_truth: set[str]) -> dict[str, Any]:
        """Synthesize findings into a research report.

        Args:
            findings: List of source findings
            keywords: List of keyword lists from each query
            evaluation: Evaluation report from the Evaluator
            ground_truth: Set of ground truth keywords (for quality measurement)

        Returns:
            Synthesis report dict
        """
        # Use text processor to summarize
        summary_result = self.text_processor.summarize(keywords, ground_truth)

        # Filter: keep keywords from high-reliability sources
        filtered_keywords = set()
        for finding in findings:
            if finding["reliability"] > 0.5:
                filtered_keywords.update(finding["keywords"])

        # Compute synthesis quality
        relevant_filtered = filtered_keywords & ground_truth
        synthesis_coverage = len(relevant_filtered) / max(len(ground_truth), 1)
        synthesis_accuracy = len(relevant_filtered) / max(len(filtered_keywords), 1)

        # Determine key findings (most frequently mentioned relevant keywords)
        keyword_freq: dict[str, int] = {}
        for kw_list in keywords:
            for kw in kw_list:
                if kw in ground_truth:
                    keyword_freq[kw] = keyword_freq.get(kw, 0) + 1

        key_findings = sorted(keyword_freq.keys(), key=lambda k: keyword_freq[k], reverse=True)

        # Build report
        report = {
            "title": f"Research Synthesis Report",
            "key_findings": key_findings[:10],
            "total_sources_consulted": len(set(f["source_id"] for f in findings)),
            "synthesis_coverage": synthesis_coverage,
            "synthesis_accuracy": synthesis_accuracy,
            "confidence": (synthesis_coverage + synthesis_accuracy) / 2,
            "summary_stats": summary_result.output,
            "evaluation_quality": evaluation.get("quality_score", 0.0),
            "filtered_keyword_count": len(filtered_keywords),
        }

        self.send_message("orchestrator", "synthesis_complete", report)
        self.remember(report)

        return report

    def reset(self):
        super().reset()

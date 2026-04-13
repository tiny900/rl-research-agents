"""Text Processor Tool: Summarization, similarity, and topic classification."""

import numpy as np
from dataclasses import dataclass


@dataclass
class ProcessingResult:
    operation: str
    output: dict
    cost: float


class TextProcessor:
    """Simulates NLP text processing operations.

    Provides summarization, similarity detection, and topic classification
    using simple keyword-based methods (no LLM required).
    """

    COST = 0.02

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()

    def compute_similarity(self, keywords_a: list[str], keywords_b: list[str]) -> ProcessingResult:
        """Compute Jaccard similarity between two keyword sets."""
        set_a, set_b = set(keywords_a), set(keywords_b)
        if not set_a and not set_b:
            similarity = 0.0
        else:
            intersection = len(set_a & set_b)
            union = len(set_a | set_b)
            similarity = intersection / union if union > 0 else 0.0

        return ProcessingResult(
            operation="similarity",
            output={"similarity": similarity, "common_keywords": list(set_a & set_b)},
            cost=self.COST,
        )

    def classify_topic(self, keywords: list[str], topic_keyword_map: dict[int, set[str]]) -> ProcessingResult:
        """Classify keywords into topic categories."""
        scores = {}
        for topic_id, topic_kws in topic_keyword_map.items():
            overlap = len(set(keywords) & topic_kws)
            scores[topic_id] = overlap / max(len(topic_kws), 1)

        best_topic = max(scores, key=scores.get) if scores else -1
        return ProcessingResult(
            operation="classify",
            output={"topic_scores": scores, "predicted_topic": best_topic},
            cost=self.COST,
        )

    def summarize(self, all_keywords: list[list[str]], ground_truth: set[str]) -> ProcessingResult:
        """Summarize collected findings by computing coverage metrics."""
        flat_keywords = set()
        for kw_list in all_keywords:
            flat_keywords.update(kw_list)

        # Remove noise keywords
        relevant_keywords = flat_keywords & ground_truth
        noise_keywords = flat_keywords - ground_truth

        coverage = len(relevant_keywords) / max(len(ground_truth), 1)
        noise_ratio = len(noise_keywords) / max(len(flat_keywords), 1)

        return ProcessingResult(
            operation="summarize",
            output={
                "total_keywords": len(flat_keywords),
                "relevant_keywords": len(relevant_keywords),
                "coverage": coverage,
                "noise_ratio": noise_ratio,
                "unique_relevant": list(relevant_keywords),
            },
            cost=self.COST,
        )

    def detect_redundancy(self, new_keywords: list[str], existing_keywords: list[list[str]]) -> ProcessingResult:
        """Check if new findings are redundant with existing ones."""
        existing_flat = set()
        for kw_list in existing_keywords:
            existing_flat.update(kw_list)

        new_set = set(new_keywords)
        novel = new_set - existing_flat
        redundant = new_set & existing_flat

        novelty_score = len(novel) / max(len(new_set), 1)
        return ProcessingResult(
            operation="redundancy_check",
            output={
                "novelty_score": novelty_score,
                "novel_keywords": list(novel),
                "redundant_keywords": list(redundant),
            },
            cost=self.COST,
        )

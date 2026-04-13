"""Search Tool: Simulates querying different information sources."""

import numpy as np
from dataclasses import dataclass


@dataclass
class SearchResult:
    source_id: int
    source_name: str
    content_keywords: list[str]
    relevance_score: float
    reliability: float
    cost: float
    is_relevant: bool


class SearchTool:
    """Simulates web/API search across multiple information sources.

    Each source has different characteristics:
    - Reliability: how often the source returns accurate information
    - Cost: computational/time cost of querying
    - Coverage: which topics the source covers well
    """

    SOURCE_PROFILES = [
        {"name": "academic_db", "base_reliability": 0.9, "cost": 0.08, "specialties": [0, 1, 2]},
        {"name": "news_api", "base_reliability": 0.7, "cost": 0.05, "specialties": [1, 3, 4]},
        {"name": "wiki_search", "base_reliability": 0.75, "cost": 0.02, "specialties": [0, 1, 2, 3, 4]},
        {"name": "forum_search", "base_reliability": 0.5, "cost": 0.03, "specialties": [2, 3]},
        {"name": "patent_db", "base_reliability": 0.85, "cost": 0.09, "specialties": [0, 2]},
        {"name": "gov_data", "base_reliability": 0.95, "cost": 0.07, "specialties": [1, 4]},
        {"name": "preprint_server", "base_reliability": 0.65, "cost": 0.04, "specialties": [0, 1, 2]},
        {"name": "industry_reports", "base_reliability": 0.8, "cost": 0.1, "specialties": [3, 4]},
    ]

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()

    def query(self, source_id: int, task_topic: int, task_subtopics: list[int],
              ground_truth_keywords: set[str]) -> SearchResult:
        """Query a specific source for information on a task.

        Args:
            source_id: Index of the source to query (0-7)
            task_topic: The main topic category (0-4)
            task_subtopics: List of subtopic indices relevant to this task
            ground_truth_keywords: Set of keywords that represent correct information

        Returns:
            SearchResult with the query outcome
        """
        profile = self.SOURCE_PROFILES[source_id]

        # Determine if topic is in source's specialty
        topic_match = task_topic in profile["specialties"]
        effective_reliability = profile["base_reliability"] if topic_match else profile["base_reliability"] * 0.4

        # Determine if result is relevant (probabilistic)
        is_relevant = self.rng.random() < effective_reliability

        if is_relevant:
            # Return some ground truth keywords (more if reliable)
            num_keywords = self.rng.integers(1, min(4, len(ground_truth_keywords) + 1))
            content_keywords = list(self.rng.choice(
                list(ground_truth_keywords), size=min(num_keywords, len(ground_truth_keywords)), replace=False
            ))
            relevance_score = self.rng.uniform(0.6, 1.0)
        else:
            # Return noise keywords
            noise_pool = [f"noise_{i}" for i in range(20)]
            num_noise = self.rng.integers(1, 4)
            content_keywords = list(self.rng.choice(noise_pool, size=num_noise, replace=False))
            relevance_score = self.rng.uniform(0.0, 0.3)

        return SearchResult(
            source_id=source_id,
            source_name=profile["name"],
            content_keywords=content_keywords,
            relevance_score=relevance_score,
            reliability=effective_reliability,
            cost=profile["cost"],
            is_relevant=is_relevant,
        )

    def get_source_cost(self, source_id: int) -> float:
        return self.SOURCE_PROFILES[source_id]["cost"]

    def get_num_sources(self) -> int:
        return len(self.SOURCE_PROFILES)

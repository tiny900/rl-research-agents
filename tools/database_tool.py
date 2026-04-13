"""Database Tool: Simulates structured data lookup with ground truth."""

import numpy as np
from dataclasses import dataclass


@dataclass
class DatabaseResult:
    facts: list[str]
    confidence: float
    cost: float
    num_facts_found: int


class DatabaseTool:
    """Simulates structured database lookup.

    Returns precise but narrow information from a ground truth knowledge base.
    More expensive but highly reliable for specific factual queries.
    """

    QUERY_COST = 0.06

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()

    def query(self, subtopic_id: int, ground_truth_facts: dict[int, list[str]]) -> DatabaseResult:
        """Query the database for facts about a specific subtopic.

        Args:
            subtopic_id: The subtopic to query
            ground_truth_facts: Mapping of subtopic_id -> list of ground truth facts

        Returns:
            DatabaseResult with found facts
        """
        if subtopic_id in ground_truth_facts:
            available_facts = ground_truth_facts[subtopic_id]
            # Database returns 1-2 precise facts with high reliability
            num_facts = min(self.rng.integers(1, 3), len(available_facts))
            facts = list(self.rng.choice(available_facts, size=num_facts, replace=False))
            confidence = self.rng.uniform(0.85, 0.99)
        else:
            facts = []
            confidence = 0.0

        return DatabaseResult(
            facts=facts,
            confidence=confidence,
            cost=self.QUERY_COST,
            num_facts_found=len(facts),
        )

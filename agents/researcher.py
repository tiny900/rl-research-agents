"""Researcher Agent: Gathers information from sources using DQN-selected tools."""

import numpy as np
from typing import Any

from .base_agent import BaseAgent, MessageBus
from tools.search_tool import SearchTool
from tools.database_tool import DatabaseTool
from tools.citation_analyzer import CitationAnalyzer


class ResearcherAgent(BaseAgent):
    """Agent that gathers information from multiple sources.

    The DQN policy controls which source/tool to query at each step.
    """

    def __init__(self, message_bus: MessageBus, rng: np.random.Generator | None = None):
        super().__init__("researcher", message_bus)
        self.rng = rng or np.random.default_rng()
        self.search_tool = SearchTool(rng=self.rng)
        self.database_tool = DatabaseTool(rng=self.rng)
        self.citation_analyzer = CitationAnalyzer(rng=self.rng)

        # Research state
        self.collected_findings: list[dict[str, Any]] = []
        self.collected_keywords: list[list[str]] = []
        self.sources_used: set[int] = set()
        self.total_cost: float = 0.0

    def act(self, action: int, task_topic: int, task_subtopics: list[int],
            ground_truth_keywords: set[str], ground_truth_facts: dict[int, list[str]]) -> dict[str, Any]:
        """Execute an action (source query, tool use, etc.).

        Actions 0-7: Query source 0-7
        Action 8: Use text processor (handled externally)
        Action 9: Use citation analyzer
        Action 10: Synthesize (signal to orchestrator)
        Action 11: Stop research

        Returns dict with: keywords, relevance, novelty, cost, done
        """
        result = {
            "keywords": [],
            "relevance": 0.0,
            "novelty": 0.0,
            "cost": 0.0,
            "is_relevant": False,
            "action_type": "",
            "done": False,
        }

        if 0 <= action <= 7:
            # Query a search source
            search_result = self.search_tool.query(
                source_id=action,
                task_topic=task_topic,
                task_subtopics=task_subtopics,
                ground_truth_keywords=ground_truth_keywords,
            )
            result["keywords"] = search_result.content_keywords
            result["relevance"] = search_result.relevance_score
            result["cost"] = search_result.cost
            result["is_relevant"] = search_result.is_relevant
            result["action_type"] = f"search_{search_result.source_name}"

            self.sources_used.add(action)
            self.collected_findings.append({
                "source_id": action,
                "source_name": search_result.source_name,
                "keywords": search_result.content_keywords,
                "reliability": search_result.reliability,
            })
            self.collected_keywords.append(search_result.content_keywords)

            # Compute novelty
            if len(self.collected_keywords) > 1:
                existing = set()
                for kw_list in self.collected_keywords[:-1]:
                    existing.update(kw_list)
                new_kws = set(search_result.content_keywords) - existing
                result["novelty"] = len(new_kws) / max(len(search_result.content_keywords), 1)
            else:
                result["novelty"] = 1.0

        elif action == 8:
            # Text processor - already handled by environment
            result["action_type"] = "text_processor"
            result["cost"] = 0.02

        elif action == 9:
            # Citation analysis
            if len(self.collected_findings) >= 2:
                analysis = self.citation_analyzer.analyze(
                    self.collected_findings, ground_truth_keywords
                )
                result["action_type"] = "citation_analysis"
                result["cost"] = analysis.cost
                result["keywords"] = analysis.consensus_keywords
                result["relevance"] = len(analysis.consensus_keywords) / max(len(ground_truth_keywords), 1)
                result["novelty"] = 0.1  # Small novelty bonus for analysis

                self.remember({
                    "type": "citation_analysis",
                    "authority_scores": analysis.authority_scores,
                    "conflicts": len(analysis.conflicts),
                    "consensus": analysis.consensus_keywords,
                })
            else:
                result["action_type"] = "citation_analysis_insufficient"
                result["cost"] = 0.01

        elif action == 10:
            # Signal synthesis
            result["action_type"] = "synthesize"
            result["done"] = False  # Orchestrator decides when truly done
            self.send_message("orchestrator", "synthesis_ready", {
                "findings": self.collected_findings,
                "keywords": self.collected_keywords,
            })

        elif action == 11:
            # Stop
            result["action_type"] = "stop"
            result["done"] = True

        self.total_cost += result["cost"]
        self.remember({"action": action, **result})

        return result

    def get_state_features(self, task_topic: int, num_sources: int = 8) -> np.ndarray:
        """Get features representing the researcher's current state."""
        # Per-source features: was_queried, estimated_reliability
        source_features = np.zeros(num_sources * 2)
        for finding in self.collected_findings:
            sid = finding["source_id"]
            source_features[sid * 2] = 1.0  # was_queried
            source_features[sid * 2 + 1] = finding["reliability"]

        # Knowledge state
        all_kws = set()
        for kw_list in self.collected_keywords:
            all_kws.update(kw_list)

        knowledge_features = np.array([
            len(all_kws) / 20.0,  # Normalized keyword count
            len(self.sources_used) / num_sources,
            self.total_cost / 1.0,  # Normalized cost
        ])

        return np.concatenate([source_features, knowledge_features])

    def reset(self):
        super().reset()
        self.collected_findings.clear()
        self.collected_keywords.clear()
        self.sources_used.clear()
        self.total_cost = 0.0

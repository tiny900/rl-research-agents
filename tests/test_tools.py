"""Tests for tools."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from tools.search_tool import SearchTool
from tools.database_tool import DatabaseTool
from tools.text_processor import TextProcessor
from tools.citation_analyzer import CitationAnalyzer


class TestSearchTool:
    def test_query(self):
        tool = SearchTool(rng=np.random.default_rng(42))
        result = tool.query(0, 0, [0, 1], {"deep_learning", "neural_networks"})
        assert result.source_id == 0
        assert isinstance(result.relevance_score, float)
        assert result.cost > 0

    def test_all_sources(self):
        tool = SearchTool(rng=np.random.default_rng(42))
        for i in range(8):
            result = tool.query(i, 0, [0], {"test_kw"})
            assert result.source_name == tool.SOURCE_PROFILES[i]["name"]


class TestDatabaseTool:
    def test_query_existing_subtopic(self):
        tool = DatabaseTool(rng=np.random.default_rng(42))
        facts = {0: ["fact_a", "fact_b"], 1: ["fact_c"]}
        result = tool.query(0, facts)
        assert result.num_facts_found > 0
        assert result.confidence > 0

    def test_query_missing_subtopic(self):
        tool = DatabaseTool(rng=np.random.default_rng(42))
        result = tool.query(99, {0: ["fact"]})
        assert result.num_facts_found == 0


class TestTextProcessor:
    def test_similarity(self):
        tool = TextProcessor()
        result = tool.compute_similarity(["a", "b", "c"], ["b", "c", "d"])
        assert 0 <= result.output["similarity"] <= 1

    def test_summarize(self):
        tool = TextProcessor()
        result = tool.summarize([["a", "b"], ["c"]], {"a", "b", "c", "d"})
        assert 0 <= result.output["coverage"] <= 1

    def test_redundancy(self):
        tool = TextProcessor()
        result = tool.detect_redundancy(["a", "b"], [["a"], ["c"]])
        assert 0 <= result.output["novelty_score"] <= 1


class TestCitationAnalyzer:
    def test_analyze(self):
        tool = CitationAnalyzer(rng=np.random.default_rng(42))
        findings = [
            {"source_id": 0, "source_name": "src_a", "keywords": ["kw1", "kw2"], "reliability": 0.9},
            {"source_id": 1, "source_name": "src_b", "keywords": ["kw2", "kw3"], "reliability": 0.7},
            {"source_id": 2, "source_name": "src_c", "keywords": ["kw1", "noise"], "reliability": 0.5},
        ]
        ground_truth = {"kw1", "kw2", "kw3"}
        result = tool.analyze(findings, ground_truth)
        assert len(result.authority_scores) == 3
        assert result.most_authoritative in [0, 1, 2]
        assert result.cost > 0

    def test_empty_findings(self):
        tool = CitationAnalyzer()
        result = tool.analyze([], set())
        assert result.most_authoritative == -1

    def test_pagerank(self):
        tool = CitationAnalyzer(rng=np.random.default_rng(42))
        findings = [
            {"source_id": i, "source_name": f"src_{i}",
             "keywords": ["shared_kw"], "reliability": 0.8}
            for i in range(5)
        ]
        nodes = tool.build_citation_graph(findings)
        scores = tool.compute_pagerank(nodes)
        assert abs(sum(scores.values()) - 1.0) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

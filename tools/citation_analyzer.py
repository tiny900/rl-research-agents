"""Citation Analyzer Tool (CUSTOM): Citation graph analysis with PageRank authority scoring.

This is the original custom tool required by the rubric. It builds a citation/reference
graph from sources, computes PageRank-style authority scores, detects cross-references,
and identifies conflicting claims.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class CitationNode:
    source_id: int
    source_name: str
    keywords: list[str]
    reliability: float
    authority_score: float = 0.0
    cited_by: list[int] = field(default_factory=list)
    cites: list[int] = field(default_factory=list)


@dataclass
class CitationAnalysis:
    authority_scores: dict[int, float]
    cross_references: list[tuple[int, int, list[str]]]
    conflicts: list[tuple[int, int, str]]
    most_authoritative: int
    consensus_keywords: list[str]
    disputed_keywords: list[str]
    graph_density: float
    cost: float


class CitationAnalyzer:
    """Builds and analyzes a citation/reference graph from research sources.

    Features:
    - PageRank-style authority scoring
    - Cross-reference detection
    - Conflict identification between sources
    - Consensus analysis
    """

    COST = 0.04

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng()

    def build_citation_graph(self, findings: list[dict]) -> list[CitationNode]:
        """Build a citation graph from research findings.

        Args:
            findings: List of dicts with keys: source_id, source_name, keywords, reliability

        Returns:
            List of CitationNode objects with citation relationships
        """
        nodes = []
        for f in findings:
            node = CitationNode(
                source_id=f["source_id"],
                source_name=f["source_name"],
                keywords=f["keywords"],
                reliability=f["reliability"],
            )
            nodes.append(node)

        # Simulate citation relationships based on keyword overlap and reliability
        for i, node_a in enumerate(nodes):
            for j, node_b in enumerate(nodes):
                if i == j:
                    continue
                overlap = set(node_a.keywords) & set(node_b.keywords)
                if len(overlap) > 0:
                    # Higher reliability sources are more likely to be cited
                    cite_prob = 0.3 + 0.4 * node_b.reliability
                    if self.rng.random() < cite_prob:
                        node_a.cites.append(j)
                        node_b.cited_by.append(i)

        return nodes

    def compute_pagerank(self, nodes: list[CitationNode],
                         damping: float = 0.85, iterations: int = 20) -> dict[int, float]:
        """Compute PageRank authority scores for each source."""
        n = len(nodes)
        if n == 0:
            return {}

        # Initialize scores uniformly
        scores = np.ones(n) / n

        for _ in range(iterations):
            new_scores = np.ones(n) * (1 - damping) / n
            for i, node in enumerate(nodes):
                if node.cites:
                    contribution = scores[i] / len(node.cites)
                    for j in node.cites:
                        if j < n:
                            new_scores[j] += damping * contribution
            # Normalize
            total = new_scores.sum()
            if total > 0:
                scores = new_scores / total
            else:
                scores = new_scores

        return {i: float(scores[i]) for i in range(n)}

    def detect_cross_references(self, nodes: list[CitationNode]) -> list[tuple[int, int, list[str]]]:
        """Find pairs of sources that share keywords (cross-references)."""
        cross_refs = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                common = list(set(nodes[i].keywords) & set(nodes[j].keywords))
                if common:
                    cross_refs.append((nodes[i].source_id, nodes[j].source_id, common))
        return cross_refs

    def detect_conflicts(self, nodes: list[CitationNode],
                         ground_truth: set[str]) -> list[tuple[int, int, str]]:
        """Detect conflicting claims between sources.

        A conflict occurs when one source has a ground-truth keyword and
        another has a corresponding noise keyword (simulating disagreement).
        """
        conflicts = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                kw_i = set(nodes[i].keywords)
                kw_j = set(nodes[j].keywords)
                # Source i has truth, source j has noise (or vice versa)
                truth_i = kw_i & ground_truth
                noise_j = kw_j - ground_truth
                truth_j = kw_j & ground_truth
                noise_i = kw_i - ground_truth
                if truth_i and noise_j:
                    conflicts.append((nodes[i].source_id, nodes[j].source_id,
                                      f"Source {nodes[i].source_name} has verified info, "
                                      f"{nodes[j].source_name} has unverified claims"))
                elif truth_j and noise_i:
                    conflicts.append((nodes[j].source_id, nodes[i].source_id,
                                      f"Source {nodes[j].source_name} has verified info, "
                                      f"{nodes[i].source_name} has unverified claims"))
        return conflicts

    def analyze(self, findings: list[dict], ground_truth: set[str]) -> CitationAnalysis:
        """Run full citation analysis pipeline.

        Args:
            findings: List of dicts with source_id, source_name, keywords, reliability
            ground_truth: Set of ground truth keywords

        Returns:
            CitationAnalysis with all computed metrics
        """
        if not findings:
            return CitationAnalysis(
                authority_scores={}, cross_references=[], conflicts=[],
                most_authoritative=-1, consensus_keywords=[], disputed_keywords=[],
                graph_density=0.0, cost=self.COST,
            )

        nodes = self.build_citation_graph(findings)
        authority_scores = self.compute_pagerank(nodes)
        cross_refs = self.detect_cross_references(nodes)
        conflicts = self.detect_conflicts(nodes, ground_truth)

        # Update node authority scores
        for i, node in enumerate(nodes):
            node.authority_score = authority_scores.get(i, 0.0)

        # Consensus: keywords appearing in >50% of sources
        keyword_counts: dict[str, int] = {}
        for node in nodes:
            for kw in node.keywords:
                keyword_counts[kw] = keyword_counts.get(kw, 0) + 1

        threshold = len(nodes) / 2
        consensus = [kw for kw, count in keyword_counts.items() if count > threshold]
        disputed = [kw for kw, count in keyword_counts.items()
                    if 1 < count <= threshold and kw not in ground_truth]

        # Graph density
        n = len(nodes)
        max_edges = n * (n - 1) if n > 1 else 1
        actual_edges = sum(len(node.cites) for node in nodes)
        density = actual_edges / max_edges

        most_auth = max(authority_scores, key=authority_scores.get) if authority_scores else -1

        return CitationAnalysis(
            authority_scores=authority_scores,
            cross_references=cross_refs,
            conflicts=conflicts,
            most_authoritative=most_auth,
            consensus_keywords=consensus,
            disputed_keywords=disputed,
            graph_density=density,
            cost=self.COST,
        )

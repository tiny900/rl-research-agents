"""Orchestrator: Controller agent with PPO-based workflow planning."""

import numpy as np
from typing import Any

from .base_agent import BaseAgent, MessageBus
from .researcher import ResearcherAgent
from .evaluator import EvaluatorAgent
from .synthesizer import SynthesizerAgent
from environments.task_generator import ResearchTask


class Orchestrator(BaseAgent):
    """Coordinates the multi-agent research workflow using PPO.

    Actions:
        0: Assign Researcher to gather more information
        1: Assign Evaluator to assess current findings
        2: Assign Synthesizer to produce a draft report
        3: Request revision (send back to Researcher)
        4: Adjust strategy (breadth-first <-> depth-first)
        5: Finalize and submit

    The PPO policy learns the optimal sequence of these actions.
    """

    NUM_ACTIONS = 6

    def __init__(self, message_bus: MessageBus, rng: np.random.Generator | None = None):
        super().__init__("orchestrator", message_bus)
        self.rng = rng or np.random.default_rng()

        # Sub-agents
        self.researcher = ResearcherAgent(message_bus, rng=self.rng)
        self.evaluator = EvaluatorAgent(message_bus, rng=self.rng)
        self.synthesizer = SynthesizerAgent(message_bus, rng=self.rng)

        # Workflow state
        self.current_task: ResearchTask | None = None
        self.research_progress: float = 0.0
        self.evaluation_progress: float = 0.0
        self.synthesis_progress: float = 0.0
        self.current_quality: float = 0.0
        self.num_revisions: int = 0
        self.steps_used: int = 0
        self.strategy: str = "breadth"  # "breadth" or "depth"
        self.latest_evaluation: dict[str, Any] = {}
        self.latest_report: dict[str, Any] = {}
        self.is_done: bool = False

    def set_task(self, task: ResearchTask):
        self.current_task = task

    def act(self, action: int, dqn_action: int | None = None) -> dict[str, Any]:
        """Execute a workflow action.

        Args:
            action: PPO-selected workflow action (0-5)
            dqn_action: DQN-selected source action for researcher (0-11), used when action=0 or action=3

        Returns:
            Dict with action results and quality delta
        """
        task = self.current_task
        prev_quality = self.current_quality
        result = {"action_type": "", "quality_delta": 0.0, "done": False}

        if action == 0:
            # Assign researcher
            if dqn_action is not None:
                res = self.researcher.act(
                    action=dqn_action,
                    task_topic=task.topic,
                    task_subtopics=task.subtopics,
                    ground_truth_keywords=task.ground_truth_keywords,
                    ground_truth_facts=task.ground_truth_facts,
                )
                result["action_type"] = "research"
                result["research_result"] = res
                # Update progress
                all_kws = set()
                for kw_list in self.researcher.collected_keywords:
                    all_kws.update(kw_list)
                self.research_progress = len(all_kws & task.ground_truth_keywords) / max(len(task.ground_truth_keywords), 1)
            else:
                result["action_type"] = "research_no_dqn"

        elif action == 1:
            # Assign evaluator
            if self.researcher.collected_findings:
                eval_result = self.evaluator.act(
                    findings=self.researcher.collected_findings,
                    keywords=self.researcher.collected_keywords,
                    ground_truth=task.ground_truth_keywords,
                )
                self.latest_evaluation = eval_result
                self.current_quality = eval_result["quality_score"]
                self.evaluation_progress = 1.0
                result["action_type"] = "evaluate"
                result["evaluation"] = eval_result
            else:
                result["action_type"] = "evaluate_no_findings"

        elif action == 2:
            # Assign synthesizer
            if self.researcher.collected_findings and self.latest_evaluation:
                report = self.synthesizer.act(
                    findings=self.researcher.collected_findings,
                    keywords=self.researcher.collected_keywords,
                    evaluation=self.latest_evaluation,
                    ground_truth=task.ground_truth_keywords,
                )
                self.latest_report = report
                self.synthesis_progress = 1.0
                self.current_quality = max(self.current_quality,
                                           report["confidence"] * 10)
                result["action_type"] = "synthesize"
                result["report"] = report
            else:
                result["action_type"] = "synthesize_premature"

        elif action == 3:
            # Request revision
            self.num_revisions += 1
            self.evaluation_progress = 0.0
            self.synthesis_progress = 0.0
            result["action_type"] = "revision"
            # Researcher continues gathering with DQN action
            if dqn_action is not None:
                res = self.researcher.act(
                    action=dqn_action,
                    task_topic=task.topic,
                    task_subtopics=task.subtopics,
                    ground_truth_keywords=task.ground_truth_keywords,
                    ground_truth_facts=task.ground_truth_facts,
                )
                result["research_result"] = res

        elif action == 4:
            # Adjust strategy
            self.strategy = "depth" if self.strategy == "breadth" else "breadth"
            result["action_type"] = f"strategy_{self.strategy}"

        elif action == 5:
            # Finalize
            result["action_type"] = "finalize"
            result["done"] = True
            self.is_done = True

        self.steps_used += 1
        result["quality_delta"] = self.current_quality - prev_quality

        self.remember({"step": self.steps_used, "action": action, **result})
        return result

    def get_state_features(self) -> np.ndarray:
        """Get the state vector for the PPO policy."""
        task = self.current_task
        if task is None:
            return np.zeros(25)

        # Task features
        topic_onehot = np.zeros(5)
        topic_onehot[task.topic] = 1.0
        difficulty_map = {"simple": 0.0, "medium": 0.5, "complex": 1.0}
        complexity = difficulty_map.get(task.difficulty, 0.5)
        deadline_pressure = self.steps_used / task.max_steps

        # Progress
        progress = np.array([
            self.research_progress,
            self.evaluation_progress,
            self.synthesis_progress,
        ])

        # Quality signals
        quality_signals = np.array([
            self.current_quality / 10.0,
            self.latest_evaluation.get("coverage", 0.0),
            self.num_revisions / 5.0,
        ])

        # Resource tracking
        resources = np.array([
            self.steps_used / task.max_steps,
            1.0 - self.steps_used / task.max_steps,
            self.researcher.total_cost / 1.0,
        ])

        # Strategy encoding
        strategy_feat = np.array([1.0 if self.strategy == "breadth" else 0.0])

        # Last 3 actions (simplified)
        last_actions = np.zeros(6)
        recent = self.memory[-3:] if len(self.memory) >= 3 else self.memory
        for entry in recent:
            a = entry.get("action", 0)
            if 0 <= a < 6:
                last_actions[a] = 1.0

        return np.concatenate([
            topic_onehot,       # 5
            [complexity],       # 1
            [deadline_pressure],# 1
            progress,           # 3
            quality_signals,    # 3
            resources,          # 3
            strategy_feat,      # 1
            last_actions,       # 6
        ])  # Total: 23

    def reset(self):
        super().reset()
        self.researcher.reset()
        self.evaluator.reset()
        self.synthesizer.reset()
        self.current_task = None
        self.research_progress = 0.0
        self.evaluation_progress = 0.0
        self.synthesis_progress = 0.0
        self.current_quality = 0.0
        self.num_revisions = 0
        self.steps_used = 0
        self.strategy = "breadth"
        self.latest_evaluation = {}
        self.latest_report = {}
        self.is_done = False
        self.bus.clear()

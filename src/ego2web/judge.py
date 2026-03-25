"""Ego2WebJudge: Automatic Online Evaluation Grounded in Visual Cues.

Implements the 3-stage LLM-as-a-Judge framework from Section 4 and Eq. 1:
  O = Ego2WebJudge(I, v, A, S)  where O ∈ {Success, Failure}

Stages:
  1. Key-Point Identification: extract critical key points from instruction I
  2. Key Screenshot Selection: rate screenshots 1-5, filter by threshold δ
  3. Final Outcome Judgment: binary success/failure based on all evidence
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .data_model import AgentEpisode, BenchmarkTask


@dataclass
class KeyPoint:
    """A critical requirement extracted from the task instruction."""

    description: str
    importance: str = "required"  # "required" or "optional"


@dataclass
class ScreenshotRelevance:
    """Relevance assessment for a screenshot."""

    screenshot_path: str
    step: int
    relevance_score: float  # 1-5 scale
    summary: str = ""


@dataclass
class JudgmentResult:
    """Final judgment from Ego2WebJudge."""

    success: bool
    confidence: float = 0.0  # 0-1
    reasoning: str = ""
    keypoints: list[KeyPoint] = field(default_factory=list)
    key_screenshots: list[ScreenshotRelevance] = field(default_factory=list)
    all_screenshot_scores: list[ScreenshotRelevance] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "num_keypoints": len(self.keypoints),
            "num_key_screenshots": len(self.key_screenshots),
        }


class LLMBackend(ABC):
    """Abstract interface for LLM backends used by Ego2WebJudge."""

    @abstractmethod
    def extract_keypoints(self, instruction: str) -> list[KeyPoint]:
        """Stage 1: Extract key points from task instruction."""

    @abstractmethod
    def score_screenshot(
        self, instruction: str, action_description: str, screenshot_path: str
    ) -> ScreenshotRelevance:
        """Stage 2: Score a screenshot's relevance to the task (1-5)."""

    @abstractmethod
    def final_judgment(
        self,
        instruction: str,
        keypoints: list[KeyPoint],
        key_screenshots: list[ScreenshotRelevance],
        action_history: list[str],
        visual_evidence: str,
        agent_response: str,
    ) -> tuple[bool, float, str]:
        """Stage 3: Make final success/failure judgment.

        Returns: (success, confidence, reasoning)
        """


class MockLLMBackend(LLMBackend):
    """Mock LLM backend for testing without API calls."""

    def extract_keypoints(self, instruction: str) -> list[KeyPoint]:
        keypoints = [KeyPoint(description=instruction, importance="required")]
        if any(w in instruction.lower() for w in ["find", "search", "locate"]):
            keypoints.append(KeyPoint(description="Locate the target item"))
        if any(w in instruction.lower() for w in ["report", "tell", "provide"]):
            keypoints.append(KeyPoint(description="Extract and report information"))
        return keypoints

    def score_screenshot(
        self, instruction: str, action_description: str, screenshot_path: str
    ) -> ScreenshotRelevance:
        # Heuristic: later steps more likely relevant
        score = 3.0
        if "click" in action_description.lower() or "input" in action_description.lower():
            score = 4.0
        return ScreenshotRelevance(
            screenshot_path=screenshot_path,
            step=0,
            relevance_score=score,
            summary=f"Screenshot from action: {action_description}",
        )

    def final_judgment(
        self,
        instruction: str,
        keypoints: list[KeyPoint],
        key_screenshots: list[ScreenshotRelevance],
        action_history: list[str],
        visual_evidence: str,
        agent_response: str,
    ) -> tuple[bool, float, str]:
        # Mock: check if agent response mentions key terms from instruction
        instruction_lower = instruction.lower()
        response_lower = agent_response.lower()
        key_terms = [w for w in instruction_lower.split() if len(w) > 4]
        if not key_terms:
            return False, 0.5, "No key terms found"
        matches = sum(1 for t in key_terms if t in response_lower)
        ratio = matches / len(key_terms) if key_terms else 0
        success = ratio > 0.3 and len(agent_response) > 10
        return success, ratio, f"Matched {matches}/{len(key_terms)} key terms"


class Ego2WebJudge:
    """Ego2WebJudge evaluation framework.

    Implements the 3-stage evaluation pipeline (Section 4, Eq. 1):
      O = Ego2WebJudge(I, v, A, S) ∈ {Success, Failure}

    Args:
        llm_backend: LLM backend for the 3 stages.
        relevance_threshold: δ for key screenshot selection (default 3).
        max_screenshots: Maximum key screenshots to retain.
    """

    def __init__(
        self,
        llm_backend: LLMBackend | None = None,
        relevance_threshold: float = 3.0,
        max_screenshots: int = 5,
    ):
        self.llm = llm_backend or MockLLMBackend()
        self.relevance_threshold = relevance_threshold
        self.max_screenshots = max_screenshots

    def evaluate(
        self,
        task: BenchmarkTask,
        episode: AgentEpisode,
    ) -> JudgmentResult:
        """Run the full 3-stage evaluation pipeline.

        Args:
            task: The benchmark task with instruction and video.
            episode: The agent's execution episode.

        Returns:
            JudgmentResult with success/failure and evidence.
        """
        # Stage 1: Key-Point Identification
        keypoints = self.llm.extract_keypoints(task.instruction)

        # Stage 2: Key Screenshot Selection
        all_scores = []
        for action in episode.actions:
            if action.screenshot_path:
                score = self.llm.score_screenshot(
                    task.instruction,
                    f"step{action.step}: {action.action_type} {action.target}",
                    action.screenshot_path,
                )
                score.step = action.step
                all_scores.append(score)

        # Filter by relevance threshold δ
        key_screenshots = [
            s for s in all_scores if s.relevance_score >= self.relevance_threshold
        ]
        # Limit to max_screenshots
        key_screenshots = sorted(
            key_screenshots, key=lambda s: s.relevance_score, reverse=True
        )[: self.max_screenshots]

        # Stage 3: Final Outcome Judgment
        action_history = [
            f"step{a.step}: {a.action_type} {a.target}" for a in episode.actions
        ]

        success, confidence, reasoning = self.llm.final_judgment(
            instruction=task.instruction,
            keypoints=keypoints,
            key_screenshots=key_screenshots,
            action_history=action_history,
            visual_evidence=task.visual_cue_annotation,
            agent_response=episode.final_response,
        )

        return JudgmentResult(
            success=success,
            confidence=confidence,
            reasoning=reasoning,
            keypoints=keypoints,
            key_screenshots=key_screenshots,
            all_screenshot_scores=all_scores,
        )

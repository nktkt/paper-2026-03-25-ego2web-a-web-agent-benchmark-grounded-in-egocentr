"""Semi-automatic data generation pipeline for Ego2Web.

Implements the pipeline from Section 3.2 and Figure 3 (left):
  1. Egocentric Video Pool → Visual Parsing (MLLM captioning)
  2. Video Profile + Website Pool → LLM Task Instruction Generation
  3. Human Verification & Refinement (3 criteria)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .categories import TaskCategory
from .data_model import BenchmarkTask, VideoClipCaption, VideoProfile


@dataclass
class QualityCheck:
    """Human verification criteria from Section 3.2."""

    visual_grounding: bool = False  # task depends on video info
    web_feasibility: bool = False  # task executable on target website
    instruction_quality: bool = False  # clear and grammatically correct

    @property
    def passes(self) -> bool:
        return self.visual_grounding and self.web_feasibility and self.instruction_quality


@dataclass
class GeneratedTaskCandidate:
    """A candidate task before human verification."""

    video_profile: VideoProfile
    instruction: str
    target_website: str
    category: TaskCategory
    visual_cue: str = ""
    quality_check: QualityCheck = field(default_factory=QualityCheck)


def generate_video_profile(
    video_id: str,
    captions: list[dict],
    duration: float = 0.0,
) -> VideoProfile:
    """Build a structured video profile from MLLM-generated captions.

    In the full system, this uses Qwen3-VL to caption every 5s clip.

    Args:
        video_id: Unique video identifier.
        captions: List of caption dicts with timestamps.
        duration: Video duration in seconds.

    Returns:
        Structured VideoProfile.
    """
    clips = []
    for cap in captions:
        clips.append(VideoClipCaption(
            timestamp_start=cap.get("start", 0.0),
            timestamp_end=cap.get("end", 0.0),
            scene_description=cap.get("description", ""),
            objects=cap.get("objects", []),
            actions=cap.get("actions", []),
        ))
    return VideoProfile(
        video_id=video_id,
        duration_seconds=duration,
        clip_captions=clips,
    )


def generate_task_instruction(
    video_profile: VideoProfile,
    target_website: str,
    category: TaskCategory,
) -> GeneratedTaskCandidate:
    """Generate a task instruction from video profile and website.

    In the full system, this uses GPT-5 conditioned on video metadata
    and selected website. Here we construct a template-based instruction.

    Args:
        video_profile: The video's structured profile.
        target_website: Target website domain.
        category: Task category.

    Returns:
        GeneratedTaskCandidate for human verification.
    """
    # Extract key visual elements from captions
    objects = []
    actions_seen = []
    for clip in video_profile.clip_captions:
        objects.extend(clip.objects)
        actions_seen.extend(clip.actions)

    # Template-based instruction generation
    if objects:
        main_object = objects[0]
        visual_cue = f"the {main_object} shown in the video"
    else:
        main_object = "item"
        visual_cue = "the item shown in the video"

    templates = {
        TaskCategory.E_COMMERCE: (
            f"On {target_website}, find {visual_cue} "
            f"and report its price and availability."
        ),
        TaskCategory.MEDIA_RETRIEVAL: (
            f"On {target_website}, find a video related to "
            f"{visual_cue} and report its title."
        ),
        TaskCategory.KNOWLEDGE_LOOKUP: (
            f"On {target_website}, look up information about "
            f"{visual_cue} and report the key facts."
        ),
        TaskCategory.LOCAL_MAPS: (
            f"On {target_website}, locate the place associated with "
            f"{visual_cue} and report the address."
        ),
        TaskCategory.OTHERS: (
            f"On {target_website}, find information related to "
            f"{visual_cue}."
        ),
    }

    instruction = templates.get(category, templates[TaskCategory.OTHERS])

    return GeneratedTaskCandidate(
        video_profile=video_profile,
        instruction=instruction,
        target_website=target_website,
        category=category,
        visual_cue=visual_cue,
    )


def verify_and_create_task(
    candidate: GeneratedTaskCandidate,
    task_id: str,
    quality_check: QualityCheck | None = None,
) -> BenchmarkTask | None:
    """Verify a candidate and create a benchmark task if it passes.

    Args:
        candidate: The generated task candidate.
        task_id: Unique task ID.
        quality_check: Human verification result (auto-pass if None).

    Returns:
        BenchmarkTask if quality check passes, None otherwise.
    """
    if quality_check is not None:
        candidate.quality_check = quality_check
        if not quality_check.passes:
            return None

    return BenchmarkTask(
        task_id=task_id,
        video=candidate.video_profile,
        instruction=candidate.instruction,
        category=candidate.category,
        target_website=candidate.target_website,
        visual_cue_annotation=candidate.visual_cue,
    )

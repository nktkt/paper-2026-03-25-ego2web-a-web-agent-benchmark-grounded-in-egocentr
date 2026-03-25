"""Data models for Ego2Web benchmark.

Formal definition from Section 3.1:
  Given video V = {f_1, ..., f_t} and instruction I,
  the agent executes actions A = {a_1, ..., a_n} on browser E
  to achieve goal state G.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .categories import TaskCategory


@dataclass
class VideoClipCaption:
    """Structured caption for a video clip segment.

    Part of the video profile V_meta = {v^1_meta, ..., v^k_meta}.
    """

    timestamp_start: float
    timestamp_end: float
    scene_description: str
    objects: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "scene_description": self.scene_description,
            "objects": self.objects,
            "actions": self.actions,
        }

    @classmethod
    def from_dict(cls, d: dict) -> VideoClipCaption:
        return cls(**d)


@dataclass
class VideoProfile:
    """Structured video profile built from MLLM captioning.

    Represents V_meta from Section 3.2.
    """

    video_id: str
    video_path: str | None = None
    duration_seconds: float = 0.0
    num_frames: int = 0
    clip_captions: list[VideoClipCaption] = field(default_factory=list)

    def to_text(self) -> str:
        """Convert to concatenated text summary for LLM consumption."""
        lines = [f"Video ID: {self.video_id}", f"Duration: {self.duration_seconds:.1f}s"]
        for cap in self.clip_captions:
            lines.append(
                f"[{cap.timestamp_start:.1f}s - {cap.timestamp_end:.1f}s] "
                f"{cap.scene_description}"
            )
            if cap.objects:
                lines.append(f"  Objects: {', '.join(cap.objects)}")
            if cap.actions:
                lines.append(f"  Actions: {', '.join(cap.actions)}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "video_path": self.video_path,
            "duration_seconds": self.duration_seconds,
            "num_frames": self.num_frames,
            "clip_captions": [c.to_dict() for c in self.clip_captions],
        }

    @classmethod
    def from_dict(cls, d: dict) -> VideoProfile:
        captions = [VideoClipCaption.from_dict(c) for c in d.get("clip_captions", [])]
        return cls(
            video_id=d["video_id"],
            video_path=d.get("video_path"),
            duration_seconds=d.get("duration_seconds", 0.0),
            num_frames=d.get("num_frames", 0),
            clip_captions=captions,
        )


@dataclass
class WebAction:
    """A single web agent action.

    Action types: navigate, click, input, scroll (from Figure 2).
    """

    step: int
    action_type: str  # "navigate", "click", "input", "scroll"
    target: str = ""  # URL for navigate, element description for click/input
    value: str = ""  # text for input actions
    screenshot_path: str | None = None

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "action_type": self.action_type,
            "target": self.target,
            "value": self.value,
            "screenshot_path": self.screenshot_path,
        }

    @classmethod
    def from_dict(cls, d: dict) -> WebAction:
        return cls(**d)


@dataclass
class AgentEpisode:
    """A complete agent execution episode.

    Contains the action sequence A = {a_1, ..., a_n},
    screenshots S = {s_1, ..., s_k}, and final response.
    """

    agent_name: str
    actions: list[WebAction] = field(default_factory=list)
    final_response: str = ""
    num_steps: int = 0

    @property
    def screenshots(self) -> list[str]:
        return [a.screenshot_path for a in self.actions if a.screenshot_path]

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "actions": [a.to_dict() for a in self.actions],
            "final_response": self.final_response,
            "num_steps": self.num_steps or len(self.actions),
        }

    @classmethod
    def from_dict(cls, d: dict) -> AgentEpisode:
        actions = [WebAction.from_dict(a) for a in d.get("actions", [])]
        return cls(
            agent_name=d["agent_name"],
            actions=actions,
            final_response=d.get("final_response", ""),
            num_steps=d.get("num_steps", len(actions)),
        )


@dataclass
class BenchmarkTask:
    """A single Ego2Web benchmark task (video-instruction pair).

    From Section 3.1: pairs video V with instruction I to achieve goal G.
    """

    task_id: str
    video: VideoProfile
    instruction: str
    category: TaskCategory
    target_website: str
    visual_cue_annotation: str = ""  # annotated visual evidence
    keyframes: list[str] = field(default_factory=list)  # paths to key video frames

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "video": self.video.to_dict(),
            "instruction": self.instruction,
            "category": self.category.value,
            "target_website": self.target_website,
            "visual_cue_annotation": self.visual_cue_annotation,
            "keyframes": self.keyframes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> BenchmarkTask:
        return cls(
            task_id=d["task_id"],
            video=VideoProfile.from_dict(d["video"]),
            instruction=d["instruction"],
            category=TaskCategory(d["category"]),
            target_website=d["target_website"],
            visual_cue_annotation=d.get("visual_cue_annotation", ""),
            keyframes=d.get("keyframes", []),
        )


def save_tasks(tasks: list[BenchmarkTask], path: str | Path) -> None:
    """Save benchmark tasks to JSON."""
    data = [t.to_dict() for t in tasks]
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_tasks(path: str | Path) -> list[BenchmarkTask]:
    """Load benchmark tasks from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BenchmarkTask.from_dict(d) for d in data]

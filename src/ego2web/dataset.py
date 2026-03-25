"""Dataset loading, validation, and statistics for Ego2Web."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .categories import CATEGORY_LABELS, TaskCategory
from .data_model import BenchmarkTask, load_tasks, save_tasks


class Ego2WebDataset:
    """Ego2Web benchmark dataset.

    Provides loading, filtering, validation, and statistics for
    the 500 video-instruction pairs.

    Args:
        tasks: List of benchmark tasks.
    """

    def __init__(self, tasks: list[BenchmarkTask] | None = None):
        self.tasks = tasks or []

    @classmethod
    def from_json(cls, path: str | Path) -> Ego2WebDataset:
        """Load dataset from JSON file."""
        return cls(tasks=load_tasks(path))

    def save(self, path: str | Path) -> None:
        """Save dataset to JSON file."""
        save_tasks(self.tasks, path)

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, idx: int) -> BenchmarkTask:
        return self.tasks[idx]

    def filter_by_category(self, category: TaskCategory) -> list[BenchmarkTask]:
        """Filter tasks by category."""
        return [t for t in self.tasks if t.category == category]

    def filter_by_website(self, website: str) -> list[BenchmarkTask]:
        """Filter tasks by target website."""
        domain = website.lower()
        return [t for t in self.tasks if domain in t.target_website.lower()]

    def validate(self) -> list[str]:
        """Validate dataset integrity.

        Returns list of validation errors.
        """
        errors = []
        seen_ids = set()

        for i, task in enumerate(self.tasks):
            if not task.task_id:
                errors.append(f"Task {i}: missing task_id")
            if task.task_id in seen_ids:
                errors.append(f"Task {i}: duplicate task_id '{task.task_id}'")
            seen_ids.add(task.task_id)

            if not task.instruction:
                errors.append(f"Task {task.task_id}: missing instruction")
            if not task.target_website:
                errors.append(f"Task {task.task_id}: missing target_website")
            if not task.video.video_id:
                errors.append(f"Task {task.task_id}: missing video_id")

        return errors

    def statistics(self) -> dict[str, object]:
        """Compute dataset statistics (matching Figure 4)."""
        cat_counts = Counter(t.category for t in self.tasks)
        website_counts = Counter(t.target_website for t in self.tasks)
        total = len(self.tasks)

        cat_dist = {}
        for cat in TaskCategory:
            count = cat_counts.get(cat, 0)
            label = CATEGORY_LABELS.get(cat, cat.value)
            cat_dist[label] = {
                "count": count,
                "percentage": (count / total * 100) if total > 0 else 0.0,
            }

        return {
            "total_tasks": total,
            "category_distribution": cat_dist,
            "num_websites": len(website_counts),
            "top_websites": website_counts.most_common(10),
            "avg_video_duration": (
                sum(t.video.duration_seconds for t in self.tasks) / total
                if total > 0
                else 0.0
            ),
        }

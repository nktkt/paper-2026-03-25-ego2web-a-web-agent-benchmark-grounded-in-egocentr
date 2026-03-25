"""Evaluation metrics for Ego2Web benchmark.

Section 4 and 5:
  - Success Rate (SR): fraction of tasks successfully completed
  - Agreement Rate (AR): agreement between automatic and human evaluation
  - Per-domain SR breakdown (Table 3)
"""

from __future__ import annotations

from .categories import CATEGORY_LABELS, TaskCategory
from .judge import JudgmentResult


def success_rate(results: list[JudgmentResult]) -> float:
    """Compute overall Success Rate (SR).

    SR = number of successful tasks / total tasks

    Args:
        results: List of judgment results.

    Returns:
        SR in [0, 1].
    """
    if not results:
        return 0.0
    return sum(1 for r in results if r.success) / len(results)


def agreement_rate(
    auto_results: list[bool],
    human_results: list[bool],
) -> float:
    """Compute Agreement Rate (AR) between automatic and human evaluation.

    AR = number of agreements / total tasks

    Args:
        auto_results: Automatic evaluation outcomes.
        human_results: Human evaluation outcomes.

    Returns:
        AR in [0, 1].
    """
    if not auto_results or len(auto_results) != len(human_results):
        return 0.0
    agreements = sum(1 for a, h in zip(auto_results, human_results) if a == h)
    return agreements / len(auto_results)


def per_category_success_rate(
    results: list[JudgmentResult],
    categories: list[TaskCategory],
) -> dict[str, float]:
    """Compute SR broken down by task category (Table 3).

    Args:
        results: List of judgment results.
        categories: Corresponding task categories.

    Returns:
        Dict mapping category label -> SR.
    """
    cat_results: dict[TaskCategory, list[bool]] = {}
    for result, cat in zip(results, categories):
        cat_results.setdefault(cat, []).append(result.success)

    return {
        CATEGORY_LABELS.get(cat, cat.value): (sum(rs) / len(rs) if rs else 0.0)
        for cat, rs in cat_results.items()
    }


def compute_benchmark_metrics(
    results: list[JudgmentResult],
    categories: list[TaskCategory],
    human_results: list[bool] | None = None,
) -> dict[str, object]:
    """Compute all benchmark metrics.

    Args:
        results: Automatic judgment results.
        categories: Task categories.
        human_results: Optional human judgments for AR.

    Returns:
        Dict with all metrics.
    """
    metrics: dict[str, object] = {
        "total_tasks": len(results),
        "success_rate": success_rate(results),
        "per_category_sr": per_category_success_rate(results, categories),
        "successful_tasks": sum(1 for r in results if r.success),
    }

    if human_results is not None:
        auto_bool = [r.success for r in results]
        metrics["agreement_rate"] = agreement_rate(auto_bool, human_results)

    return metrics

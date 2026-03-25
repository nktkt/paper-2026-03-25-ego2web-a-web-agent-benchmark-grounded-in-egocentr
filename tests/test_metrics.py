"""Tests for evaluation metrics."""

import pytest

from ego2web.categories import TaskCategory
from ego2web.judge import JudgmentResult
from ego2web.metrics import (
    agreement_rate,
    compute_benchmark_metrics,
    per_category_success_rate,
    success_rate,
)


class TestSuccessRate:
    def test_all_success(self):
        results = [JudgmentResult(success=True) for _ in range(5)]
        assert success_rate(results) == pytest.approx(1.0)

    def test_all_failure(self):
        results = [JudgmentResult(success=False) for _ in range(5)]
        assert success_rate(results) == pytest.approx(0.0)

    def test_mixed(self):
        results = [JudgmentResult(success=True), JudgmentResult(success=False)]
        assert success_rate(results) == pytest.approx(0.5)

    def test_empty(self):
        assert success_rate([]) == 0.0


class TestAgreementRate:
    def test_perfect(self):
        auto = [True, False, True]
        human = [True, False, True]
        assert agreement_rate(auto, human) == pytest.approx(1.0)

    def test_zero(self):
        auto = [True, True]
        human = [False, False]
        assert agreement_rate(auto, human) == pytest.approx(0.0)

    def test_partial(self):
        auto = [True, False, True, False]
        human = [True, True, True, False]
        assert agreement_rate(auto, human) == pytest.approx(0.75)

    def test_empty(self):
        assert agreement_rate([], []) == 0.0


class TestPerCategorySR:
    def test_basic(self):
        results = [
            JudgmentResult(success=True),
            JudgmentResult(success=False),
            JudgmentResult(success=True),
        ]
        categories = [
            TaskCategory.E_COMMERCE,
            TaskCategory.E_COMMERCE,
            TaskCategory.MEDIA_RETRIEVAL,
        ]
        sr = per_category_success_rate(results, categories)
        assert sr["E-Commerce"] == pytest.approx(0.5)
        assert sr["Media Retrieval"] == pytest.approx(1.0)


class TestComputeAll:
    def test_full(self):
        results = [JudgmentResult(success=True), JudgmentResult(success=False)]
        categories = [TaskCategory.E_COMMERCE, TaskCategory.KNOWLEDGE_LOOKUP]
        human = [True, True]
        m = compute_benchmark_metrics(results, categories, human)
        assert m["total_tasks"] == 2
        assert m["success_rate"] == pytest.approx(0.5)
        assert "agreement_rate" in m

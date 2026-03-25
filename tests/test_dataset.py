"""Tests for dataset loading and statistics."""

from pathlib import Path

from ego2web.categories import TaskCategory
from ego2web.data_model import BenchmarkTask, VideoProfile
from ego2web.dataset import Ego2WebDataset


def _make_tasks() -> list[BenchmarkTask]:
    return [
        BenchmarkTask(
            "t1", VideoProfile("v1"), "Find item", TaskCategory.E_COMMERCE, "amazon.com"
        ),
        BenchmarkTask(
            "t2", VideoProfile("v2"), "Watch video", TaskCategory.MEDIA_RETRIEVAL, "youtube.com"
        ),
        BenchmarkTask(
            "t3", VideoProfile("v3"), "Look up", TaskCategory.KNOWLEDGE_LOOKUP, "wikipedia.org"
        ),
    ]


class TestEgo2WebDataset:
    def test_len(self):
        ds = Ego2WebDataset(_make_tasks())
        assert len(ds) == 3

    def test_getitem(self):
        ds = Ego2WebDataset(_make_tasks())
        assert ds[0].task_id == "t1"

    def test_filter_by_category(self):
        ds = Ego2WebDataset(_make_tasks())
        ec = ds.filter_by_category(TaskCategory.E_COMMERCE)
        assert len(ec) == 1
        assert ec[0].task_id == "t1"

    def test_filter_by_website(self):
        ds = Ego2WebDataset(_make_tasks())
        yt = ds.filter_by_website("youtube")
        assert len(yt) == 1

    def test_validate_clean(self):
        ds = Ego2WebDataset(_make_tasks())
        assert ds.validate() == []

    def test_validate_duplicate_id(self):
        tasks = _make_tasks()
        tasks[1] = BenchmarkTask("t1", VideoProfile("v2"), "dup", TaskCategory.OTHERS, "x.com")
        ds = Ego2WebDataset(tasks)
        errors = ds.validate()
        assert any("duplicate" in e for e in errors)

    def test_statistics(self):
        ds = Ego2WebDataset(_make_tasks())
        stats = ds.statistics()
        assert stats["total_tasks"] == 3
        assert "category_distribution" in stats

    def test_from_json(self):
        sample_path = Path(__file__).parent.parent / "examples" / "sample_data.json"
        if sample_path.exists():
            ds = Ego2WebDataset.from_json(sample_path)
            assert len(ds) == 3

"""Tests for Ego2Web data models."""

import tempfile
from pathlib import Path

from ego2web.categories import TaskCategory
from ego2web.data_model import (
    AgentEpisode,
    BenchmarkTask,
    VideoClipCaption,
    VideoProfile,
    WebAction,
    load_tasks,
    save_tasks,
)


class TestVideoClipCaption:
    def test_roundtrip(self):
        cap = VideoClipCaption(
            timestamp_start=0.0, timestamp_end=5.0,
            scene_description="Person walks", objects=["door"], actions=["walking"],
        )
        d = cap.to_dict()
        cap2 = VideoClipCaption.from_dict(d)
        assert cap2.scene_description == "Person walks"
        assert cap2.objects == ["door"]


class TestVideoProfile:
    def test_to_text(self):
        vp = VideoProfile(
            video_id="v1", duration_seconds=10.0,
            clip_captions=[
                VideoClipCaption(0, 5, "Scene A", ["obj1"], ["act1"]),
                VideoClipCaption(5, 10, "Scene B"),
            ],
        )
        text = vp.to_text()
        assert "v1" in text
        assert "Scene A" in text
        assert "obj1" in text

    def test_roundtrip(self):
        vp = VideoProfile(video_id="v1", duration_seconds=10.0)
        d = vp.to_dict()
        vp2 = VideoProfile.from_dict(d)
        assert vp2.video_id == "v1"


class TestWebAction:
    def test_roundtrip(self):
        a = WebAction(step=1, action_type="click", target="button")
        a2 = WebAction.from_dict(a.to_dict())
        assert a2.action_type == "click"
        assert a2.step == 1


class TestAgentEpisode:
    def test_screenshots(self):
        ep = AgentEpisode(
            agent_name="test",
            actions=[
                WebAction(1, "navigate", "url", screenshot_path="s1.png"),
                WebAction(2, "click", "btn"),
                WebAction(3, "scroll", screenshot_path="s3.png"),
            ],
        )
        assert ep.screenshots == ["s1.png", "s3.png"]

    def test_roundtrip(self):
        ep = AgentEpisode(
            agent_name="agent1",
            actions=[WebAction(1, "click", "btn")],
            final_response="Done",
        )
        ep2 = AgentEpisode.from_dict(ep.to_dict())
        assert ep2.agent_name == "agent1"
        assert len(ep2.actions) == 1


class TestBenchmarkTask:
    def test_roundtrip(self):
        task = BenchmarkTask(
            task_id="t1",
            video=VideoProfile(video_id="v1"),
            instruction="Find the item",
            category=TaskCategory.E_COMMERCE,
            target_website="amazon.com",
        )
        d = task.to_dict()
        task2 = BenchmarkTask.from_dict(d)
        assert task2.task_id == "t1"
        assert task2.category == TaskCategory.E_COMMERCE


class TestSaveLoad:
    def test_save_load_roundtrip(self):
        tasks = [
            BenchmarkTask(
                task_id="t1",
                video=VideoProfile(video_id="v1"),
                instruction="Test instruction",
                category=TaskCategory.MEDIA_RETRIEVAL,
                target_website="youtube.com",
            ),
        ]
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        save_tasks(tasks, path)
        loaded = load_tasks(path)
        assert len(loaded) == 1
        assert loaded[0].task_id == "t1"
        Path(path).unlink()

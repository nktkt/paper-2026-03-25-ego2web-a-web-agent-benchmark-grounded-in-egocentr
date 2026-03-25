"""Tests for data generation pipeline."""

from ego2web.categories import TaskCategory
from ego2web.pipeline import (
    QualityCheck,
    generate_task_instruction,
    generate_video_profile,
    verify_and_create_task,
)


class TestGenerateVideoProfile:
    def test_basic(self):
        profile = generate_video_profile(
            "v1",
            [{"start": 0, "end": 5, "description": "Person looks at shoe",
              "objects": ["shoe"], "actions": ["looking"]}],
            duration=5.0,
        )
        assert profile.video_id == "v1"
        assert len(profile.clip_captions) == 1
        assert profile.clip_captions[0].objects == ["shoe"]


class TestGenerateTaskInstruction:
    def test_e_commerce(self):
        profile = generate_video_profile(
            "v1", [{"start": 0, "end": 5, "description": "A red bag",
                    "objects": ["red bag"]}])
        candidate = generate_task_instruction(
            profile, "amazon.com", TaskCategory.E_COMMERCE,
        )
        assert "amazon.com" in candidate.instruction
        assert "red bag" in candidate.instruction

    def test_media_retrieval(self):
        profile = generate_video_profile(
            "v2", [{"start": 0, "end": 5, "description": "Cooking",
                    "objects": ["pasta"]}])
        candidate = generate_task_instruction(
            profile, "youtube.com", TaskCategory.MEDIA_RETRIEVAL,
        )
        assert "youtube.com" in candidate.instruction


class TestVerifyAndCreateTask:
    def test_passes(self):
        profile = generate_video_profile("v1", [{"start": 0, "end": 5,
                                                  "description": "test", "objects": ["item"]}])
        candidate = generate_task_instruction(profile, "amazon.com", TaskCategory.E_COMMERCE)
        qc = QualityCheck(visual_grounding=True, web_feasibility=True, instruction_quality=True)
        task = verify_and_create_task(candidate, "t1", qc)
        assert task is not None
        assert task.task_id == "t1"

    def test_fails_quality(self):
        profile = generate_video_profile("v1", [{"start": 0, "end": 5,
                                                  "description": "test", "objects": ["item"]}])
        candidate = generate_task_instruction(profile, "amazon.com", TaskCategory.E_COMMERCE)
        qc = QualityCheck(visual_grounding=False, web_feasibility=True, instruction_quality=True)
        task = verify_and_create_task(candidate, "t1", qc)
        assert task is None

    def test_auto_pass(self):
        profile = generate_video_profile("v1", [{"start": 0, "end": 5,
                                                  "description": "test", "objects": ["item"]}])
        candidate = generate_task_instruction(profile, "amazon.com", TaskCategory.E_COMMERCE)
        task = verify_and_create_task(candidate, "t1")
        assert task is not None

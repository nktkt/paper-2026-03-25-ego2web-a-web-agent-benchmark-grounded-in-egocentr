"""Tests for Ego2WebJudge evaluation framework."""

from ego2web.categories import TaskCategory
from ego2web.data_model import AgentEpisode, BenchmarkTask, VideoProfile, WebAction
from ego2web.judge import Ego2WebJudge, MockLLMBackend


def _make_task() -> BenchmarkTask:
    return BenchmarkTask(
        task_id="t1",
        video=VideoProfile(video_id="v1"),
        instruction="On amazon.com, find blue headphones shown in the video, report price.",
        category=TaskCategory.E_COMMERCE,
        target_website="amazon.com",
        visual_cue_annotation="blue headphones",
    )


def _make_episode(response: str = "") -> AgentEpisode:
    return AgentEpisode(
        agent_name="test_agent",
        actions=[
            WebAction(1, "navigate", "https://amazon.com", screenshot_path="s1.png"),
            WebAction(2, "input", "search", "blue headphones", screenshot_path="s2.png"),
            WebAction(3, "click", "product_link", screenshot_path="s3.png"),
        ],
        final_response=response,
    )


class TestMockLLMBackend:
    def test_extract_keypoints(self):
        llm = MockLLMBackend()
        kps = llm.extract_keypoints("Find the blue headphones and report the price")
        assert len(kps) >= 1

    def test_score_screenshot(self):
        llm = MockLLMBackend()
        score = llm.score_screenshot("Find item", "click button", "s1.png")
        assert 1.0 <= score.relevance_score <= 5.0


class TestEgo2WebJudge:
    def test_successful_evaluation(self):
        judge = Ego2WebJudge()
        task = _make_task()
        episode = _make_episode(
            "I found the blue headphones on amazon.com. The price is $29.99 "
            "for the Sony blue headphones shown in the video."
        )
        result = judge.evaluate(task, episode)
        assert result.success is True
        assert len(result.keypoints) > 0
        assert result.confidence > 0

    def test_failed_evaluation(self):
        judge = Ego2WebJudge()
        task = _make_task()
        episode = _make_episode("Error")  # too short, no key terms
        result = judge.evaluate(task, episode)
        assert result.success is False

    def test_screenshot_filtering(self):
        judge = Ego2WebJudge(relevance_threshold=4.0)
        task = _make_task()
        episode = _make_episode("Found blue headphones on amazon with good price reported")
        result = judge.evaluate(task, episode)
        # Only screenshots with relevance >= 4.0 should be selected
        for ss in result.key_screenshots:
            assert ss.relevance_score >= 4.0

    def test_result_to_dict(self):
        judge = Ego2WebJudge()
        task = _make_task()
        episode = _make_episode("Found blue headphones amazon price video shown report")
        result = judge.evaluate(task, episode)
        d = result.to_dict()
        assert "success" in d
        assert "confidence" in d

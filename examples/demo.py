#!/usr/bin/env python3
"""Demo: End-to-end Ego2Web benchmark workflow.

Demonstrates:
1. Loading benchmark tasks
2. Simulating agent episodes
3. Running Ego2WebJudge evaluation
4. Computing benchmark metrics
5. Data generation pipeline

Usage:
    python examples/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ego2web.actions import parse_action_string, validate_action
from ego2web.categories import CATEGORY_LABELS, TaskCategory
from ego2web.data_model import AgentEpisode, WebAction, load_tasks
from ego2web.dataset import Ego2WebDataset
from ego2web.judge import Ego2WebJudge
from ego2web.metrics import compute_benchmark_metrics
from ego2web.pipeline import (
    QualityCheck,
    generate_task_instruction,
    generate_video_profile,
    verify_and_create_task,
)


def main() -> None:
    print("=== Ego2Web Benchmark Demo ===\n")

    # 1. Load sample benchmark tasks
    print("1. Loading benchmark tasks")
    sample_path = Path(__file__).parent / "sample_data.json"
    dataset = Ego2WebDataset.from_json(sample_path)
    print(f"   Loaded {len(dataset)} tasks")

    errors = dataset.validate()
    print(f"   Validation: {'PASS' if not errors else f'{len(errors)} errors'}")

    stats = dataset.statistics()
    print(f"   Categories: {stats['category_distribution']}")

    # 2. Simulate agent episodes
    print("\n2. Simulating agent episodes")
    episodes = []
    for task in dataset.tasks:
        actions = [
            WebAction(step=1, action_type="navigate", target=f"https://{task.target_website}",
                      screenshot_path="screenshots/step1.png"),
            WebAction(step=2, action_type="input", target="search_box",
                      value=task.visual_cue_annotation.split("is ")[-1] if "is " in task.visual_cue_annotation else "query",
                      screenshot_path="screenshots/step2.png"),
            WebAction(step=3, action_type="click", target="first_result",
                      screenshot_path="screenshots/step3.png"),
            WebAction(step=4, action_type="scroll", target="down",
                      screenshot_path="screenshots/step4.png"),
        ]

        response = (
            f"I found information about {task.visual_cue_annotation} on {task.target_website}. "
            f"Based on the video, {task.visual_cue_annotation.lower()}. "
            f"The relevant details from the website are available on the product page."
        )

        episode = AgentEpisode(
            agent_name="demo_agent",
            actions=actions,
            final_response=response,
        )
        episodes.append(episode)
        print(f"   Task {task.task_id}: {len(actions)} actions, response: {len(response)} chars")

    # 3. Run Ego2WebJudge
    print("\n3. Running Ego2WebJudge evaluation")
    judge = Ego2WebJudge(relevance_threshold=3.0)

    results = []
    for task, episode in zip(dataset.tasks, episodes):
        result = judge.evaluate(task, episode)
        results.append(result)
        status = "SUCCESS" if result.success else "FAILURE"
        print(f"   Task {task.task_id} [{CATEGORY_LABELS[task.category]}]: "
              f"{status} (conf={result.confidence:.2f}, "
              f"keypoints={len(result.keypoints)}, "
              f"key_screenshots={len(result.key_screenshots)})")
        print(f"     Reasoning: {result.reasoning}")

    # 4. Compute metrics
    print("\n4. Benchmark metrics")
    categories = [t.category for t in dataset.tasks]
    human_results = [True, True, False]  # simulated human eval

    metrics = compute_benchmark_metrics(results, categories, human_results)
    print(f"   Total tasks: {metrics['total_tasks']}")
    print(f"   Success Rate: {metrics['success_rate']:.1%}")
    print(f"   Agreement Rate: {metrics.get('agreement_rate', 'N/A')}")
    print(f"   Per-category SR: {metrics['per_category_sr']}")

    # 5. Data generation pipeline
    print("\n5. Data generation pipeline demo")
    profile = generate_video_profile(
        video_id="new_video_001",
        captions=[
            {"start": 0, "end": 10, "description": "Person examines a blue backpack",
             "objects": ["blue backpack", "North Face logo"], "actions": ["examining"]},
            {"start": 10, "end": 20, "description": "Person puts on the backpack",
             "objects": ["backpack straps"], "actions": ["wearing"]},
        ],
        duration=20.0,
    )
    print(f"   Video profile:\n{profile.to_text()}")

    candidate = generate_task_instruction(
        profile, "amazon.com", TaskCategory.E_COMMERCE,
    )
    print(f"\n   Generated instruction: {candidate.instruction}")

    qc = QualityCheck(visual_grounding=True, web_feasibility=True, instruction_quality=True)
    task = verify_and_create_task(candidate, "generated_001", qc)
    if task:
        print(f"   Created task: {task.task_id} ({task.category.value})")
    else:
        print("   Task failed quality check")

    # 6. Action parsing
    print("\n6. Action parsing demo")
    for action_str in [
        "navigate https://amazon.com",
        "input search_box 'blue backpack'",
        "click add_to_cart",
        "scroll down",
    ]:
        atype, target, value = parse_action_string(action_str)
        errs = validate_action(atype, target, value)
        status = "VALID" if not errs else f"INVALID: {errs}"
        print(f"   '{action_str}' -> ({atype}, {target}, {value}) [{status}]")

    print("\n=== Demo complete ===")


if __name__ == "__main__":
    main()

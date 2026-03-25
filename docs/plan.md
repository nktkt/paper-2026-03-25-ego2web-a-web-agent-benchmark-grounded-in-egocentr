# Ego2Web MVP Implementation Plan

## Summary

Ego2Web is the first benchmark bridging egocentric video perception with web-agent task
execution. It pairs 500 real first-person video recordings with web tasks requiring visual
understanding, web task planning, and interaction on live websites.

Key contributions:
1. **Ego2Web Benchmark**: 500 video-instruction pairs across 5 task categories
   (E-Commerce 50.3%, Media Retrieval 24.1%, Knowledge Lookup 17%, Local/Maps 6%, Others 2.6%)
2. **Ego2WebJudge**: LLM-as-a-Judge evaluation with 3 stages (keypoint extraction,
   key screenshot selection, final judgment) achieving ~84% agreement with humans
3. **Data Generation Pipeline**: Semi-automatic (MLLM video captioning + LLM task synthesis + human verification)

Paper: arXiv:2603.22529, CVPR 2026. Yu et al., Google DeepMind & UNC Chapel Hill.

## MVP Scope

### In Scope
- Complete data model for Ego2Web benchmark tasks (video-instruction pairs)
- Task categories and metadata schema
- Ego2WebJudge evaluation framework (3-stage pipeline)
- Web action space (navigate, click, input, scroll)
- Data generation pipeline simulation (video profile → task instruction)
- Success Rate and Agreement Rate metrics
- Sample benchmark data loading/validation
- Demo with synthetic task examples

### Explicit Non-goals
- Live browser automation / Playwright integration
- Actual LLM API calls (simulated interface)
- Ego4D video dataset download/processing
- Real web agent execution
- Training any models

## Architecture

```
Ego2Web Benchmark
├── Task Definition
│   ├── EgocentricVideo: V = {f_1, ..., f_t}
│   ├── TaskInstruction: I (text)
│   └── GoalState: G
├── Web Agent Interface
│   ├── Actions: A = {a_1, ..., a_n}  (navigate, click, input, scroll)
│   ├── Screenshots: S = {s_1, ..., s_k}
│   └── AgentResponse: text
├── Ego2WebJudge (Eq. 1: O = Ego2WebJudge(I, v, A, S))
│   ├── Stage 1: Key-Point Identification
│   ├── Stage 2: Key Screenshot Selection (relevance threshold δ)
│   └── Stage 3: Final Outcome Judgment → {Success, Failure}
└── Metrics
    ├── Success Rate (SR)
    └── Agreement Rate (AR) with human evaluation
```

## File Plan

```
src/ego2web/
    __init__.py
    data_model.py         # Task, Video, Action, Episode data classes
    categories.py         # Task categories and website pool
    judge.py              # Ego2WebJudge 3-stage evaluation
    actions.py            # Web action space definitions
    pipeline.py           # Data generation pipeline
    metrics.py            # SR, AR, per-domain metrics
    dataset.py            # Dataset loading/validation
tests/
    test_data_model.py
    test_judge.py
    test_actions.py
    test_metrics.py
    test_pipeline.py
    test_dataset.py
examples/
    demo.py               # End-to-end demo with synthetic data
    sample_data.json      # Sample benchmark entries
```

## Test Plan
1. Data model: serialization, validation, category assignment
2. Judge: 3-stage pipeline correctness, edge cases
3. Actions: action parsing, validation
4. Metrics: SR/AR computation with known inputs
5. Pipeline: video profile → task generation
6. Dataset: loading, filtering, statistics

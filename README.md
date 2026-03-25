# Ego2Web: A Web Agent Benchmark Grounded in Egocentric Videos

**Unofficial MVP implementation** of the paper:

> Shoubin Yu, Lei Shu, Antoine Yang, Yao Fu, Srinivas Sunkara, Maria Wang, Jindong Chen, Mohit Bansal, Boqing Gong.
> "Ego2Web: A Web Agent Benchmark Grounded in Egocentric Videos."
> arXiv:2603.22529, CVPR 2026. Google DeepMind & UNC Chapel Hill.
>
> [Paper](https://arxiv.org/abs/2603.22529) | [Project Page](https://ego2web.github.io/) | [Official Code](https://github.com/Yui010206/Ego2Web) | [Dataset](https://huggingface.co/datasets/Shoubin/Ego2Web)

## What This Project Implements

Ego2Web is the first benchmark bridging egocentric video perception with web-agent task execution. This implementation provides the benchmark framework, evaluation pipeline, and data structures.

### Implemented Components

| Component | Paper Section | Status |
|-----------|--------------|--------|
| Task data model (Video, Instruction, Actions, Goal) | Sec 3.1 | Fully implemented |
| 5 task categories + website pool | Fig 4 | Fully implemented |
| Ego2WebJudge 3-stage evaluation (Eq. 1) | Sec 4 | Fully implemented |
| Web action space (navigate, click, input, scroll) | Fig 2 | Fully implemented |
| Data generation pipeline (video profile -> task) | Sec 3.2 | Template-based |
| Success Rate & Agreement Rate metrics | Sec 5 | Fully implemented |
| Per-category SR breakdown | Tab 3 | Fully implemented |
| Dataset loading, validation, statistics | - | Fully implemented |
| Sample benchmark data | - | 3 examples |

### Intentionally Omitted

- **Live browser automation**: No Playwright/Selenium integration
- **Actual LLM API calls**: Pluggable interface with mock backend
- **Ego4D video processing**: No frame extraction from real videos
- **Real 500-task dataset**: Use the [official dataset](https://huggingface.co/datasets/Shoubin/Ego2Web)
- **Agent execution**: No real web agent implementations

## Project Structure

```
src/ego2web/
    data_model.py         # Task, Video, Action, Episode data classes
    categories.py         # 5 task categories and website pool
    judge.py              # Ego2WebJudge 3-stage evaluation framework
    actions.py            # Web action space (navigate/click/input/scroll)
    pipeline.py           # Data generation pipeline
    metrics.py            # SR, AR, per-domain metrics
    dataset.py            # Dataset loading, validation, statistics
tests/                    # 49 unit tests
examples/
    demo.py               # End-to-end demo
    sample_data.json      # 3 sample benchmark tasks
```

## Requirements

- Python >= 3.10

## Installation

```bash
git clone https://github.com/<user>/paper-2026-03-25-ego2web-a-web-agent-benchmark-grounded-in-egocentr.git
cd paper-2026-03-25-ego2web-a-web-agent-benchmark-grounded-in-egocentr
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### Loading and Evaluating Tasks

```python
from ego2web.dataset import Ego2WebDataset
from ego2web.judge import Ego2WebJudge
from ego2web.data_model import AgentEpisode, WebAction
from ego2web.metrics import compute_benchmark_metrics

# Load benchmark
dataset = Ego2WebDataset.from_json("examples/sample_data.json")

# Simulate agent episode
episode = AgentEpisode(
    agent_name="my_agent",
    actions=[WebAction(1, "navigate", "https://amazon.com")],
    final_response="Found the item, price is $29.99",
)

# Evaluate with Ego2WebJudge
judge = Ego2WebJudge()
result = judge.evaluate(dataset[0], episode)
print(f"Success: {result.success}, Confidence: {result.confidence:.2f}")
```

### Custom LLM Backend

```python
from ego2web.judge import LLMBackend, Ego2WebJudge

class MyLLMBackend(LLMBackend):
    def extract_keypoints(self, instruction):
        # Call your LLM API here
        ...
    def score_screenshot(self, instruction, action_desc, screenshot_path):
        ...
    def final_judgment(self, instruction, keypoints, screenshots, ...):
        ...

judge = Ego2WebJudge(llm_backend=MyLLMBackend())
```

## Example

```bash
python examples/demo.py
```

## Testing

```bash
python -m pytest tests/ -v
ruff check src/ tests/
```

## Limitations

1. **No live browser**: Framework only; no real web interaction
2. **Mock LLM backend**: Real evaluation requires LLM API (GPT-4o, Gemini, etc.)
3. **Template-based generation**: Real pipeline uses GPT-5 for task synthesis
4. **No video processing**: Videos represented as metadata/captions only

## Future Work

- Integrate with Playwright for live browser evaluation
- Add real LLM backends (OpenAI, Google, Anthropic APIs)
- Connect to official Ego2Web dataset from HuggingFace
- Implement agent architectures (SeeAct, Browser Use)

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with Google DeepMind, UNC Chapel Hill, or the original authors.
For the official benchmark, visit [ego2web.github.io](https://ego2web.github.io/).

# autoresearch-agents

> *Autonomous AI Agent Architecture Optimizer*
> **What Karpathy's `autoresearch` does for neural networks, this does for AI agents.**

You give it your agent's code and a benchmark. It runs overnight, analyzes failures, rewrites the architecture, and evolves your agent through dozens of experiments. You wake up to a better agent.

## How It Works

The repo has three files that matter:

- **`agent.py`** — your AI agent's code. This is the single file the system edits. It must export a `run_agent(query: str) -> str` function.
- **`benchmark.json`** — your test scenarios. Each task has a query, expected output, and scoring mode.
- **`program.md`** — instructions for the Meta-Agent (the AI researcher). You can customize its research strategy.

The system uses a powerful frontier LLM (GPT-4o, Claude 3.5 Sonnet) as a **Meta-Agent** that:
1. **Reads** your agent's code and failure traces
2. **Hypothesizes** why it's failing specific tasks
3. **Rewrites** the code to fix the root cause
4. **Evaluates** the new version on the benchmark
5. **Keeps** improvements, **reverts** regressions
6. **Repeats** overnight

```
┌─ Analyze ──→ Hypothesize ──→ Mutate ──→ Evaluate ──→ Decide ─┐
│                                                                │
└────────────────── Repeat until budget exhausted ───────────────┘
```

## Quick Start

**Requirements:** Python 3.10+, an OpenAI or Anthropic API key.

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/autoresearch-agents.git
cd autoresearch-agents

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API key
export OPENAI_API_KEY="sk-..."

# 4. (Optional) Run the benchmark manually first to see baseline
python evaluate.py

# 5. Start the autonomous research loop
python autoresearch.py
```

Leave it running overnight. Check `experiment_log.jsonl` in the morning.

## Configuration

Edit `config.yaml` to control everything:

```yaml
meta_agent:
  provider: "openai"           # or "anthropic"
  model: "gpt-4o"              # the AI researcher model
  api_key_env: "OPENAI_API_KEY"

budget:
  max_experiments: 50          # stop after 50 mutations
  max_cost_usd: 10.00         # hard stop at $10
  max_wall_time_hours: 8.0    # hard stop after 8 hours

evaluation:
  default_scorer: "contains"   # "exact_match", "contains", or "llm_judge"
```

## Benchmark Format

```json
[
  {
    "id": "math_01",
    "query": "What is 15 + 27?",
    "expected": "42",
    "scorer": "exact_match"
  },
  {
    "id": "reasoning_01",
    "query": "Is 100 a perfect square?",
    "expected_contains": ["yes", "10"],
    "scorer": "contains"
  }
]
```

Three scoring modes:
- **`exact_match`** — agent output must contain the exact expected string
- **`contains`** — agent output must contain all strings in `expected_contains`
- **`llm_judge`** — a cheap LLM evaluates if the answer is acceptable

## Project Structure

```
autoresearch-agents/
├── autoresearch.py          # Main loop (the brain)
├── evaluate.py              # Benchmark runner + scoring
├── mutate.py                # Code mutation + pre-flight checks
├── trace.py                 # Execution trace collector
├── agent.py                 # THE FILE being optimized
├── program.md               # Meta-Agent instructions
├── config.yaml              # Configuration
├── benchmark.json           # Test scenarios
├── experiment_log.jsonl     # Auto-generated experiment history
├── examples/
│   └── simple_agent.py      # Example: plain Python agent
└── README.md
```

## How It Understands Your Agent

The Meta-Agent uses two techniques:

1. **Static Analysis** — reads your Python code to understand the architecture (prompts, tools, routing logic, state schema, error handling)
2. **Dynamic Analysis** — reads execution traces from failed benchmark tasks to see exactly WHERE and WHY the agent broke

It then combines both to formulate a specific hypothesis and produce improved code.

## Safety & Budget

- **Subprocess sandboxing**: each benchmark task runs in an isolated subprocess with enforced timeouts
- **Pre-flight validation**: syntax check + import check before any evaluation
- **Auto-retry**: if the Meta-Agent writes code with errors, it gets 3 chances to fix it
- **Budget hard-stops**: configurable limits on cost ($), experiments (#), and wall time (hours)
- **Git integration**: auto-commits improvements, auto-reverts regressions

## Observability

Tracing is pluggable (configured in `config.yaml`):

| Backend | Cost | Setup |
|---|---|---|
| **Local JSON** (default) | Free | Nothing — just works |
| **LangSmith** | Paid (free tier) | Set `LANGSMITH_API_KEY` |
| **Langfuse** | Free (self-host) | Set `LANGFUSE_HOST` |

## Design Philosophy

- **< 1000 lines of code.** Small enough to read in 10 minutes, hack in an hour.
- **Framework-agnostic.** Your `agent.py` can use LangChain, LangGraph, CrewAI, AutoGen, or raw API calls.
- **Free by default.** No paid dependencies required. Local tracing, open-source everything.
- **Single file editing.** Like Karpathy's original: one file, one metric, reviewable diffs.

## Inspired By

- [karpathy/autoresearch](https://github.com/karpathy/autoresearch) — the original vision for autonomous ML research

## License

MIT

# AutoResearch-Agents — Final Architecture & Build Plan

> Autonomous AI Agent Architecture Optimizer
> *"What Karpathy's autoresearch does for neural networks, this does for AI agents."*

---

## 1. What We Are Building

A **general-purpose, open-source framework** that takes any existing AI agent codebase, runs it against a user-defined benchmark, identifies architectural flaws from execution traces, and autonomously rewrites the agent's code to optimize its performance — all in a loop that runs overnight.

**What it is NOT:**
- ❌ Not a prompt-only optimizer (it rewrites actual Python code — routing, state, tools, error handling)
- ❌ Not a new agent framework (it works WITH LangGraph, CrewAI, AutoGen, or plain Python)
- ❌ Not inventing new paradigms from scratch (it restructures and optimizes existing architectures)

---

## 2. How It Understands Any Agent

The Meta-Agent uses two complementary analysis techniques:

### Static Analysis (Reading the Code)
- Reads all Python files the user marks as "editable"
- The frontier LLM (Claude / GPT-4o / GPT-5) inherently understands LangGraph graphs, CrewAI crews, ReAct loops, tool definitions, state schemas, and prompt templates
- Builds a mental model: "This agent has 3 nodes, 2 tools, and routes based on query_type"

### Dynamic Analysis (Reading the Execution Traces)
- After running the benchmark, collects step-by-step execution logs for every failed task
- Logs include: which LLM was called, what prompt was sent, what the LLM returned, which tool was invoked, what the tool returned, and where the agent stopped
- The Meta-Agent reads these traces to understand WHERE and WHY the agent failed

### Synthesis
- Combines code understanding + failure traces → formulates a specific hypothesis
- Example: "The agent failed because the search tool returned empty results and there's no fallback node. I'll add an error recovery edge and a retry mechanism."

---

## 3. Technical Architecture

```mermaid
graph TD
    subgraph UserProvides [User Provides]
        CFG[config.yaml<br/>API keys, model, budget]
        AF[agent files<br/>The code to optimize]
        BM[benchmark.json<br/>Test scenarios + expected outcomes]
    end

    subgraph ControlPlane [Control Plane - autoresearch.py]
        HG[Hypothesis Generator<br/>Frontier LLM as AI Researcher]
        MU[Mutation Engine<br/>Code Patcher + Syntax Validator]
        SM[State Manager<br/>Git + experiment_log.jsonl]
        BC[Budget Controller<br/>Token + Cost Tracker]
    end

    subgraph Arena [Arena - evaluate.py]
        SB[Sandbox Runner<br/>subprocess with timeout]
        TR[Trace Collector<br/>Local JSON or LangSmith/Langfuse]
        SC[Scorer<br/>Exact Match / LLM-as-Judge / Custom]
    end

    CFG --> HG
    AF --> HG
    BM --> SB

    HG -- "1. Hypothesis + Code Diff" --> MU
    MU -- "2. Applies changes" --> AF
    MU -- "2b. Pre-flight: lint + import check" --> MU
    AF -- "3. Runs agent on benchmark" --> SB
    SB -- "4. Collects traces" --> TR
    TR -- "5. Scores results" --> SC
    SC -- "6. Metrics + Failed Traces" --> HG
    SC -- "6b. Log experiment" --> SM
    SM -- "7. git commit or git revert" --> AF
    BC -- "Kills loop if budget exceeded" --> HG

    style HG fill:#f9f,stroke:#333,stroke-width:2px
    style AF fill:#bbf,stroke:#333,stroke-width:2px
    style BC fill:#fbb,stroke:#333,stroke-width:2px
```

---

## 4. Gaps Identified in Previous Plan & Solutions

### Gap 1: No Standard Interface for "Any Agent"
**Problem:** We said "works with any agent" but never defined HOW the user plugs their agent in.
**Solution:** The user must expose a single entry point function:
```python
# agent.py (or whatever file the user designates)
def run_agent(query: str, context: dict = None) -> str:
    """The Meta-Agent will call this function during evaluation."""
    # ... user's agent logic here ...
    return answer
```
This is the ONLY contract. Inside `run_agent()`, the user can use LangGraph, CrewAI, raw OpenAI calls, or anything else. Our framework just calls this function and checks the output.

### Gap 2: Single File vs Multi-File
**Problem:** Karpathy restricts edits to ONE file for simplicity. We said "multi-file" but that explodes complexity.
**Solution:** **Start with single-file for MVP (like Karpathy)**. The user designates ONE file (default: [agent.py](file:///d:/GEN%20AI%20internship%20work/ResumeIntelligenceResearch/Resume-Intelligence-system/app/workflows/intelligent_agent.py)) as the "editable" file. The Meta-Agent can only modify that file. This keeps diffs reviewable and rollbacks clean. Multi-file support comes in v2.

### Gap 3: No Cost / Budget Controls
**Problem:** 100 experiments × 20 benchmarks = 2000+ LLM calls. No spending cap.
**Solution:** Add a `config.yaml` with explicit budget limits:
```yaml
meta_agent:
  model: "claude-sonnet-4-20250514"
  api_key_env: "ANTHROPIC_API_KEY"
  max_experiments: 50           # Stop after 50 mutations
  max_cost_usd: 10.00           # Hard stop at $10 total spend

target_agent:
  timeout_seconds: 60           # Kill any single benchmark run after 60s
  max_steps: 20                 # Max LLM calls per benchmark query

evaluation:
  scorer: "exact_match"         # or "llm_judge" or "custom"
  judge_model: "gpt-4o-mini"   # Only used if scorer = "llm_judge"
```

### Gap 4: No Sandboxing
**Problem:** Mutated code could delete files, make unwanted API calls, or loop forever.
**Solution:** Run the Target Agent in a `subprocess` with:
- `timeout` enforcement (kill after N seconds)
- `max_steps` counter (kill after N LLM calls)
- No filesystem write access outside the sandbox directory
- Network access restricted to only the LLM API endpoints

### Gap 5: Evaluation Format is Vague
**Problem:** How does the user define "expected outcomes"? What does `benchmark.json` look like?
**Solution:** Three scoring modes:
```json
// benchmark.json
[
  {
    "query": "What is 21 * 2?",
    "expected": "42",
    "scorer": "exact_match"
  },
  {
    "query": "Find Python developers in Bangalore",
    "expected_tool": "database_search",
    "expected_contains": ["Python", "Bangalore"],
    "scorer": "contains"
  },
  {
    "query": "Summarize this candidate's experience",
    "reference_answer": "The candidate has 5 years of backend development...",
    "scorer": "llm_judge"
  }
]
```

### Gap 6: No Experiment Deduplication
**Problem:** The Meta-Agent might try the same failed idea twice.
**Solution:** Maintain `experiment_log.jsonl` with every past hypothesis, diff, and result. Feed the last N experiments into the Meta-Agent's context so it knows what was already tried and failed.

### Gap 7: No Pre-Flight Validation
**Problem:** Going straight from "write code" to "run benchmark" without checking syntax.
**Solution:** After the Mutation Engine applies the diff:
1. Run `py_compile.compile("agent.py")` — catches syntax errors
2. Run `importlib.import_module("agent")` — catches missing imports
3. If either fails, ask the Meta-Agent to fix the error (up to 3 retries)
4. Only proceed to benchmark if pre-flight passes

### Gap 8: LangSmith Listed as Required but Should Be Optional
**Problem:** Previous plan put LangSmith in Day 2 as a core dependency.
**Solution:** Tracing is a pluggable module:
- **Default (free):** Local JSON trace logger built into our framework
- **Optional:** LangSmith (if `LANGSMITH_API_KEY` is set)
- **Optional:** Langfuse (if `LANGFUSE_HOST` is set)

### Gap 9: No Config File
**Problem:** User has nowhere to put API keys, model choices, or budget limits.
**Solution:** `config.yaml` (shown above in Gap 3) is the single source of configuration.

### Gap 10: Dummy Agent is Framework-Specific
**Problem:** We said "build a LangChain/LangGraph dummy" but the tool is framework-agnostic.
**Solution:** Ship TWO example agents:
1. `examples/simple_agent.py` — Plain Python (no framework, just OpenAI API calls)
2. `examples/langgraph_agent.py` — LangGraph-based agent
Both implement the same `run_agent()` interface.

---

## 5. Repository Structure

```
autoresearch-agents/
├── autoresearch.py          # Main orchestrator (the loop)
├── evaluate.py              # Arena: runs benchmark, collects traces, scores
├── mutate.py                # Mutation Engine: applies diffs, pre-flight checks
├── trace.py                 # Pluggable tracing (local JSON / LangSmith / Langfuse)
├── config.yaml              # User configuration (API keys, budget, model)
├── program.md               # Meta-Agent system prompt (the "researcher instructions")
├── benchmark.json           # User-defined test scenarios
├── agent.py                 # THE SINGLE FILE the Meta-Agent edits
├── experiment_log.jsonl     # Auto-generated log of all experiments
├── examples/
│   ├── simple_agent.py      # Example: plain Python agent
│   ├── langgraph_agent.py   # Example: LangGraph agent
│   └── benchmark_math.json  # Example: math benchmark
├── README.md                # The open-source README
└── pyproject.toml           # Dependencies
```

---

## 6. The Autonomous Loop (Detailed)

```
┌─────────────────────────────────────────────────────────┐
│ STEP 0: INITIALIZE                                       │
│ - Load config.yaml                                       │
│ - Load benchmark.json                                    │
│ - Read current agent.py                                  │
│ - Read experiment_log.jsonl (past experiments)           │
│ - Initialize budget tracker ($0.00 / $10.00)            │
└───────────────────────┬─────────────────────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 1: EVALUATE CURRENT STATE        │
    │ - Run agent.py on all benchmark tasks │
    │ - Collect traces (local JSON)          │
    │ - Calculate baseline score            │
    │ - Identify failed tasks + traces      │
    └───────────────────┬───────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 2: HYPOTHESIZE                   │
    │ - Send to Meta-Agent:                 │
    │   • Current agent.py code             │
    │   • Failed task traces                │
    │   • Last 10 experiment summaries      │
    │ - Meta-Agent returns:                 │
    │   • Hypothesis (text)                 │
    │   • New agent.py (full file rewrite)  │
    └───────────────────┬───────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 3: PRE-FLIGHT                    │
    │ - Syntax check (py_compile)           │
    │ - Import check (importlib)            │
    │ - If fail → ask Meta-Agent to fix     │
    │   (up to 3 retries)                   │
    │ - If still fail → skip this experiment│
    └───────────────────┬───────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 4: EVALUATE NEW VERSION          │
    │ - Run modified agent.py on benchmark  │
    │ - Each task in subprocess w/ timeout  │
    │ - Calculate new score                 │
    └───────────────────┬───────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 5: DECIDE                        │
    │ - If new_score > best_score:          │
    │   → git commit, update best           │
    │ - If new_score == best_score AND       │
    │   new_cost < best_cost:               │
    │   → git commit (efficiency win)       │
    │ - Else:                               │
    │   → git revert                        │
    │ - Log experiment to jsonl             │
    └───────────────────┬───────────────────┘
                        │
    ┌───────────────────▼───────────────────┐
    │ STEP 6: BUDGET CHECK                  │
    │ - If total_cost > max_cost → STOP     │
    │ - If experiments > max_experiments    │
    │   → STOP                              │
    │ - Else → GOTO STEP 2                  │
    └───────────────────────────────────────┘
```

---

## 7. Observability (Pluggable — Free by Default)

| Feature | Local JSON (Free) | LangSmith (Paid) | Langfuse (Self-hosted) |
|---|---|---|---|
| Step-by-step traces | ✅ | ✅ | ✅ |
| Token counting | ✅ | ✅ | ✅ |
| Latency per step | ✅ | ✅ | ✅ |
| Visual dashboard | ❌ | ✅ | ✅ |
| Trace comparison | ❌ | ✅ | ✅ |
| Cost | Free | $39+/mo | Free (self-host) |

**Default:** Local JSON tracing. Zero external dependencies.

---

## 8. Step-by-Step Build Plan (Revised)

### Phase 1: Core Scaffolding (~3 hours)
1. Create repo structure (all files listed above)
2. Write `config.yaml` schema with defaults
3. Write `benchmark.json` with 15 example math/logic tasks
4. Write `examples/simple_agent.py` (a deliberately bad agent that scores ~40%)
5. Write the `run_agent()` interface contract

### Phase 2: Evaluation Engine (~3 hours)
6. Write `evaluate.py` — runs agent on benchmark, captures stdout/stderr
7. Build the local JSON trace collector in `trace.py`
8. Implement 3 scorers: `exact_match`, `contains`, `llm_judge`
9. Add subprocess sandboxing with timeout enforcement
10. Output `eval_results.json` with per-task pass/fail + traces

### Phase 3: Mutation Engine (~2 hours)
11. Write `mutate.py` — receives full file content from Meta-Agent, writes to [agent.py](file:///d:/GEN%20AI%20internship%20work/ResumeIntelligenceResearch/Resume-Intelligence-system/app/workflows/intelligent_agent.py)
12. Add pre-flight validation (syntax + import check)
13. Add auto-retry on syntax errors (up to 3 rounds)
14. Integrate git: `git stash` before mutation, `git commit`/`git stash pop` after

### Phase 4: The Brain (~3 hours)
15. Draft `program.md` — the Meta-Agent's system prompt
16. Write `autoresearch.py` — the main loop orchestrator
17. Implement experiment history tracking (`experiment_log.jsonl`)
18. Add budget controller (token counting + USD estimation)
19. Wire everything: Hypothesize → Mutate → Pre-flight → Evaluate → Decide → Repeat

### Phase 5: Polish & Open Source (~2 hours)
20. Write [README.md](file:///d:/GEN%20AI%20internship%20work/ResumeIntelligenceResearch/Resume-Intelligence-system/README.md) (vision, quickstart, architecture diagram)
21. Add `pyproject.toml` with minimal dependencies
22. Run 10+ experiments to validate the loop works end-to-end
23. Record a demo showing the agent improving from 40% → 80%+ overnight
24. Publish to GitHub

---

## 9. Meta-Agent Model Requirements

| Role | Model | Why |
|---|---|---|
| **Meta-Agent** (Hypothesis Generator) | Claude 3.5 Sonnet / GPT-4o / GPT-5 | Must understand complex codebases, reason about architecture, and write bug-free Python |
| **Target Agent** (Being Optimized) | Any model the user wants | Could be GPT-4o-mini, Llama 3, Gemini Flash — the tool optimizes the architecture around whatever model the user chooses |
| **Evaluator Judge** (Optional) | GPT-4o-mini | Only used when scorer = "llm_judge". Cheap and fast. |

---

## 10. Why the Market Needs This

1. **"Vibes-Based Engineering" is the status quo.** Developers manually tweak prompts, run 3 tests, and ship. There is no automated, empirical optimization loop for agents.
2. **Evaluation tools exist (LangSmith, Braintrust, Arize) but none of them CLOSE THE LOOP.** They show you what failed — but YOU still have to figure out the fix manually. Our tool reads the failure and writes the fix automatically.
3. **Karpathy proved the paradigm works for ML.** The AI agent space is 2-3 years behind ML in tooling maturity. This tool bridges that gap.
4. **Every AI startup building agents needs this.** Whether they're building customer support bots, coding assistants, or recruitment agents — they all face the same problem: "My agent works 70% of the time, how do I get to 95%?" Our tool answers that question overnight.

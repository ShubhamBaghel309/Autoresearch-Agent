# AutoResearch-Agents

<p align="center">
  <img src="assets/autoresearch-loop.svg" alt="Animated AutoResearch loop" width="920">
</p>

<p align="center">
  <strong>The overnight loop for improving AI agents.</strong>
  <br>
  Read code. Run evals. Inspect failures. Rewrite the agent. Keep the wins.
</p>

<p align="center">
  AutoResearch-Agents takes an existing agent, benchmarks it, studies the misses,
  proposes code changes, validates them, and keeps only the improvements.
</p>

## What It Is

This repo is a small autonomous research loop for agent engineering.

It does not just tweak prompts. It can improve the target agent's:

- prompts
- tool use
- routing
- retries
- control flow
- error handling

The default setup keeps the editing surface simple: one target file, one benchmark,
one evolving experiment log.

## The Loop

```text
baseline -> failed traces -> hypothesis -> patch -> preflight -> benchmark -> keep or revert -> repeat
```

That gives you a workflow that feels closer to running experiments than manually
babysitting every agent change.

## Quick Start

```bash
pip install -r requirements.txt
```

```powershell
$env:OPENAI_API_KEY="sk-..."
python evaluate.py
python autoresearch.py
```

Optional extras:

```powershell
python cli.py benchgen --project .
python cli.py dashboard
```

## What You Provide

- `agent.py` - the target agent with `run_agent(query: str) -> str`
- `benchmark.json` - eval tasks and scoring rules
- `config.yaml` - model, budget, tracing, and git behavior
- `program.md` - instructions for the meta-agent

## Why This Repo Is Fun

- Small enough to understand quickly
- Works with plain Python agents and framework-based agents
- Includes benchmark generation, tracing, and an optional dashboard
- Keeps the "one experiment at a time" spirit of `autoresearch`

## Repo Map

```text
autoresearch.py   orchestrator for the research loop
evaluate.py       benchmark runner and scoring
mutate.py         patching, backup, rollback, and validation
context.py        codebase context builder
trace.py          local tracing and trace structures
cli.py            CLI entrypoints
dashboard.py      optional live dashboard
agent.py          default editable target agent
benchmark.json    benchmark tasks
config.yaml       system configuration
program.md        meta-agent instructions
examples/         sample agents and benchmark
```

## Inspired By

This project is directly inspired by Andrej Karpathy's `autoresearch`, but aimed at
AI agent code instead of neural network training code.

## License

MIT

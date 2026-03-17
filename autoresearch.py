"""
autoresearch.py — The Main Orchestrator
========================================
This is the brain of AutoResearch-Agents. It connects:
  - The Hypothesis Generator (Meta-Agent / frontier LLM)
  - The Mutation Engine (mutate.py)
  - The Evaluation Arena (evaluate.py)
  - The Budget Controller
  - The Experiment Logger

It runs the autonomous loop:
  Analyze → Hypothesize → Mutate → Pre-flight → Evaluate → Decide → Repeat

Usage:
    python autoresearch.py
    python autoresearch.py --config config.yaml
"""

import os
import re
import sys
import json
import time
import yaml
import argparse
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

# Try to import anthropic if available
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

from evaluate import run_evaluation
from mutate import apply_mutation, rollback, backup_file, restore_backup, git_commit, apply_diff
from context import CodebaseContext


# ─────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def load_program(program_path: str = "program.md") -> str:
    """Load the Meta-Agent's system prompt from program.md."""
    with open(program_path, "r", encoding="utf-8") as f:
        return f.read()


# ─────────────────────────────────────────────────────────
# Budget Controller
# ─────────────────────────────────────────────────────────

class BudgetController:
    """Tracks token usage and estimated costs. Hard-stops when budget is exceeded."""
    
    # Approximate costs per 1M tokens (as of 2025)
    COST_TABLE = {
        "gpt-4o":            {"input": 2.50, "output": 10.00},
        "gpt-4o-mini":       {"input": 0.15, "output": 0.60},
        "gpt-4.1":           {"input": 2.00, "output": 8.00},
        "gpt-4.1-mini":      {"input": 0.40, "output": 1.60},
        "gpt-4.1-nano":      {"input": 0.10, "output": 0.40},
        "o3-mini":           {"input": 1.10, "output": 4.40},
        "claude-sonnet-4-20250514":  {"input": 3.00, "output": 15.00},
        "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    }
    
    def __init__(self, max_cost_usd: float = 10.0, max_experiments: int = 50,
                 max_wall_time_hours: float = 8.0):
        self.max_cost_usd = max_cost_usd
        self.max_experiments = max_experiments
        self.max_wall_time_hours = max_wall_time_hours
        
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self.estimated_cost_usd = 0.0
        self.experiment_count = 0
        self.start_time = time.time()

    def add_usage(self, model: str, tokens_in: int, tokens_out: int):
        """Record token usage and update cost estimate."""
        self.total_tokens_in += tokens_in
        self.total_tokens_out += tokens_out
        
        costs = self.COST_TABLE.get(model, {"input": 5.0, "output": 15.0})
        cost = (tokens_in / 1_000_000 * costs["input"] +
                tokens_out / 1_000_000 * costs["output"])
        self.estimated_cost_usd += cost

    def increment_experiment(self):
        self.experiment_count += 1

    def check_budget(self) -> tuple[bool, str]:
        """Check if we're within budget. Returns (within_budget, reason)."""
        if self.estimated_cost_usd >= self.max_cost_usd:
            return False, f"Cost limit reached: ${self.estimated_cost_usd:.2f} >= ${self.max_cost_usd:.2f}"
        
        if self.experiment_count >= self.max_experiments:
            return False, f"Experiment limit reached: {self.experiment_count} >= {self.max_experiments}"
        
        elapsed_hours = (time.time() - self.start_time) / 3600
        if elapsed_hours >= self.max_wall_time_hours:
            return False, f"Wall time limit reached: {elapsed_hours:.1f}h >= {self.max_wall_time_hours}h"
        
        return True, "Within budget"

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        return (
            f"Budget: ${self.estimated_cost_usd:.2f}/${self.max_cost_usd:.2f} | "
            f"Experiments: {self.experiment_count}/{self.max_experiments} | "
            f"Tokens: {self.total_tokens_in + self.total_tokens_out:,} | "
            f"Time: {elapsed/3600:.1f}h/{self.max_wall_time_hours}h"
        )


# ─────────────────────────────────────────────────────────
# Experiment Logger
# ─────────────────────────────────────────────────────────

class ExperimentLogger:
    """Logs every experiment to a JSONL file for the Meta-Agent to learn from."""
    
    def __init__(self, log_file: str = "experiment_log.jsonl"):
        self.log_file = log_file
        self.experiments: list[dict] = []
        self._load_existing()

    def _load_existing(self):
        """Load existing experiments from the log file."""
        if os.path.exists(self.log_file):
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.experiments.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    def log(self, experiment: dict):
        """Append an experiment to the log."""
        experiment["timestamp"] = datetime.now(timezone.utc).isoformat()
        self.experiments.append(experiment)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(experiment, default=str) + "\n")

    def get_recent(self, n: int = 10) -> list[dict]:
        """Get the last N experiments for context."""
        return self.experiments[-n:]

    def get_summary_for_prompt(self, n: int = 10) -> str:
        """Format recent experiments as context for the Meta-Agent."""
        recent = self.get_recent(n)
        if not recent:
            return "No previous experiments."
        
        lines = ["## Recent Experiment History\n"]
        for exp in recent:
            status = "✓ KEPT" if exp.get("kept", False) else "✗ REVERTED"
            score = exp.get("score", 0)
            hypothesis = exp.get("hypothesis", "N/A")[:200]
            lines.append(
                f"- **Experiment #{exp.get('id', '?')}** [{status}] "
                f"Score: {score}% — {hypothesis}"
            )
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────
# Meta-Agent (Hypothesis Generator)
# ─────────────────────────────────────────────────────────

def call_meta_agent(
    provider: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_message: str,
    temperature: float = 0.7
) -> tuple[str, int, int]:
    """
    Call the frontier LLM to generate a hypothesis and new code.
    Returns: (response_text, tokens_in, tokens_out)
    """
    if provider == "openai":
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=temperature,
            max_tokens=8192
        )
        text = response.choices[0].message.content
        usage = response.usage
        return text, usage.prompt_tokens, usage.completion_tokens
    
    elif provider == "anthropic":
        if not HAS_ANTHROPIC:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=8192,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ],
            temperature=temperature
        )
        text = response.content[0].text
        return text, response.usage.input_tokens, response.usage.output_tokens
    
    else:
        raise ValueError(f"Unknown provider: {provider}")


def extract_code_from_response(response: str) -> tuple[str, str]:
    """
    Extract the hypothesis and Python code from the Meta-Agent's response.
    Returns: (hypothesis, code)
    """
    # Extract hypothesis (everything before the first code block)
    hypothesis = ""
    code_match = re.search(r'```python\s*\n(.*?)```', response, re.DOTALL)
    
    if code_match:
        hypothesis = response[:code_match.start()].strip()
        code = code_match.group(1).strip()
    else:
        # Try without language specifier
        code_match = re.search(r'```\s*\n(.*?)```', response, re.DOTALL)
        if code_match:
            hypothesis = response[:code_match.start()].strip()
            code = code_match.group(1).strip()
        else:
            # No code block found — treat entire response as hypothesis
            hypothesis = response.strip()
            code = ""
    
    return hypothesis, code


def build_meta_agent_prompt(
    current_code: str,
    eval_report: dict,
    experiment_history: str,
    agent_file: str = "agent.py",
    codebase_context: str = ""
) -> str:
    """Build the user message for the Meta-Agent with all the context."""
    
    summary = eval_report.get("summary", {})
    failed_tasks = eval_report.get("failed_tasks", [])
    
    # Format failed tasks
    failed_details = []
    for task in failed_tasks[:10]:  # Limit to 10 failed tasks to save tokens
        failed_details.append(
            f"  - Task '{task['task_id']}' ({task.get('category', '?')}): "
            f"Query: \"{task['query'][:100]}\"\n"
            f"    Agent Output: \"{str(task.get('agent_output', 'None'))[:200]}\"\n"
            f"    Error: {task.get('error', 'None')}\n"
            f"    Scorer: {task.get('scorer', '?')}"
        )
    
    failed_text = "\n".join(failed_details) if failed_details else "  (none)"
    
    prompt = f"""## Current Agent Code ({agent_file})

```python
{current_code}
```

## Latest Evaluation Results

- **Score:** {summary.get('success_rate', 0)}% ({summary.get('passed', 0)}/{summary.get('total_tasks', 0)} tasks passed)
- **Average Score:** {summary.get('avg_score', 0)}
- **Total Latency:** {summary.get('total_latency_ms', 0):.0f}ms

### Failed Tasks:
{failed_text}

### Category Breakdown:
{json.dumps(summary.get('categories', {}), indent=2)}

{experiment_history}

{codebase_context}

## Your Task

Analyze the failed tasks above. Form a specific hypothesis about WHY they failed.
Then produce a complete, improved version of `{agent_file}` that fixes the issues.

Remember:
1. The `run_agent(query: str) -> str` function signature MUST be preserved.
2. Be scientific — focus on fixing the root cause of the failures.
3. Don't repeat experiments that already failed (see history above).
4. Use the Codebase Overview above to understand the full project structure.
5. Output the COMPLETE file contents in a Python code block.
"""
    return prompt


# ─────────────────────────────────────────────────────────
# Main Autonomous Loop
# ─────────────────────────────────────────────────────────

def run_autoresearch(config_path: str = "config.yaml"):
    """
    The main autonomous research loop.
    
    1. Evaluate current agent
    2. Ask Meta-Agent for hypothesis + improved code
    3. Apply mutation (with pre-flight checks)
    4. Evaluate new agent
    5. Keep or revert based on score
    6. Repeat until budget exhausted
    """
    # Load configuration
    config = load_config(config_path)
    program = load_program("program.md")
    
    meta_config = config.get("meta_agent", {})
    budget_config = config.get("budget", {})
    agent_file = config.get("target_agent", {}).get("editable_file", "agent.py")
    benchmark_file = config.get("evaluation", {}).get("benchmark_file", "benchmark.json")
    git_enabled = config.get("git", {}).get("enabled", True)
    commit_prefix = config.get("git", {}).get("commit_message_prefix", "[autoresearch]")
    
    provider = meta_config.get("provider", "openai")
    model = meta_config.get("model", "gpt-4o")
    api_key_env = meta_config.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    temperature = meta_config.get("temperature", 0.7)
    
    if not api_key:
        print(f"\n[!] ERROR: {api_key_env} environment variable not set!")
        print(f"    Set it with: export {api_key_env}=your-api-key")
        sys.exit(1)
    
    # Initialize components
    budget = BudgetController(
        max_cost_usd=budget_config.get("max_cost_usd", 10.0),
        max_experiments=budget_config.get("max_experiments", 50),
        max_wall_time_hours=budget_config.get("max_wall_time_hours", 8.0)
    )
    logger = ExperimentLogger()
    
    # Initialize Codebase Context Engine (v2.0)
    codebase_config = config.get("codebase", {})
    codebase_ctx = None
    codebase_context_str = ""
    if codebase_config.get("project_root"):
        print("\n[Context] Building codebase context...")
        codebase_ctx = CodebaseContext(
            project_root=codebase_config.get("project_root", "."),
            include_patterns=codebase_config.get("include", ["**/*.py"]),
            exclude_patterns=codebase_config.get("exclude", []),
            in_scope_files=codebase_config.get("in_scope_files", [agent_file]),
            context_files=codebase_config.get("context_files", []),
            max_prompt_tokens=codebase_config.get("max_prompt_tokens", 8000),
        )
        codebase_context_str = codebase_ctx.format_for_prompt()
        summary = codebase_ctx.build_summary()
        print(f"  Found {summary['total_files']} files ({summary['total_lines']:,} lines)")
        if summary['top_files']:
            print(f"  Top file: {summary['top_files'][0]['path']} (score: {summary['top_files'][0]['importance_score']})")
        print(f"  Context token estimate: ~{summary['token_estimate']:,}")
    
    print("\n" + "=" * 60)
    print("  🧬 AutoResearch-Agents v2.0")
    print("  Autonomous AI Agent Architecture Optimizer")
    print("=" * 60)
    print(f"  Meta-Agent: {provider}/{model}")
    print(f"  Target: {agent_file}")
    print(f"  Benchmark: {benchmark_file}")
    print(f"  Budget: ${budget.max_cost_usd:.2f} / {budget.max_experiments} experiments / {budget.max_wall_time_hours}h")
    if codebase_ctx:
        print(f"  Codebase: {summary['total_files']} files analyzed")
    print("=" * 60)
    
    # ──── STEP 0: Baseline Evaluation ────
    print("\n[Step 0] Running baseline evaluation...")
    baseline_report = run_evaluation(
        benchmark_file=benchmark_file,
        config=config,
        experiment_id=0
    )
    best_score = baseline_report["summary"]["success_rate"]
    best_avg = baseline_report["summary"]["avg_score"]
    
    print(f"\n[Baseline] Score: {best_score}% (avg: {best_avg:.4f})")
    
    # Log baseline
    logger.log({
        "id": 0,
        "type": "baseline",
        "hypothesis": "Initial baseline — no changes made",
        "score": best_score,
        "avg_score": best_avg,
        "kept": True,
    })
    
    # ──── MAIN LOOP ────
    experiment_id = 0
    
    while True:
        experiment_id += 1
        budget.increment_experiment()
        
        # Check budget
        within_budget, reason = budget.check_budget()
        if not within_budget:
            print(f"\n[!] STOPPING: {reason}")
            print(f"[!] {budget.summary()}")
            break
        
        print(f"\n{'─' * 60}")
        print(f"  EXPERIMENT #{experiment_id}")
        print(f"  {budget.summary()}")
        print(f"{'─' * 60}")
        
        # Read current agent code
        with open(agent_file, "r", encoding="utf-8") as f:
            current_code = f.read()
        
        # Get the latest evaluation report
        latest_report = baseline_report if experiment_id == 1 else eval_report
        
        # ──── STEP 1: Hypothesize ────
        print(f"\n[Step 1] Asking Meta-Agent for hypothesis...")
        
        experiment_history = logger.get_summary_for_prompt(n=10)
        user_message = build_meta_agent_prompt(
            current_code=current_code,
            eval_report=latest_report,
            experiment_history=experiment_history,
            agent_file=agent_file,
            codebase_context=codebase_context_str
        )
        
        try:
            response_text, tokens_in, tokens_out = call_meta_agent(
                provider=provider,
                model=model,
                api_key=api_key,
                system_prompt=program,
                user_message=user_message,
                temperature=temperature
            )
            budget.add_usage(model, tokens_in, tokens_out)
        except Exception as e:
            print(f"  [!] Meta-Agent call failed: {e}")
            logger.log({
                "id": experiment_id,
                "type": "error",
                "hypothesis": f"Meta-Agent call failed: {e}",
                "score": best_score,
                "kept": False,
            })
            continue
        
        # ──── STEP 2: Handle Response & Mutate ────
        if "EDITS:" in response_text:
            # ── MODE 2: DIFF ──
            print(f"\n[Step 2] Applying DIFF mutation...")
            hypothesis = response_text.split("EDITS:")[0].strip()
            print(f"  Hypothesis: {hypothesis[:200]}...")
            
            success, msg = apply_diff(
                diff_text=response_text,
                project_root=codebase_config.get("project_root", "."),
                git_enabled=git_enabled
            )
            
            if not success:
                print(f"  [!] Diff apply failed: {msg}")
                logger.log({
                    "id": experiment_id,
                    "type": "diff_failed",
                    "hypothesis": hypothesis[:500],
                    "error": msg,
                    "score": best_score,
                    "kept": False,
                })
                continue
            
            # Since diff succeeded, we don't have a single "new_code" string to save
            # We just proceed to evaluation
            tokens_in, tokens_out = tokens_in, tokens_out # Keep standard tracking
            
        else:
            # ── MODE 1: FULL REWRITE ──
            hypothesis, new_code = extract_code_from_response(response_text)
            
            if not new_code:
                print(f"  [!] Meta-Agent did not produce any code or diff. Skipping.")
                logger.log({
                    "id": experiment_id,
                    "type": "no_code",
                    "hypothesis": response_text[:500],
                    "score": best_score,
                    "kept": False,
                })
                continue
            
            print(f"\n[Step 2] Applying FULL_REWRITE mutation...")
            print(f"  Hypothesis: {hypothesis[:200]}...")
            print(f"  New code: {len(new_code)} characters")
            
            # Define a fix function for syntax errors
            def meta_agent_fix(code: str, error: str) -> str:
                fix_prompt = f"""The code you produced has an error:
    
    ERROR: {error}
    
    Please fix the error and return the COMPLETE corrected file.
    Only output the Python code block, nothing else.
    
    Current broken code:
    ```python
    {code}
    ```"""
                try:
                    fix_response, fix_tin, fix_tout = call_meta_agent(
                        provider=provider, model=model, api_key=api_key,
                        system_prompt="You are a Python debugging assistant. Fix the error and return the complete corrected code.",
                        user_message=fix_prompt,
                        temperature=0.0
                    )
                    budget.add_usage(model, fix_tin, fix_tout)
                    _, fixed_code = extract_code_from_response(fix_response)
                    return fixed_code if fixed_code else code
                except Exception:
                    return code
            

            success, msg = apply_mutation(
                new_code=new_code,
                agent_file=agent_file,
                git_enabled=git_enabled,
                commit_prefix=commit_prefix,
                max_fix_attempts=3,
                meta_agent_fix_fn=meta_agent_fix
            )
            
            if not success:
                print(f"  [!] Mutation failed: {msg}")
                logger.log({
                    "id": experiment_id,
                    "type": "mutation_failed",
                    "hypothesis": hypothesis[:500],
                    "error": msg,
                    "score": best_score,
                    "kept": False,
                })
                continue
        
        # ──── STEP 3: Evaluate ────
        print(f"\n[Step 3] Evaluating new agent...")
        
        eval_report = run_evaluation(
            benchmark_file=benchmark_file,
            config=config,
            experiment_id=experiment_id
        )
        
        new_score = eval_report["summary"]["success_rate"]
        new_avg = eval_report["summary"]["avg_score"]
        
        # ──── STEP 4: Decide ────
        print(f"\n[Step 4] Deciding...")
        print(f"  Previous best: {best_score}% (avg: {best_avg:.4f})")
        print(f"  New score:     {new_score}% (avg: {new_avg:.4f})")
        
        keep = False
        reason = ""
        
        if new_score > best_score:
            keep = True
            reason = f"Score improved: {best_score}% → {new_score}%"
        elif new_score == best_score and new_avg > best_avg:
            keep = True
            reason = f"Same score but higher avg: {best_avg:.4f} → {new_avg:.4f}"
        else:
            reason = f"No improvement: {new_score}% <= {best_score}%"
        
        if keep:
            print(f"  ✓ KEEPING: {reason}")
            best_score = new_score
            best_avg = new_avg
            
            if git_enabled:
                git_commit(
                    agent_file,
                    f"Exp #{experiment_id}: {reason} | {hypothesis[:100]}",
                    prefix=commit_prefix
                )
        else:
            print(f"  ✗ REVERTING: {reason}")
            rollback(agent_file, git_enabled=git_enabled)
        
        # Log the experiment
        logger.log({
            "id": experiment_id,
            "type": "experiment",
            "hypothesis": hypothesis[:500],
            "score": new_score,
            "avg_score": new_avg,
            "best_score": best_score,
            "kept": keep,
            "reason": reason,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        })
        
        print(f"\n  📊 Best Score So Far: {best_score}%")
        print(f"  {budget.summary()}")
    
    # ──── FINAL REPORT ────
    print("\n" + "=" * 60)
    print("  🏁 AutoResearch Complete!")
    print("=" * 60)
    print(f"  Total Experiments: {experiment_id}")
    print(f"  Final Best Score: {best_score}%")
    print(f"  {budget.summary()}")
    print(f"  Experiment Log: experiment_log.jsonl")
    print(f"  Best Agent: {agent_file}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AutoResearch-Agents: Autonomous AI Agent Architecture Optimizer"
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config file (default: config.yaml)"
    )
    args = parser.parse_args()
    
    run_autoresearch(config_path=args.config)

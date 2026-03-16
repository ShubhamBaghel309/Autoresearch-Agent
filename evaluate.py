"""
evaluate.py — The Arena (Benchmark Evaluation Engine)
=====================================================
Runs the Target Agent against the benchmark dataset, collects execution
traces, scores results, and returns a detailed evaluation report.

Supports 3 scoring modes:
  - "exact_match" : Agent output must exactly contain the expected string
  - "contains"    : Agent output must contain all expected substrings
  - "llm_judge"   : An LLM evaluates if the agent's answer is acceptable

Usage:
    from evaluate import run_evaluation
    results = run_evaluation(benchmark_file="benchmark.json")
"""

import os
import sys
import json
import time
import importlib
import subprocess
from typing import Any
from pathlib import Path
from openai import OpenAI
from trace import TraceCollector, Trace, TraceStep


def load_benchmark(filepath: str = "benchmark.json") -> list[dict]:
    """Load the benchmark dataset from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def score_exact_match(agent_output: str, task: dict) -> tuple[bool, float]:
    """Check if the agent's output contains the exact expected string."""
    expected = task.get("expected", "")
    if expected.lower() in agent_output.lower():
        return True, 1.0
    return False, 0.0


def score_contains(agent_output: str, task: dict) -> tuple[bool, float]:
    """Check if the agent's output contains all expected substrings."""
    expected_list = task.get("expected_contains", [])
    if not expected_list and "expected" in task:
        expected_list = [task["expected"]]
    
    if not expected_list:
        return False, 0.0
    
    matches = sum(
        1 for item in expected_list
        if item.lower() in agent_output.lower()
    )
    score = matches / len(expected_list)
    return score >= 1.0, score


def score_llm_judge(agent_output: str, task: dict, config: dict) -> tuple[bool, float]:
    """Use an LLM to judge if the agent's output is acceptable."""
    judge_model = config.get("evaluation", {}).get("judge_model", "gpt-4o-mini")
    api_key_env = config.get("evaluation", {}).get("judge_api_key_env", "OPENAI_API_KEY")
    
    client = OpenAI(api_key=os.environ.get(api_key_env))
    
    expected = task.get("expected", "No specific expectation provided.")
    query = task.get("query", "")
    
    judge_prompt = f"""You are an evaluation judge. Determine if the AI agent's response 
is acceptable for the given query.

QUERY: {query}
EXPECTED BEHAVIOR: {expected}
AGENT'S ACTUAL RESPONSE: {agent_output}

Is the agent's response acceptable? Consider:
1. Does it address the query appropriately?
2. Is it factually consistent with the expected behavior?
3. Is it a reasonable response (even if not word-for-word matching)?

Respond with ONLY "PASS" or "FAIL" followed by a brief reason.
Example: "PASS - The response correctly handles the edge case."
Example: "FAIL - The agent gave a numeric answer instead of handling the error."
"""
    
    try:
        response = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            max_tokens=100
        )
        verdict = response.choices[0].message.content.strip()
        passed = verdict.upper().startswith("PASS")
        return passed, 1.0 if passed else 0.0
    except Exception as e:
        print(f"  [!] LLM Judge error: {e}")
        return False, 0.0


def run_single_task(task: dict, config: dict) -> dict:
    """
    Run the agent on a single benchmark task.
    
    Returns a dict with: task_id, query, agent_output, passed, score, 
    latency_ms, error (if any).
    """
    task_id = task.get("id", "unknown")
    query = task.get("query", "")
    scorer_name = task.get("scorer", config.get("evaluation", {}).get("default_scorer", "contains"))
    timeout = config.get("target_agent", {}).get("timeout_seconds", 120)
    
    print(f"  [{task_id}] Running: {query[:60]}...")
    
    result = {
        "task_id": task_id,
        "query": query,
        "category": task.get("category", "unknown"),
        "scorer": scorer_name,
        "agent_output": None,
        "passed": False,
        "score": 0.0,
        "latency_ms": 0,
        "error": None,
    }
    
    start_time = time.time()
    
    try:
        # Run the agent function via subprocess for sandboxing
        runner_code = f"""
import sys, json, os
sys.path.insert(0, '.')
# Propagate environment variables
from agent import run_agent
try:
    output = run_agent({json.dumps(query)})
    print(json.dumps({{"output": output, "error": None}}))
except Exception as e:
    print(json.dumps({{"output": None, "error": str(e)}}))
"""
        proc = subprocess.run(
            [sys.executable, "-c", runner_code],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env={**os.environ}
        )
        
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        result["latency_ms"] = elapsed_ms
        
        if proc.returncode != 0:
            result["error"] = f"Process exited with code {proc.returncode}: {proc.stderr[:500]}"
            print(f"  [{task_id}] ✗ ERROR: {result['error'][:80]}")
            return result
        
        # Parse the output
        stdout_lines = proc.stdout.strip().split("\n")
        # Find the last line that looks like JSON
        raw_output = None
        for line in reversed(stdout_lines):
            try:
                raw_output = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
        
        if raw_output is None:
            result["error"] = f"Could not parse agent output: {proc.stdout[:200]}"
            print(f"  [{task_id}] ✗ PARSE ERROR")
            return result
        
        if raw_output.get("error"):
            result["error"] = raw_output["error"]
            result["agent_output"] = raw_output.get("output", "")
            print(f"  [{task_id}] ✗ AGENT ERROR: {result['error'][:80]}")
            return result
        
        agent_output = raw_output.get("output", "")
        result["agent_output"] = agent_output
        
        # Score the output
        if scorer_name == "exact_match":
            passed, score = score_exact_match(agent_output, task)
        elif scorer_name == "contains":
            passed, score = score_contains(agent_output, task)
        elif scorer_name == "llm_judge":
            passed, score = score_llm_judge(agent_output, task, config)
        else:
            passed, score = False, 0.0
            result["error"] = f"Unknown scorer: {scorer_name}"
        
        result["passed"] = passed
        result["score"] = score
        
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  [{task_id}] {status} (score: {score:.2f}, {elapsed_ms:.0f}ms)")
        
    except subprocess.TimeoutExpired:
        result["error"] = f"Timeout after {timeout}s"
        result["latency_ms"] = timeout * 1000
        print(f"  [{task_id}] ✗ TIMEOUT")
    except Exception as e:
        result["error"] = str(e)
        print(f"  [{task_id}] ✗ EXCEPTION: {e}")
    
    return result


def run_evaluation(
    benchmark_file: str = "benchmark.json",
    config: dict = None,
    experiment_id: int = 0
) -> dict:
    """
    Run the full benchmark evaluation suite.
    
    Returns an evaluation report dict with summary statistics
    and per-task results.
    """
    if config is None:
        config = {}
    
    benchmark = load_benchmark(benchmark_file)
    print(f"\n{'='*60}")
    print(f"  EVALUATION RUN #{experiment_id}")
    print(f"  Benchmark: {len(benchmark)} tasks from {benchmark_file}")
    print(f"{'='*60}\n")
    
    results = []
    start_time = time.time()
    
    for task in benchmark:
        task_result = run_single_task(task, config)
        results.append(task_result)
    
    total_time = time.time() - start_time
    
    # Calculate summary
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    avg_score = sum(r["score"] for r in results) / total if total > 0 else 0
    total_latency = sum(r["latency_ms"] for r in results)
    
    # Group by category
    categories = {}
    for r in results:
        cat = r.get("category", "unknown")
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0}
        categories[cat]["total"] += 1
        if r["passed"]:
            categories[cat]["passed"] += 1
    
    summary = {
        "experiment_id": experiment_id,
        "total_tasks": total,
        "passed": passed,
        "failed": failed,
        "success_rate": round(passed / total * 100, 2) if total > 0 else 0,
        "avg_score": round(avg_score, 4),
        "total_latency_ms": round(total_latency, 2),
        "wall_time_seconds": round(total_time, 2),
        "categories": {
            cat: {
                "passed": v["passed"],
                "total": v["total"],
                "rate": round(v["passed"] / v["total"] * 100, 1)
            }
            for cat, v in categories.items()
        }
    }
    
    # Build the report
    report = {
        "summary": summary,
        "results": results,
        "failed_tasks": [r for r in results if not r["passed"]],
    }
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  RESULTS: {passed}/{total} passed ({summary['success_rate']}%)")
    print(f"  Average Score: {summary['avg_score']:.4f}")
    print(f"  Total Latency: {total_latency:.0f}ms")
    print(f"  Wall Time: {total_time:.1f}s")
    print(f"\n  By Category:")
    for cat, stats in summary["categories"].items():
        print(f"    {cat}: {stats['passed']}/{stats['total']} ({stats['rate']}%)")
    print(f"{'='*60}\n")
    
    # Save report to file
    report_path = "eval_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Report saved to {report_path}")
    
    return report


if __name__ == "__main__":
    """Run evaluation standalone for testing."""
    import yaml
    
    config = {}
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    
    report = run_evaluation(config=config)
    print(f"\nFinal Score: {report['summary']['success_rate']}%")

"""
trace.py — Pluggable Observability / Trace Collector
=====================================================
Collects step-by-step execution traces from the Target Agent during
benchmark evaluation. Traces are used by the Meta-Agent to understand
WHY the agent failed specific tasks.

Supports three backends:
  1. "local"     — Free. Writes JSON traces to ./traces/ directory.
  2. "langsmith" — Paid (free tier available). Uses LangSmith API.
  3. "langfuse"  — Free (self-hosted). Uses Langfuse API.

Default: "local" (zero external dependencies).
"""

import os
import json
import time
from datetime import datetime, timezone
from typing import Any
from pathlib import Path


class TraceStep:
    """A single step in an agent's execution trace."""
    
    def __init__(self, step_type: str, name: str):
        self.step_type = step_type  # "llm_call", "tool_call", "error"
        self.name = name
        self.input_data = None
        self.output_data = None
        self.start_time = time.time()
        self.end_time = None
        self.tokens_in = 0
        self.tokens_out = 0
        self.error = None

    def finish(self, output: Any = None, error: str = None,
               tokens_in: int = 0, tokens_out: int = 0):
        self.end_time = time.time()
        self.output_data = output
        self.error = error
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out

    def to_dict(self) -> dict:
        return {
            "step_type": self.step_type,
            "name": self.name,
            "input": self.input_data,
            "output": self.output_data,
            "error": self.error,
            "latency_ms": round((self.end_time - self.start_time) * 1000, 2) if self.end_time else None,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }


class Trace:
    """A complete execution trace for one benchmark task."""
    
    def __init__(self, task_id: str, query: str):
        self.task_id = task_id
        self.query = query
        self.steps: list[TraceStep] = []
        self.start_time = time.time()
        self.end_time = None
        self.success = None
        self.score = None
        self.agent_output = None

    def add_step(self, step: TraceStep):
        self.steps.append(step)

    def finish(self, success: bool, score: float, agent_output: str):
        self.end_time = time.time()
        self.success = success
        self.score = score
        self.agent_output = agent_output

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "query": self.query,
            "agent_output": self.agent_output,
            "success": self.success,
            "score": self.score,
            "total_latency_ms": round((self.end_time - self.start_time) * 1000, 2) if self.end_time else None,
            "total_tokens_in": sum(s.tokens_in for s in self.steps),
            "total_tokens_out": sum(s.tokens_out for s in self.steps),
            "num_steps": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
        }


class TraceCollector:
    """
    Collects and stores execution traces.
    
    Usage:
        collector = TraceCollector(backend="local")
        trace = collector.start_trace("math_01", "What is 2+2?")
        step = TraceStep("llm_call", "gpt-4o-mini")
        step.input_data = {"prompt": "What is 2+2?"}
        step.finish(output="4", tokens_in=10, tokens_out=5)
        trace.add_step(step)
        trace.finish(success=True, score=1.0, agent_output="4")
        collector.save_trace(trace)
    """
    
    def __init__(self, backend: str = "local", config: dict = None):
        self.backend = backend
        self.config = config or {}
        self.traces: list[Trace] = []
        
        if backend == "local":
            self.trace_dir = Path("./traces")
            self.trace_dir.mkdir(exist_ok=True)

    def start_trace(self, task_id: str, query: str) -> Trace:
        """Start a new trace for a benchmark task."""
        trace = Trace(task_id, query)
        return trace

    def save_trace(self, trace: Trace):
        """Save a completed trace to the configured backend."""
        self.traces.append(trace)
        
        if self.backend == "local":
            self._save_local(trace)
        elif self.backend == "langsmith":
            self._save_langsmith(trace)
        elif self.backend == "langfuse":
            self._save_langfuse(trace)

    def _save_local(self, trace: Trace):
        """Save trace as a JSON file in ./traces/"""
        filepath = self.trace_dir / f"{trace.task_id}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(trace.to_dict(), f, indent=2, default=str)

    def _save_langsmith(self, trace: Trace):
        """Save trace to LangSmith using the langsmith SDK.
        Falls back to local JSON if the package is not installed.
        """
        try:
            from langsmith import Client  # type: ignore[import]
        except ImportError:
            self._save_local(trace)
            return

        api_key_env = self.config.get("tracing", {}).get("langsmith_api_key_env", "LANGSMITH_API_KEY")
        project = self.config.get("tracing", {}).get("langsmith_project", "autoresearch-agents")
        api_key = os.environ.get(api_key_env)

        if not api_key:
            self._save_local(trace)
            return

        try:
            client = Client(api_key=api_key)
            import uuid
            run_id = str(uuid.uuid4())

            # Create parent run for the full task
            client.create_run(
                id=run_id,
                name=f"autoresearch/{trace.task_id}",
                run_type="chain",
                project_name=project,
                inputs={"query": trace.query},
                start_time=datetime.fromtimestamp(trace.start_time, tz=timezone.utc),
            )

            # Create child runs for each step
            for step in trace.steps:
                step_run_type = "llm" if step.step_type == "llm_call" else "tool"
                child_id = str(uuid.uuid4())
                start_dt = datetime.fromtimestamp(step.start_time, tz=timezone.utc)
                end_dt = datetime.fromtimestamp(step.end_time, tz=timezone.utc) if step.end_time else None
                client.create_run(
                    id=child_id,
                    parent_run_id=run_id,
                    name=step.name,
                    run_type=step_run_type,
                    project_name=project,
                    inputs={"input": step.input_data},
                    outputs={"output": step.output_data},
                    error=step.error,
                    start_time=start_dt,
                    end_time=end_dt,
                )

            # End the parent run
            end_time = datetime.fromtimestamp(trace.end_time, tz=timezone.utc) if trace.end_time else datetime.now(tz=timezone.utc)
            client.update_run(
                run_id=run_id,
                outputs={"answer": trace.agent_output, "success": trace.success, "score": trace.score},
                end_time=end_time,
            )
        except Exception as e:
            print(f"  [trace] LangSmith save failed ({e}), falling back to local.")
            self._save_local(trace)

    def _save_langfuse(self, trace: Trace):
        """Save trace to Langfuse using the langfuse SDK.
        Falls back to local JSON if the package is not installed.
        """
        try:
            from langfuse import Langfuse  # type: ignore[import]
        except ImportError:
            self._save_local(trace)
            return

        host = self.config.get("tracing", {}).get("langfuse_host", "http://localhost:3000")
        pub_key_env = self.config.get("tracing", {}).get("langfuse_public_key_env", "LANGFUSE_PUBLIC_KEY")
        sec_key_env = self.config.get("tracing", {}).get("langfuse_secret_key_env", "LANGFUSE_SECRET_KEY")
        public_key = os.environ.get(pub_key_env)
        secret_key = os.environ.get(sec_key_env)

        if not public_key or not secret_key:
            self._save_local(trace)
            return

        try:
            lf = Langfuse(public_key=public_key, secret_key=secret_key, host=host)

            # Create the top-level trace
            lf_trace = lf.trace(
                name=f"autoresearch/{trace.task_id}",
                input={"query": trace.query},
                metadata={"success": trace.success, "score": trace.score},
            )

            # Add a span for each step
            for step in trace.steps:
                lf_trace.span(
                    name=step.name,
                    input={"input": step.input_data},
                    output={"output": step.output_data},
                    metadata={
                        "step_type": step.step_type,
                        "latency_ms": step.to_dict().get("latency_ms"),
                        "tokens_in": step.tokens_in,
                        "tokens_out": step.tokens_out,
                        "error": step.error,
                    },
                )

            lf_trace.update(output={"answer": trace.agent_output})
            lf.flush()
        except Exception as e:
            print(f"  [trace] Langfuse save failed ({e}), falling back to local.")
            self._save_local(trace)

    def get_failed_traces(self) -> list[dict]:
        """Return only the traces where the agent failed."""
        return [t.to_dict() for t in self.traces if not t.success]

    def get_summary(self) -> dict:
        """Return a summary of all collected traces."""
        if not self.traces:
            return {"total": 0, "passed": 0, "failed": 0, "score": 0.0}
        
        passed = sum(1 for t in self.traces if t.success)
        total = len(self.traces)
        total_tokens = sum(
            sum(s.tokens_in + s.tokens_out for s in t.steps)
            for t in self.traces
        )
        total_latency = sum(
            (t.end_time - t.start_time) for t in self.traces
            if t.end_time
        )
        
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "total_tokens": total_tokens,
            "total_latency_seconds": round(total_latency, 2),
            "avg_latency_per_task_ms": round(total_latency / total * 1000, 2),
        }

    def save_evaluation_report(self, experiment_id: int, filepath: str = "eval_results.json"):
        """Save the full evaluation report to a JSON file."""
        report = {
            "experiment_id": experiment_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": self.get_summary(),
            "traces": [t.to_dict() for t in self.traces],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        return report

    def clear(self):
        """Clear all traces for a fresh evaluation run."""
        self.traces = []

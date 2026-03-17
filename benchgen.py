"""
benchgen.py — Auto-Benchmark Generator
========================================
Reads the target codebase (using context.py) and asks the Meta-Agent
to generate a set of stressful benchmark tasks designed specifically
to evaluate its expected behavior and find edge cases.
"""

import os
import json
import argparse
import sys
from autoresearch import call_meta_agent, load_program, extract_code_from_response
from context import CodebaseContext
import yaml


def _load_config(config_path: str) -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def generate_benchmark(
    project_root: str = ".",
    config_path: str = "config.yaml",
    num_tasks: int = 15,
    output_file: str = "benchmark.json"
) -> bool:
    """Generate a benchmark.json using the codebase context."""
    
    config = _load_config(config_path)
    meta_config = config.get("meta_agent", {})
    codebase_config = config.get("codebase", {})
    
    provider = meta_config.get("provider", "openai")
    model = meta_config.get("model", "gpt-4o")
    api_key_env = meta_config.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    
    if not api_key:
        print(f"Error: {api_key_env} is not set.")
        return False
        
    print(f"🕵️  Analyzing project at: {os.path.abspath(project_root)}")
    ctx = CodebaseContext(
        project_root=project_root,
        include_patterns=codebase_config.get("include", ["**/*.py"]),
        exclude_patterns=codebase_config.get("exclude", []),
        in_scope_files=codebase_config.get("in_scope_files", []),
        context_files=codebase_config.get("context_files", []),
    )
    
    context_str = ctx.format_for_prompt()
    summary = ctx.build_summary()
    print(f"   Found {summary['total_files']} files ({summary['total_lines']:,} lines)")
    
    print(f"🧠 Asking {model} to generate {num_tasks} benchmark tasks...")
    
    system_prompt = """You are an expert QA Engineer and AI Tester.
Your task is to analyze an AI agent's codebase and generate a comprehensive evaluation benchmark.
The benchmark must test the agent's expected capabilities, edge cases, and known limitations.

Output format MUST be valid JSON (a list of objects). Do not include markdown code blocks.
Each object must match this schema:
[
  {
    "task_id": "unique_string_id",
    "query": "The exact user input prompt to test",
    "expected_output": "What the agent *should* return or contain",
    "scorer": "contains",  // Use 'contains' or 'llm_judge'
    "category": "Math|Formatting|Routing|Reasoning|EdgeCase"
  }
]"""

    user_prompt = f"""## Codebase Context
{context_str}

## Instructions
Based on the code above, generate exactly {num_tasks} diverse and challenging benchmark tasks for the main agent.
Include easy, medium, and hard tasks. Include edge cases.

OUTPUT ONLY VALID JSON. No explanation."""

    try:
        response, _, _ = call_meta_agent(
            provider=provider,
            model=model,
            api_key=api_key,
            system_prompt=system_prompt,
            user_message=user_prompt,
            temperature=0.4
        )
    except Exception as e:
        print(f"Error calling Meta-Agent: {e}")
        return False
    
    # Try to parse JSON
    try:
        # Strip markdown blocks if present
        if response.startswith("```json"):
            response = response[7:]
        if response.endswith("```"):
            response = response[:-3]
            
        tasks = json.loads(response.strip())
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2)
            
        print(f"✅ Successfully wrote {len(tasks)} tasks to {output_file}")
        return True
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON from Meta-Agent: {e}")
        print("Raw output:")
        print(response)
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-Benchmark Generator")
    parser.add_argument("--project", default=".", help="Project root directory")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--num", type=int, default=15, help="Number of tasks to generate")
    parser.add_argument("--out", default="benchmark.json", help="Output JSON file name")
    
    args = parser.parse_args()
    generate_benchmark(args.project, args.config, args.num, args.out)

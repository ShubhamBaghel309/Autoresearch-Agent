import click
import os
import sys
import yaml
import json
from pathlib import Path

# Add the current directory to the path so we can import autoresearch
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from autoresearch import run_autoresearch
from context import CodebaseContext

@click.group()
def cli():
    """AutoResearch-Agents v2.0
    
    Autonomous AI Agent Architecture Optimizer
    """
    pass

@cli.command()
@click.option('--project', default='.', help='Path to your agent project')
@click.option('--entry', default='agent.py', help='Path to your main agent file (the one with run_agent)')
@click.option('--model', default='gpt-4o', help='Meta-Agent model to use (e.g. gpt-4o, claude-3-5-sonnet-20241022)')
@click.option('--yes', is_flag=True, help='Skip interactive prompts and use defaults')
def init(project, entry, model, yes):
    """Initialize AutoResearch in a project directory."""
    click.echo("🧬 Initializing AutoResearch-Agents...")
    
    project_path = os.path.abspath(project)
    entry_file = entry
    
    if not yes:
        project_path = click.prompt("Project path", default=project_path)
        entry_file = click.prompt("Entry file (must contain run_agent function)", default=entry_file)
        model = click.prompt("Meta-agent model", default=model)
    
    config_path = os.path.join(project_path, "config.yaml")
    
    # 1. Create config.yaml
    if not os.path.exists(config_path):
        default_config = f"""# AutoResearch-Agents Configuration
meta_agent:
  provider: "{'anthropic' if 'claude' in model.lower() else 'openai'}"
  model: "{model}"
  api_key_env: "{'ANTHROPIC_API_KEY' if 'claude' in model.lower() else 'OPENAI_API_KEY'}"
  temperature: 0.7

target_agent:
  editable_file: "{entry_file}"
  timeout_seconds: 120
  max_steps: 25

evaluation:
  benchmark_file: "benchmark.json"
  default_scorer: "contains"

budget:
  max_experiments: 50
  max_cost_usd: 10.00
  max_wall_time_hours: 8.0

codebase:
  project_root: "."
  include: ["**/*.py"]
  exclude: ["venv/**", "tests/**", "__pycache__/**"]
  in_scope_files: ["{entry_file}"]
  context_files: ["README.md"]
  max_prompt_tokens: 8000

tracing:
  backend: "local"

git:
  enabled: true
  commit_message_prefix: "[autoresearch]"
"""
        with open(config_path, "w") as f:
            f.write(default_config)
        click.secho(f"✓ Created {config_path}", fg="green")
    else:
        click.secho(f"! {config_path} already exists, skipping.", fg="yellow")
    
    # 2. Create benchmark.json stub
    bench_path = os.path.join(project_path, "benchmark.json")
    if not os.path.exists(bench_path):
        stub_bench = [
            {"task_id": "test_1", "query": "Hello", "expected_output": "Hello"}
        ]
        with open(bench_path, "w") as f:
            json.dump(stub_bench, f, indent=2)
        click.secho(f"✓ Created {bench_path} (stub)", fg="green")
    else:
        click.secho(f"! {bench_path} already exists, skipping.", fg="yellow")

    click.echo("\nSetup complete! Next steps:")
    click.echo("1. Fill out benchmark.json with your actual eval tasks (or use 'autoresearch benchgen')")
    click.echo("2. Verify your agent file has a 'def run_agent(query: str) -> str' function")
    click.echo("3. Run 'autoresearch run' to start optimizing")


@cli.command()
@click.option('--config', '-c', default='config.yaml', help='Path to config file')
def run(config):
    """Start the autonomous optimization loop."""
    if not os.path.exists(config):
        click.secho(f"Error: Config file '{config}' not found. Run 'autoresearch init' first.", fg="red")
        sys.exit(1)
        
    try:
        run_autoresearch(config_path=config)
    except KeyboardInterrupt:
        click.secho("\n\n[!] AutoResearch interrupted by user.", fg="yellow")
    except Exception as e:
        click.secho(f"\n\n[!] Fatal error: {e}", fg="red")
        import traceback
        traceback.print_exc()


@cli.command()
@click.option('--log', '-l', default='experiment_log.jsonl', help='Path to experiment log file')
def report(log):
    """Print a summary of the experiment log."""
    if not os.path.exists(log):
        click.secho(f"Error: Log file '{log}' not found.", fg="red")
        sys.exit(1)
        
    experiments = []
    with open(log, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    experiments.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    
    if not experiments:
        click.echo("No experiments logged yet.")
        return
        
    click.echo(f"\n📊 AutoResearch Report: {len(experiments)} experiments")
    click.echo("=" * 60)
    
    best_score = 0
    best_exp = None
    
    for i, exp in enumerate(experiments):
        score = exp.get("score", 0)
        kept = exp.get("kept", False)
        status = "✓ KEPT" if kept else "✗ REVERTED"
        if exp.get("type") == "baseline":
            status = "BASELINE"
        
        click.secho(f"Exp #{exp.get('id', i)} | Score: {score}% | {status}", 
                   fg="green" if kept else "red" if status != "BASELINE" else "blue", bold=kept)
        click.echo(f"  Hypothesis: {exp.get('hypothesis', 'N/A')[:100]}...")
        
        if score > best_score:
            best_score = score
            best_exp = exp
            
    click.echo("=" * 60)
    if best_exp:
        click.secho(f"Best Score: {best_score}% (Exp #{best_exp.get('id', '?')})", fg="green", bold=True)


@cli.command()
@click.option('--project', default='.', help='Path to your agent project')
@click.option('--config', '-c', default='config.yaml', help='Path to config file')
@click.option('--num', default=15, help='Number of benchmark tasks to generate')
@click.option('--out', default='benchmark.json', help='Output file name')
def benchgen(project, config, num, out):
    """Auto-generate a benchmark.json by analyzing your agent's codebase."""
    click.echo(f"🕵️  Analyzing project and generating {num} benchmark tasks...")
    try:
        from benchgen import generate_benchmark  # type: ignore[import]
        success = generate_benchmark(
            project_root=project,
            config_path=config,
            num_tasks=num,
            output_file=out,
        )
        if success:
            click.secho(f"\n✓ Benchmark written to: {out}", fg="green", bold=True)
        else:
            click.secho("\n✗ Benchmark generation failed. Check your API key and config.", fg="red")
    except Exception as e:
        click.secho(f"\n✗ Error: {e}", fg="red")
        import traceback
        traceback.print_exc()


@cli.command()
@click.option('--host', default='127.0.0.1', help='Host to bind the dashboard server')
@click.option('--port', default=8000, help='Port for the dashboard')
def dashboard(host, port):
    """Launch the real-time experiment dashboard in your browser."""
    try:
        import uvicorn  # type: ignore[import]
    except ImportError:
        click.secho(
            "Error: dashboard dependencies not installed.\n"
            "Run: pip install autoresearch-agents[dashboard]",
            fg="red"
        )
        return

    click.secho(f"\n🚀 AutoResearch Dashboard → http://{host}:{port}", fg="cyan", bold=True)
    click.echo("   Press Ctrl+C to stop.\n")
    try:
        uvicorn.run("dashboard:app", host=host, port=port, reload=False)
    except KeyboardInterrupt:
        click.secho("\n[!] Dashboard stopped.", fg="yellow")


if __name__ == '__main__':
    cli()

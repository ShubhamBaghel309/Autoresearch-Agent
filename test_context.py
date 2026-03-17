"""Quick test of the Codebase Context Engine against the Resume Intelligence System."""
from context import CodebaseContext

ctx = CodebaseContext(
    project_root="../ResumeIntelligenceResearch/Resume-Intelligence-system",
    include_patterns=["**/*.py"],
    exclude_patterns=["venv/**", "__pycache__/**"]
)

summary = ctx.build_summary()

print(f"Files found: {summary['total_files']}")
print(f"Total lines: {summary['total_lines']:,}")
print(f"Token estimate: ~{summary['token_estimate']:,}")
print()
print("Top 8 files by importance:")
for f in summary["top_files"][:8]:
    llm = " 🤖" if f["llm_calls"] else ""
    fw = " 🔗" if f["framework_patterns"] else ""
    print(f"  {f['importance_score']:5.1f}  {f['path']}  ({f['size_lines']} lines){llm}{fw}")

print()
print("Dependency graph:")
for src, deps in list(summary["dependency_graph"].items())[:5]:
    print(f"  {src} -> {', '.join(deps)}")

assert summary["token_estimate"] < 15000, "Token estimate too high!"
print()
print("PASS: Context engine works!")

"""
context.py — Codebase Context Engine (v2.0)
=============================================
Crawls a user's project directory, parses Python files using AST,
builds a dependency graph, ranks files by importance, and produces a
compressed summary that fits within the LLM's context window (~8K tokens).

This gives the Meta-Agent a "bird's-eye view" of the entire codebase
so it can make intelligent, multi-file decisions.

Usage:
    from context import CodebaseContext
    ctx = CodebaseContext(project_root="./my-agent-project")
    summary = ctx.build_summary()
    prompt_context = ctx.format_for_prompt()
"""

import os
import ast
import json
import fnmatch
from pathlib import Path
from typing import Optional


# Patterns that suggest LLM-related code
LLM_CALL_PATTERNS = [
    "ChatOpenAI", "OpenAI", "Anthropic",
    "chat.completions.create", "messages.create",
    "llm.invoke", "llm.ainvoke", "llm.predict",
    "ChatPromptTemplate", "PromptTemplate",
]

# Patterns that suggest agent framework usage
FRAMEWORK_PATTERNS = [
    "StateGraph", "END", "add_node", "add_edge",
    "add_conditional_edges", "set_entry_point",
    "CrewAI", "Agent", "Task", "Crew",
    "autogen", "AssistantAgent", "UserProxyAgent",
]

# Default files/dirs to always exclude
DEFAULT_EXCLUDES = [
    "venv/**", ".venv/**", "env/**", "__pycache__/**",
    ".git/**", "node_modules/**", ".tox/**", "*.pyc",
    "*.egg-info/**", "dist/**", "build/**", ".mypy_cache/**",
]


class FileInfo:
    """Parsed information about a single Python file."""

    def __init__(self, path: str, rel_path: str):
        self.path = path
        self.rel_path = rel_path
        self.size_lines = 0
        self.size_bytes = 0

        # AST-extracted info
        self.classes: list[str] = []
        self.functions: list[str] = []
        self.imports: list[str] = []
        self.string_literals: list[str] = []  # Potential prompts
        self.llm_calls: list[str] = []
        self.framework_patterns: list[str] = []

        # Computed
        self.importance_score: float = 0.0
        self.is_entry_point: bool = False

    def to_dict(self) -> dict:
        return {
            "path": self.rel_path,
            "size_lines": self.size_lines,
            "importance_score": round(self.importance_score, 2),
            "classes": self.classes,
            "functions": self.functions,
            "imports": self.imports[:20],  # Cap to save tokens
            "detected_prompts": [s[:150] + "..." if len(s) > 150 else s
                                 for s in self.string_literals[:5]],
            "llm_calls": self.llm_calls,
            "framework_patterns": self.framework_patterns,
        }


class CodebaseContext:
    """
    Builds a structured understanding of a Python project.

    Usage:
        ctx = CodebaseContext(
            project_root="./my-agent-project",
            include_patterns=["app/**/*.py"],
            exclude_patterns=["tests/**"],
            in_scope_files=["app/workflows/intelligent_agent.py"],
            context_files=["README.md"]
        )
        summary = ctx.build_summary()
        prompt = ctx.format_for_prompt()
    """

    def __init__(
        self,
        project_root: str,
        include_patterns: Optional[list[str]] = None,
        exclude_patterns: Optional[list[str]] = None,
        in_scope_files: Optional[list[str]] = None,
        context_files: Optional[list[str]] = None,
        max_prompt_tokens: int = 8000,
    ):
        self.project_root = os.path.abspath(project_root)
        self.include_patterns = include_patterns or ["**/*.py"]
        self.exclude_patterns = (exclude_patterns or []) + DEFAULT_EXCLUDES
        self.in_scope_files = in_scope_files or []
        self.context_files = context_files or []
        self.max_prompt_tokens = max_prompt_tokens

        self.files: list[FileInfo] = []
        self.dependency_graph: dict[str, list[str]] = {}
        self._context_file_contents: dict[str, str] = {}

    def build_summary(self) -> dict:
        """
        Main entry point. Crawl, parse, rank, and return a structured summary.
        """
        self._crawl()
        self._parse_all()
        self._build_dependency_graph()
        self._rank_files()
        self._read_context_files()

        # Sort by importance (highest first)
        self.files.sort(key=lambda f: f.importance_score, reverse=True)

        return {
            "project_root": self.project_root,
            "total_files": len(self.files),
            "total_lines": sum(f.size_lines for f in self.files),
            "top_files": [f.to_dict() for f in self.files[:15]],
            "dependency_graph": self.dependency_graph,
            "in_scope_files": self.in_scope_files,
            "context_files": list(self._context_file_contents.keys()),
            "token_estimate": self._estimate_tokens(),
        }

    def _crawl(self):
        """Walk the project directory and find all matching Python files."""
        self.files = []

        for root, dirs, filenames in os.walk(self.project_root):
            # Skip excluded directories
            rel_root = os.path.relpath(root, self.project_root)
            if self._is_excluded(rel_root + "/"):
                dirs.clear()
                continue

            for filename in filenames:
                if not filename.endswith(".py"):
                    continue

                abs_path = os.path.join(root, filename)
                rel_path = os.path.relpath(abs_path, self.project_root)
                rel_path = rel_path.replace("\\", "/")  # Normalize

                if self._is_excluded(rel_path):
                    continue

                if not self._is_included(rel_path):
                    continue

                try:
                    stat = os.stat(abs_path)
                    fi = FileInfo(abs_path, rel_path)
                    fi.size_bytes = stat.st_size
                    self.files.append(fi)
                except OSError:
                    pass

    def _is_excluded(self, path: str) -> bool:
        """Check if a path matches any exclude pattern."""
        for pattern in self.exclude_patterns:
            if fnmatch.fnmatch(path, pattern):
                return True
            # Also check with forward slashes
            if fnmatch.fnmatch(path.replace("\\", "/"), pattern):
                return True
        return False

    def _is_included(self, path: str) -> bool:
        """Check if a path matches any include pattern."""
        for pattern in self.include_patterns:
            if fnmatch.fnmatch(path, pattern):
                return True
            if fnmatch.fnmatch(path.replace("\\", "/"), pattern):
                return True
        return False

    def _parse_all(self):
        """Parse all discovered files using AST."""
        for fi in self.files:
            self._parse_file(fi)

    def _parse_file(self, fi: FileInfo):
        """Extract structure from a single Python file using AST."""
        try:
            with open(fi.path, "r", encoding="utf-8", errors="ignore") as f:
                source = f.read()
        except (OSError, UnicodeDecodeError):
            return

        fi.size_lines = source.count("\n") + 1

        try:
            tree = ast.parse(source)
        except SyntaxError:
            return

        for node in ast.walk(tree):
            # Extract class names
            if isinstance(node, ast.ClassDef):
                fi.classes.append(node.name)

            # Extract function names
            elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                fi.functions.append(node.name)

            # Extract imports
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    fi.imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                fi.imports.append(module)

            # Extract long string literals (potential prompts)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                if len(s) > 80 and "\n" in s:
                    fi.string_literals.append(s)

        # Scan source for LLM call patterns
        for pattern in LLM_CALL_PATTERNS:
            if pattern in source:
                fi.llm_calls.append(pattern)

        # Scan for framework patterns
        for pattern in FRAMEWORK_PATTERNS:
            if pattern in source:
                fi.framework_patterns.append(pattern)

        # Check if this file has a run_agent or main entry point
        if "run_agent" in source or "if __name__" in source:
            fi.is_entry_point = True

    def _build_dependency_graph(self):
        """Build a simple dependency graph based on imports."""
        # Map module names to file paths
        module_to_file = {}
        for fi in self.files:
            # Convert path to module name: app/workflows/agent.py → app.workflows.agent
            module_name = fi.rel_path.replace("/", ".").replace("\\", ".").rstrip(".py")
            if module_name.endswith(".py"):
                module_name = module_name[:-3]
            module_to_file[module_name] = fi.rel_path

            # Also store the basename
            basename = os.path.splitext(os.path.basename(fi.rel_path))[0]
            module_to_file[basename] = fi.rel_path

        # Build edges
        self.dependency_graph = {}
        for fi in self.files:
            deps = []
            for imp in fi.imports:
                # Check if the import matches any project file
                for mod_name, file_path in module_to_file.items():
                    if imp == mod_name or imp.endswith("." + mod_name):
                        if file_path != fi.rel_path:
                            deps.append(file_path)
            if deps:
                self.dependency_graph[fi.rel_path] = list(set(deps))

    def _rank_files(self):
        """
        Score each file by importance. Higher = more likely to need optimization.

        Scoring:
          +5.0   Has LLM calls (ChatOpenAI, completions.create, etc.)
          +3.0   Has framework patterns (StateGraph, CrewAI, etc.)
          +2.0   Has long string literals (likely prompts)
          +1.0   Is referenced by many other files (high fan-in)
          +1.0   Is an entry point (has run_agent or __main__)
          +0.5   Per 100 lines of code (larger files = more to optimize)
          -1.0   Is a test file
        """
        # Count how many files depend on each file
        fan_in = {}
        for src, deps in self.dependency_graph.items():
            for dep in deps:
                fan_in[dep] = fan_in.get(dep, 0) + 1

        for fi in self.files:
            score = 0.0

            # LLM calls
            if fi.llm_calls:
                score += 5.0
                score += len(fi.llm_calls) * 0.5  # Bonus for multiple

            # Framework patterns
            if fi.framework_patterns:
                score += 3.0
                score += len(fi.framework_patterns) * 0.3

            # Prompts (long strings)
            if fi.string_literals:
                score += 2.0
                score += min(len(fi.string_literals) * 0.3, 2.0)  # Cap

            # Fan-in
            fi_fan_in = fan_in.get(fi.rel_path, 0)
            score += min(fi_fan_in * 1.0, 3.0)  # Cap at 3

            # Entry point
            if fi.is_entry_point:
                score += 1.0

            # Size factor
            score += min(fi.size_lines / 100 * 0.5, 2.0)  # Cap at 2

            # Penalty for test files
            if "test" in fi.rel_path.lower():
                score -= 1.0

            # Explicitly in-scope files get a big boost
            for scope_file in self.in_scope_files:
                if fi.rel_path.endswith(scope_file) or scope_file in fi.rel_path:
                    score += 10.0

            fi.importance_score = max(score, 0.0)

    def _read_context_files(self):
        """Read the contents of context files (like README.md)."""
        for cf in self.context_files:
            full_path = os.path.join(self.project_root, cf)
            if os.path.exists(full_path):
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    # Truncate if too long
                    if len(content) > 3000:
                        content = content[:3000] + "\n... [truncated]"
                    self._context_file_contents[cf] = content
                except OSError:
                    pass

    def _estimate_tokens(self) -> int:
        """Rough estimate of how many tokens the summary will consume."""
        summary_text = json.dumps(
            [f.to_dict() for f in self.files[:15]], indent=2
        )
        # Rough: 4 characters ≈ 1 token
        return len(summary_text) // 4

    def get_file_content(self, rel_path: str) -> Optional[str]:
        """Read and return the full content of a specific file."""
        full_path = os.path.join(self.project_root, rel_path)
        if os.path.exists(full_path):
            try:
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            except OSError:
                return None
        return None

    def get_in_scope_contents(self) -> dict[str, str]:
        """Read all in-scope files (files the Meta-Agent can edit)."""
        contents = {}
        for scope_file in self.in_scope_files:
            # Try direct path first
            content = self.get_file_content(scope_file)
            if content:
                contents[scope_file] = content
                continue
            # Try matching against discovered files
            for fi in self.files:
                if fi.rel_path.endswith(scope_file) or scope_file in fi.rel_path:
                    content = self.get_file_content(fi.rel_path)
                    if content:
                        contents[fi.rel_path] = content
                    break
        return contents

    def select_files_for_hypothesis(self, hypothesis: str) -> list[str]:
        """
        Given a hypothesis, determine which files are most relevant.
        Returns a list of file paths sorted by relevance.
        """
        hypothesis_lower = hypothesis.lower()
        scored = []

        for fi in self.files:
            relevance = fi.importance_score  # Start with base importance

            # Check if any function/class names appear in the hypothesis
            for func in fi.functions:
                if func.lower() in hypothesis_lower:
                    relevance += 5.0
            for cls in fi.classes:
                if cls.lower() in hypothesis_lower:
                    relevance += 5.0

            # Check if the filename is mentioned
            basename = os.path.basename(fi.rel_path).replace(".py", "")
            if basename.lower() in hypothesis_lower:
                relevance += 3.0

            # Check keywords overlap
            keywords = set(hypothesis_lower.split())
            file_keywords = set(
                w.lower() for w in fi.functions + fi.classes
            )
            overlap = keywords & file_keywords
            relevance += len(overlap) * 2.0

            scored.append((fi.rel_path, relevance))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [path for path, _ in scored[:5]]

    def format_for_prompt(self, max_chars: int = 32000) -> str:
        """
        Format the codebase context as a string to inject into the
        Meta-Agent's prompt. Designed to be concise but informative.
        """
        lines = ["## Codebase Overview\n"]

        summary = self.build_summary()
        lines.append(f"**Project:** {self.project_root}")
        lines.append(f"**Total Files:** {summary['total_files']} "
                      f"({summary['total_lines']:,} lines)\n")

        # Top files
        lines.append("### Key Files (ranked by importance)\n")
        for i, f in enumerate(summary["top_files"][:10], 1):
            llm_tag = " 🤖" if f["llm_calls"] else ""
            fw_tag = " 🔗" if f["framework_patterns"] else ""
            lines.append(
                f"{i}. **{f['path']}** ({f['size_lines']} lines, "
                f"score: {f['importance_score']}){llm_tag}{fw_tag}"
            )
            if f["functions"]:
                funcs = ", ".join(f["functions"][:8])
                lines.append(f"   Functions: `{funcs}`")
            if f["classes"]:
                classes = ", ".join(f["classes"][:5])
                lines.append(f"   Classes: `{classes}`")
            if f["detected_prompts"]:
                lines.append(f"   Prompts: {len(f['detected_prompts'])} detected")

        # Dependency graph
        if summary["dependency_graph"]:
            lines.append("\n### Dependencies\n")
            for src, deps in list(summary["dependency_graph"].items())[:10]:
                deps_str = ", ".join(deps[:5])
                lines.append(f"- `{src}` → `{deps_str}`")

        # In-scope files content
        in_scope = self.get_in_scope_contents()
        if in_scope:
            lines.append("\n### In-Scope Files (Editable)\n")
            for path, content in in_scope.items():
                # Truncate very large files
                if len(content) > 15000:
                    content = content[:15000] + "\n\n... [TRUNCATED — file is too large to show in full]"
                lines.append(f"#### `{path}`\n```python\n{content}\n```\n")

        # Context files
        if self._context_file_contents:
            lines.append("\n### Context Files (Read-Only)\n")
            for path, content in self._context_file_contents.items():
                lines.append(f"#### `{path}`\n```\n{content}\n```\n")

        result = "\n".join(lines)

        # Truncate if still too long
        if len(result) > max_chars:
            result = result[:max_chars] + "\n\n... [CONTEXT TRUNCATED]"

        return result

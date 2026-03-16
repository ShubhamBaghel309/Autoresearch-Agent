"""
mutate.py — The Mutation Engine
================================
Applies code changes proposed by the Meta-Agent to the target agent file.
Includes pre-flight validation (syntax + import checks) and git integration
for automatic commit/revert.

Usage:
    from mutate import apply_mutation, rollback
    success = apply_mutation(new_code, agent_file="agent.py")
    if not success:
        rollback(agent_file="agent.py")
"""

import os
import sys
import py_compile
import subprocess
import shutil
import json
from datetime import datetime, timezone
from pathlib import Path


def validate_syntax(filepath: str) -> tuple[bool, str]:
    """
    Pre-flight check #1: Validate Python syntax using py_compile.
    Returns (success, error_message).
    """
    try:
        py_compile.compile(filepath, doraise=True)
        return True, ""
    except py_compile.PyCompileError as e:
        return False, str(e)


def validate_imports(filepath: str) -> tuple[bool, str]:
    """
    Pre-flight check #2: Try to import the module to check for missing imports.
    Runs in a subprocess to avoid polluting the current process.
    """
    check_code = f"""
import sys
sys.path.insert(0, '{os.path.dirname(os.path.abspath(filepath))}')
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent_check", r"{os.path.abspath(filepath)}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Verify run_agent exists
    if not hasattr(mod, 'run_agent'):
        print("ERROR: run_agent function not found")
        sys.exit(1)
    if not callable(mod.run_agent):
        print("ERROR: run_agent is not callable")
        sys.exit(1)
    print("OK")
except Exception as e:
    print(f"ERROR: {{e}}")
    sys.exit(1)
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", check_code],
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode == 0 and "OK" in result.stdout:
            return True, ""
        error_msg = result.stdout.strip() + " " + result.stderr.strip()
        return False, error_msg.strip()
    except subprocess.TimeoutExpired:
        return False, "Import validation timed out after 30s"
    except Exception as e:
        return False, str(e)


def validate_contract(code: str) -> tuple[bool, str]:
    """
    Check that the new code contains the required run_agent function.
    This is a simple text-level check before we even try to compile.
    """
    if "def run_agent(" not in code:
        return False, "Missing required function: def run_agent(query: str) -> str"
    if "def run_agent(query" not in code and "def run_agent(query:" not in code:
        return False, "run_agent must accept 'query' as its first parameter"
    return True, ""


def backup_file(filepath: str) -> str:
    """Create a backup of the current file before mutation."""
    backup_path = filepath + ".backup"
    if os.path.exists(filepath):
        shutil.copy2(filepath, backup_path)
    return backup_path


def restore_backup(filepath: str) -> bool:
    """Restore the file from its backup."""
    backup_path = filepath + ".backup"
    if os.path.exists(backup_path):
        shutil.copy2(backup_path, filepath)
        return True
    return False


def git_commit(filepath: str, message: str, prefix: str = "[autoresearch]") -> bool:
    """Commit the current state of the file to git."""
    try:
        cwd = os.path.dirname(os.path.abspath(filepath))
        # Stage the file
        subprocess.run(
            ["git", "add", os.path.basename(filepath)],
            cwd=cwd, capture_output=True, timeout=10
        )
        # Commit
        full_message = f"{prefix} {message}"
        result = subprocess.run(
            ["git", "commit", "-m", full_message],
            cwd=cwd, capture_output=True, text=True, timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


def git_revert(filepath: str) -> bool:
    """Revert the file to its last committed state."""
    try:
        cwd = os.path.dirname(os.path.abspath(filepath))
        result = subprocess.run(
            ["git", "checkout", "--", os.path.basename(filepath)],
            cwd=cwd, capture_output=True, timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


def apply_mutation(
    new_code: str,
    agent_file: str = "agent.py",
    git_enabled: bool = True,
    commit_prefix: str = "[autoresearch]",
    max_fix_attempts: int = 3,
    meta_agent_fix_fn=None
) -> tuple[bool, str]:
    """
    Apply a code mutation to the target agent file.
    
    Steps:
    1. Validate the contract (run_agent function exists)
    2. Backup the current file
    3. Write the new code
    4. Syntax check (py_compile)
    5. Import check (subprocess)
    6. If checks fail, optionally ask Meta-Agent to fix (up to N retries)
    7. If all checks pass, return success
    8. If all retries exhausted, restore from backup
    
    Args:
        new_code: The complete new content for agent.py
        agent_file: Path to the agent file
        git_enabled: Whether to use git for commits/reverts
        commit_prefix: Prefix for git commit messages
        max_fix_attempts: Max retries for Meta-Agent to fix syntax errors
        meta_agent_fix_fn: Optional callback to ask Meta-Agent to fix errors
            Signature: fix_fn(code: str, error: str) -> str (fixed code)
    
    Returns:
        (success: bool, message: str)
    """
    filepath = os.path.abspath(agent_file)
    
    # Step 1: Contract check
    print("  [mutate] Checking contract (run_agent function)...")
    ok, err = validate_contract(new_code)
    if not ok:
        return False, f"Contract violation: {err}"
    
    # Step 2: Backup
    print("  [mutate] Creating backup...")
    backup_path = backup_file(filepath)
    
    current_code = new_code
    
    for attempt in range(1, max_fix_attempts + 1):
        # Step 3: Write the new code
        print(f"  [mutate] Writing new code (attempt {attempt}/{max_fix_attempts})...")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(current_code)
        
        # Step 4: Syntax check
        print("  [mutate] Syntax check...")
        ok, err = validate_syntax(filepath)
        if not ok:
            print(f"  [mutate] ✗ Syntax error: {err[:200]}")
            if meta_agent_fix_fn and attempt < max_fix_attempts:
                print(f"  [mutate] Asking Meta-Agent to fix...")
                current_code = meta_agent_fix_fn(current_code, err)
                continue
            else:
                restore_backup(filepath)
                return False, f"Syntax error (attempt {attempt}): {err}"
        
        # Step 5: Import check 
        print("  [mutate] Import validation...")
        ok, err = validate_imports(filepath)
        if not ok:
            print(f"  [mutate] ✗ Import error: {err[:200]}")
            if meta_agent_fix_fn and attempt < max_fix_attempts:
                print(f"  [mutate] Asking Meta-Agent to fix...")
                current_code = meta_agent_fix_fn(current_code, err)
                continue
            else:
                restore_backup(filepath)
                return False, f"Import error (attempt {attempt}): {err}"
        
        # All checks passed!
        print("  [mutate] ✓ All pre-flight checks passed!")
        return True, "Mutation applied successfully"
    
    # Should not reach here, but just in case
    restore_backup(filepath)
    return False, "All fix attempts exhausted"


def rollback(agent_file: str = "agent.py", git_enabled: bool = True) -> bool:
    """
    Rollback the agent file to the last known good state.
    Tries git revert first, then falls back to backup file.
    """
    filepath = os.path.abspath(agent_file)
    
    if git_enabled:
        if git_revert(filepath):
            print("  [mutate] ✓ Rolled back via git")
            return True
    
    if restore_backup(filepath):
        print("  [mutate] ✓ Restored from backup")
        return True
    
    print("  [mutate] ✗ Could not rollback!")
    return False

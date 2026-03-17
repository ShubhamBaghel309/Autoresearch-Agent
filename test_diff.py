"""Test the smart diff engine."""
import os
from mutate import apply_diff, parse_diff_block

# Create a dummy file
with open("dummy_agent.py", "w") as f:
    f.write('''def run_agent(query: str) -> str:
    print("starting")
    return "result"
''')

diff_text = """
HYPOTHESIS: We need better logging.

EDITS:
---
FILE: dummy_agent.py
FIND:
    print("starting")
REPLACE:
    print("starting search...")
    print("analyzing query")
---
"""

print("Testing parse_diff_block...")
edits = parse_diff_block(diff_text)
print(f"Parsed {len(edits)} edits:")
for e in edits:
    print(f"File: {e['file']}")
    print(f"Find: {repr(e['find'])}")
    print(f"Replace: {repr(e['replace'])}")

print("\nTesting apply_diff...")
success, msg = apply_diff(diff_text, git_enabled=False)
print(f"Success: {success}, Msg: {msg}")

with open("dummy_agent.py", "r") as f:
    content = f.read()

print("\nFinal content:")
print(content)

assert "starting search..." in content
assert "analyzing" in content

os.remove("dummy_agent.py")
if os.path.exists("dummy_agent.py.backup"):
    os.remove("dummy_agent.py.backup")

print("\nPASS: Smart Diff Engine works!")

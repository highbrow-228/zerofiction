"""Keeps the test-writer agent inside the tests/ folders.

Claude Code sends the tool call to stdin, exit code 2 blocks it
"""

# Standard library imports
import json
import os
import re
import sys
from pathlib import Path


TESTS = re.compile(
    r"(tests|evals/tests|ingestion/tests|(packages|services)/[^/]+/tests)/.+"
)
FORBIDDEN = {
    "writes to git": r"\bgit\b[^|;&\n]*\s(add|commit|push|pull|checkout"
    r"|switch|restore|stash|merge|rebase|reset|tag|clean|rm|mv|apply)\b",
    "starts containers": r"\b(docker|make)\s",
    "changes dependencies": r"\buv\s+(add|remove|sync|lock|pip)\b"
    r"|\bpip\s+install\b",
    "edits files in place, use check_tests.py break": r"\bsed\b[^|;&\n]*\s"
    r"(-[a-zA-Z]*i|--in-place)",
    "reads secrets": r"\.env\b(?!\.example)",
}

call = json.load(sys.stdin)
tool_input = call["tool_input"]
reason = None

if call["tool_name"] == "Bash":
    for name, pattern in FORBIDDEN.items():
        if re.search(pattern, tool_input["command"]):
            reason = f"the command {name}"
            break
else:
    root = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve()
    path = (root / tool_input["file_path"]).resolve()
    if not (
        path.is_relative_to(root)
        and TESTS.fullmatch(path.relative_to(root).as_posix())
    ):
        reason = f"{path} is outside the tests/ folders"

if reason:
    print(f"Blocked for test-writer: {reason}", file=sys.stderr)
    sys.exit(2)

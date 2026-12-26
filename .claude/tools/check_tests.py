"""Checks tests in a throwaway copy of the repo, without .env and network.

run TEST...                   normal, in reverse order, without torch as in CI
break FILE OLD NEW TEST...    replaces OLD with NEW in FILE, tests must fail

Run with `uv run --no-sync python .claude/tools/check_tests.py`
"""

# Standard library imports
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]

# argv: normal, reverse or ci, then the arguments of pytest
RUNNER = """
import sys
import pytest

mode, *args = sys.argv[1:]

if mode == "ci":
    # Extras that `uv sync --all-packages` does not install
    for name in ("torch", "sentence_transformers", "docling", "onnxruntime"):
        sys.modules[name] = None


class Reverse:
    def pytest_collection_modifyitems(self, items):
        if mode == "reverse":
            items.reverse()


raise SystemExit(pytest.main(args, plugins=[Reverse()]))
"""


def copy_repo(root: Path) -> None:
    """Tracked and new files only, so .env, data and caches stay out."""
    names = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")

    for name in filter(None, names):
        # A deleted file is listed until the deletion is committed
        if (REPO / name).is_file():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, root / name)


def run_pytest(root: Path, mode: str, tests: list[str]) -> int:
    sources = [
        *root.glob("packages/*/src"),
        *root.glob("services/*/src"),
        root / "ingestion/src",
    ]
    # Nothing listens on port 9, so a real request fails at once
    proxy = "http://127.0.0.1:9"
    env = os.environ | {
        # Goes before the editable installs, which point to the real repo
        "PYTHONPATH": os.pathsep.join(map(str, sources)),
        # A file changed within one second would be read from its old .pyc
        "PYTHONDONTWRITEBYTECODE": "1",
        "TIKTOKEN_CACHE_DIR": str(REPO / ".cache/tiktoken"),
        "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": proxy,
        "HTTPS_PROXY": proxy,
        "NO_PROXY": "localhost,127.0.0.1",
    }
    options = [
        "-q",
        "-rfEs",
        "--tb=short",
        "-pno:cacheprovider",
        # A coroutine that was never awaited is a check that never ran
        "-Werror::pytest.PytestUnraisableExceptionWarning",
    ]
    try:
        return subprocess.run(
            [sys.executable, "-c", RUNNER, mode, *options, *tests],
            cwd=root,
            env=env,
            timeout=300,
        ).returncode
    except subprocess.TimeoutExpired:
        print("The tests hang, stopped after 300s.")
        return 124


def run(root: Path, tests: list[str]) -> int:
    failed = []
    for mode in ("normal", "reverse", "ci"):
        print(f"== {mode}", flush=True)
        code = run_pytest(root, mode, tests)
        # 5 is "no tests ran", a file that needs torch is skipped in CI
        if code != 0 and not (mode == "ci" and code == 5):
            failed.append(mode)

    print(f"FAILED: {', '.join(failed)}" if failed else "PASSED")
    return 1 if failed else 0


def break_code(
    root: Path,
    name: str,
    old: str,
    new: str,
    tests: list[str],
) -> int:
    file = root / name
    code = file.read_text(encoding="utf-8")
    if code.count(old) != 1:
        print(f"INVALID: OLD is in {name} {code.count(old)} times, not once")
        return 2

    broken = code.replace(old, new)
    try:
        if file.suffix == ".py":
            compile(broken, name, "exec")
    except SyntaxError as error:
        print(f"INVALID: the broken code does not compile, {error}")
        return 2

    print("== before the change", flush=True)
    if run_pytest(root, "normal", tests) != 0:
        print("INVALID: the tests fail on the code as it is")
        return 2

    print(f"== {old!r} replaced with {new!r}", flush=True)
    file.write_text(broken, encoding="utf-8")
    match run_pytest(root, "normal", tests):
        case 0:
            print("SURVIVED: no test noticed the change")
            return 1
        case 1:
            print("CAUGHT")
            return 0
        case other:
            print(f"INVALID: pytest did not run the tests, exit {other}")
            return 2


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="check-tests-") as folder:
        root = Path(folder)
        match sys.argv[1:]:
            case ["run", *tests] if tests:
                copy_repo(root)
                return run(root, tests)
            case ["break", name, old, new, *tests] if tests:
                copy_repo(root)
                return break_code(root, name, old, new, tests)
            case _:
                print(__doc__)
                return 2


if __name__ == "__main__":
    sys.exit(main())

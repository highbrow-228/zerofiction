# Standard library imports
import shutil
import subprocess
from pathlib import Path

# Third-party imports
import pytest


REPO = Path(__file__).resolve().parents[1]
MASTER = "infra/litellm/.env"


def fresh_copy(root: Path) -> Path:
    """The Makefile and the examples, as after `git clone`."""
    for source in [
        REPO / "Makefile",
        REPO / ".env.example",
        *REPO.glob("infra/*/.env.example"),
    ]:
        target = root / source.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return root


def make_env(root: Path) -> None:
    subprocess.run(["make", "env"], cwd=root, check=True, timeout=30)


def value(file: Path, name: str) -> str:
    """Fails unless the variable is in the file exactly once."""
    [line] = [
        line
        for line in file.read_text().splitlines()
        if line.startswith(f"{name}=")
    ]
    return line.removeprefix(f"{name}=")


def contents(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_fresh_copy_gets_every_env_file_and_folder(tmp_path: Path) -> None:
    root = fresh_copy(tmp_path)

    make_env(root)

    created = {str(path.relative_to(root)) for path in root.rglob(".env")}
    assert created == {
        ".env",
        "infra/litellm/.env",
        "infra/postgres/.env",
        "infra/qdrant/.env",
        "infra/vllm/.env",
    }
    # Docker creates a missing folder as root
    assert (root / ".cache").is_dir()
    assert (root / "logs").is_dir()
    assert (root / "data").is_dir()


def test_each_fresh_copy_gets_its_own_key_in_both_files(
    tmp_path: Path,
) -> None:
    first = fresh_copy(tmp_path / "first")
    second = fresh_copy(tmp_path / "second")

    make_env(first)
    make_env(second)

    first_key = value(first / MASTER, "LITELLM_MASTER_KEY")
    second_key = value(second / MASTER, "LITELLM_MASTER_KEY")
    # LiteLLM requires the prefix
    assert first_key.startswith("sk-")
    assert second_key.startswith("sk-")
    assert first_key != second_key
    assert value(first / ".env", "LLM_API_KEY") == first_key
    assert value(second / ".env", "LLM_API_KEY") == second_key


def test_second_run_changes_no_file(tmp_path: Path) -> None:
    root = fresh_copy(tmp_path)
    make_env(root)
    before = contents(root)

    make_env(root)

    assert contents(root) == before


@pytest.mark.parametrize("key", ["sk-local-dev", "sk-my-own"])
def test_keys_set_by_the_user_are_kept(tmp_path: Path, key: str) -> None:
    root = fresh_copy(tmp_path)
    (root / MASTER).write_text(f"LITELLM_MASTER_KEY={key}\n")
    # The old example had the key in quotes
    (root / ".env").write_text(f'LLM_API_KEY="{key}"\n')

    make_env(root)

    assert (root / MASTER).read_text() == f"LITELLM_MASTER_KEY={key}\n"
    assert (root / ".env").read_text() == f'LLM_API_KEY="{key}"\n'


def test_own_master_key_is_copied_exactly_to_a_new_env(
    tmp_path: Path,
) -> None:
    root = fresh_copy(tmp_path)
    # Special characters of sed and no newline at the end
    (root / MASTER).write_text("LITELLM_MASTER_KEY=sk-a&b/c|d")

    make_env(root)

    assert (root / MASTER).read_text() == "LITELLM_MASTER_KEY=sk-a&b/c|d"
    assert value(root / ".env", "LLM_API_KEY") == "sk-a&b/c|d"


def test_filling_the_key_keeps_the_rest_of_env(tmp_path: Path) -> None:
    root = fresh_copy(tmp_path)
    (root / MASTER).write_text("LITELLM_MASTER_KEY=sk-my-own\n")
    (root / ".env").write_text(
        "# Langfuse\n"
        "LANGFUSE_PUBLIC_KEY=pk-1\n"
        "\n"
        "LLM_API_KEY=\n"
        "LANGFUSE_SECRET_KEY=a%s\\n&b\n"
    )

    make_env(root)

    lines = (root / ".env").read_text().splitlines()
    # The place of the key in the file does not matter
    lines.remove("LLM_API_KEY=sk-my-own")
    assert lines == [
        "# Langfuse",
        "LANGFUSE_PUBLIC_KEY=pk-1",
        "",
        "LANGFUSE_SECRET_KEY=a%s\\n&b",
    ]

"""Saves the chats and scratch scripts of the project into temp/.

One folder per day of the plan, temp/days.json says when each day began
Nothing in temp/ is deleted, so a chat stays after Claude Code drops it
"""

# Standard library imports
import gzip
import json
import re
import subprocess
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / "temp"
TRANSCRIPTS = (
    Path.home() / ".claude" / "projects" / str(ROOT).replace("/", "-")
)

NOISE = re.compile(
    r"<(system-reminder|ide_selection|ide_opened_file|local-command-caveat)"
    r"[^>]*>.*?</\1>",
    re.S,
)
# cat > path <<'E' ... E
HEREDOC_FILE = re.compile(
    r"(?:cat|tee)\s*>\s*\"?([^\s\"]+)\"?\s*<<-?\s*['\"]?(\w+)['\"]?\n"
    r"(.*?)\n\2\b",
    re.S,
)
# python3 - <<'E' ... E
HEREDOC_INLINE = re.compile(
    r"python[\d.]*\s+-\s*<<-?\s*['\"]?(\w+)['\"]?\n(.*?)\n\1\b",
    re.S,
)
SCRIPT_SUFFIXES = {".py", ".sh", ".sql", ".ipynb"}


def main() -> None:
    days = json.loads((TEMP / "days.json").read_text())
    starts = [day["start"] for day in days]

    for transcript in sorted(TRANSCRIPTS.glob("*.jsonl")):
        session = transcript.stem[:8]
        raw: dict[int, list[str]] = defaultdict(list)
        chat: dict[int, list[str]] = defaultdict(list)
        began: dict[int, str] = {}
        scripts: dict[int, dict[str, str]] = defaultdict(dict)
        # Lines before the first time go to the day of that time
        day = None
        early: list[str] = []

        for line in transcript.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            stamp = record.get("timestamp")
            # A later line without a time stays in the day of the line before
            if stamp:
                day = max(bisect_right(starts, stamp[:16]) - 1, 0)
                began.setdefault(day, stamp)
            if day is None:
                early.append(line)
                continue
            raw[day].extend([*early, line])
            early.clear()

            if (
                record.get("type") not in ("user", "assistant")
                or record.get("isSidechain")
                or record.get("isMeta")
                or not stamp
            ):
                continue
            content = record["message"]["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            time = stamp[5:16].replace("T", " ")

            for block in content:
                match block.get("type"):
                    case "text":
                        text = NOISE.sub("", block["text"]).strip()
                        if text.startswith("This session is being continued"):
                            text = "*Context was compacted here*"
                        if text:
                            who = record["type"].capitalize()
                            chat[day].append(f"## {who}, {time}\n\n{text}\n")
                    case "tool_use":
                        tool = block["input"]
                        note = tool.get("description") or tool.get(
                            "file_path", ""
                        )
                        chat[day].append(f"> `{block['name']}` {note}\n")
                        found = scripts[day]
                        if block["name"] == "Write":
                            found[tool["file_path"]] = tool["content"]
                        for path, _, body in HEREDOC_FILE.findall(
                            tool.get("command", "")
                        ):
                            found[path] = body
                        for number, (_, body) in enumerate(
                            HEREDOC_INLINE.findall(tool.get("command", ""))
                        ):
                            name = f"{stamp[5:19]}-{number}.py"
                            found[f"inline/{name.replace(':', '')}"] = body

        for day, lines in raw.items():
            folder = (
                TEMP / f"week-{days[day]['week']}" / f"day-{days[day]['day']}"
            )
            name = f"{began[day][5:16].replace(':', '')}_{session}"
            (folder / "chats" / "raw").mkdir(parents=True, exist_ok=True)
            with gzip.open(
                folder / "chats" / "raw" / f"{name}.jsonl.gz", "wt"
            ) as file:
                file.write("\n".join(lines))
            if chat[day]:
                (folder / "chats" / f"{name}.md").write_text(
                    "\n".join(chat[day])
                )

            for path, body in scripts[day].items():
                source = Path(path)
                if source.is_absolute() and source.is_relative_to(ROOT):
                    source = source.relative_to(ROOT)
                if source.suffix not in SCRIPT_SUFFIXES:
                    continue
                # Files of the repo are in git, only ignored ones are kept
                # data/ and .cache/ hold the scripts of the experiments
                if (
                    not source.is_absolute()
                    and "$" not in str(source)
                    and source.parts[0] != "inline"
                ):
                    ignored = subprocess.run(
                        ["git", "check-ignore", "-q", str(source)],
                        cwd=ROOT,
                    )
                    if ignored.returncode or source.parts[0] == "temp":
                        continue
                # A path outside the repo or with a shell variable
                # keeps only its name
                if source.is_absolute() or "$" in str(source):
                    source = Path(source.name)
                target = folder / "scripts" / source
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(body + "\n")

    print(f"Saved the worklog to {TEMP}")


if __name__ == "__main__":
    main()

# Standard library imports
import hashlib
import json
import random
from itertools import groupby
from operator import attrgetter

# Local imports
from config import GOLDEN_DIR, SEED, SOURCE, TRAPS
from models import Evidence, GoldenQuestion


def load_questions() -> list[GoldenQuestion]:
    with SOURCE.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]

    return [
        GoldenQuestion(
            id=row["financebench_id"],
            question_type=row["question_type"],
            question=row["question"],
            answer=row["answer"],
            evidence=[
                Evidence(
                    doc_name=e["doc_name"],
                    page=e["evidence_page_num"],
                )
                for e in row["evidence"]
            ],
        )
        for row in rows
    ]


def make_traps() -> list[GoldenQuestion]:
    pairs = [(kind, text) for kind in TRAPS for text in TRAPS[kind]]
    return [
        GoldenQuestion(
            id=f"trap_{number:02}",
            question_type=kind,
            question=text,
            answer=None,
            evidence=[],
        )
        for number, (kind, text) in enumerate(pairs, start=1)
    ]


def split(
    rows: list[GoldenQuestion],
) -> tuple[list[GoldenQuestion], list[GoldenQuestion]]:
    """Halves every question type, so dev and test have the same mix."""
    rng = random.Random(SEED)
    dev, test = [], []
    by_type = attrgetter("question_type")

    for _, group in groupby(sorted(rows, key=by_type), key=by_type):
        group = sorted(group, key=attrgetter("id"))
        rng.shuffle(group)

        middle = len(group) // 2

        dev += group[:middle]
        test += group[middle:]

    return dev, test


def to_jsonl(rows: list[GoldenQuestion]) -> bytes:
    rows = sorted(rows, key=attrgetter("id"))
    lines = [
        json.dumps(
            row.model_dump(), 
            ensure_ascii=False
        ) + "\n" for row in rows
    ]
    return "".join(lines).encode()


def main() -> None:
    dev, test = map(
        to_jsonl, 
        split(
            load_questions() + make_traps()
        )
    )

    # Same format as sha256sum, so `sha256sum -c` can check it
    checksum = f"{hashlib.sha256(test).hexdigest()}  test.jsonl\n"
    frozen = GOLDEN_DIR / "test.sha256"
    if frozen.exists() and frozen.read_text() != checksum:
        raise SystemExit("Test is frozen: this build would change it")

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    (GOLDEN_DIR / "dev.jsonl").write_bytes(dev)
    (GOLDEN_DIR / "test.jsonl").write_bytes(test)
    frozen.write_text(checksum)
    print(checksum, end="")


if __name__ == "__main__":
    main()

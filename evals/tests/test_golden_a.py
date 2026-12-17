# Standard library imports
import hashlib
import json
from collections import Counter
from pathlib import Path


GOLDEN_DIR = Path(__file__).parents[1] / "datasets" / "golden_a"


def load(name):
    lines = (GOLDEN_DIR / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_test_split_is_frozen():
    content = (GOLDEN_DIR / "test.jsonl").read_bytes()
    frozen = (GOLDEN_DIR / "test.sha256").read_text().split()[0]
    assert hashlib.sha256(content).hexdigest() == frozen


def test_no_question_is_in_both_splits():
    dev = {row["question"] for row in load("dev.jsonl")}
    test = {row["question"] for row in load("test.jsonl")}
    assert not dev & test


def test_splits_have_the_same_mix():
    dev, test = (
        Counter(row["question_type"] for row in load(name))
        for name in ("dev.jsonl", "test.jsonl")
    )
    assert dev == test

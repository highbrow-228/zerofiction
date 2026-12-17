# Standard library imports
from pathlib import Path


# Relative to the repo root
SOURCE = Path("data/financebench/financebench_open_source.jsonl")
GOLDEN_DIR = Path("evals/datasets/golden_a")
SEED = 42

# Questions the corpus cannot answer, by the reason why
# Each one was checked with a text search over all 84 PDFs
TRAPS = {
    "trap-no-company": [
        "What was Intel's total net revenue (in USD billions) for FY2022?",
        "What is the FY2022 automotive gross margin for Tesla?",
    ],
    "trap-no-period": [
        "How many paid streaming memberships did Netflix have worldwide at the end of FY2021?",
        "What was Microsoft's operating income (in USD millions) for FY2019?",
        "How much membership fee revenue (in USD millions) did Costco report for FY2023?",
        "What were Activision Blizzard's net bookings (in USD billions) for FY2022?",
    ],
    "trap-not-disclosed": [
        "How many paid Creative Cloud subscriptions did Adobe have at the end of FY2022?",
        "How many of Amazon's employees worked in the AWS segment at the end of FY2019?",
        "What was Pfizer's manufacturing cost per dose of Comirnaty in FY2021?",
        "How much revenue (in USD millions) did Nike earn from Air Max shoes in FY2023?",
    ],
}

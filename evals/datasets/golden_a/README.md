# Golden set A

160 questions about financial reports, split in half into `dev.jsonl` and `test.jsonl`. Each half has 25 `metrics-generated`, 25 `domain-relevant` and 25 `novel-generated` questions from FinanceBench, plus 5 traps.

- **dev** is for iterating: prompts, retrieval settings, judge calibration.
- **test** is frozen. Nothing is tuned on it, and CI fails if its SHA-256 differs from `test.sha256`.
- **Traps** (`trap-*`) are our own questions that the reports cannot answer. Their `answer` is `null`, and the right behaviour is to refuse or hand over to a human.
- `page` in `evidence` is the page index in the PDF, counted from zero.

To rebuild: download the dataset with `curl -X POST http://127.0.0.1:8002/corpus/download` (see [Indexing the reports](../../../ingestion/README.md)), then `uv run python -m evals.build_golden_a`.

## Source and license

The 150 non-trap questions and answers come from [FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023, [arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), which its authors license as [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) on [Hugging Face](https://huggingface.co/datasets/PatronusAI/financebench). We dropped some fields, renamed others and added the split and the traps.

`dev.jsonl` and `test.jsonl` are therefore under CC BY-NC 4.0 (non-commercial use only), not under the Apache 2.0 license of this repository.

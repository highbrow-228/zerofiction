# Experiments

What was tested while building [ZeroFiction](../../README.md) and what came out of it. The full reports behind the links are in Ukrainian.

| Experiment | What was tested | Result |
|---|---|---|
| [Context for chunks](2026-12-20-context-previous-header.md) | An LLM writes one line about each chunk before indexing. Does the line help search, and should the LLM also see the line of the previous chunk or page? | The line helps: Recall@5 went from 0.553 to 0.633 on 75 questions. Seeing the previous line did not help, so the LLM gets only the chunk and its page |
| [Rerankers](2026-12-23-reranker-comparison.md) | 24 models that sort the found chunks again: quality, speed and memory | `gte-reranker-modernbert-base` was chosen. With 90 chunks on the GPU, Recall@5 went from 0.487 to 0.667 on 75 questions |
| [Claude Sonnet and GPT](2026-12-26-sonnet-vs-gpt.md) | Which model should write the answers, on 15 questions | About equally good. Sonnet writes the answers, GPT judges them |
| [Old RAG and ZeroFiction](2026-12-26-old-rag-baseline.md) | Does the new search find more than the old one, on 75 questions | Yes. On about the same amount of text context precision went from 0.405 to 0.685, the gain in context recall is not proven |

- **Recall@5** is the share of answer pages found in the top 5.
- **Context precision** shows whether useful chunks come before useless ones.
- **Context recall** is the share of the correct answer that the found text supports.

The questions come from [golden set A](../../evals/datasets/golden_a/README.md).

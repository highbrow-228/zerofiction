# zerofiction
ZeroFiction - LLM agents for financial reports that don't make up numbers: every figure is verified against its source page

The project is at an early stage. For now the stack starts, the reports can be indexed locally and the RAG agent answers a question with the pages it used; the numbers in an answer are not verified yet.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Docker](https://docs.docker.com/get-docker/) with Compose, `git` and `make`. uv installs the right Python version by itself.

1. Clone the repository:
   ```bash
   git clone https://github.com/highbrow-228/zerofiction.git
   cd zerofiction
   ```

2. Start the services:
   ```bash
   make up
   ```
   > The first run creates the `.env` files from their examples. Only answers need an API key, see [Answer API](#answer-api).

3. Check that the API is up:
   ```bash
   curl http://localhost:8010/health
   ```
   > The answer is `{"status":"ok"}`. If the connection is refused, wait a few seconds and try again.

To stop everything, run `make down`. The data in the databases stays.

## Local indexing

Needs an NVIDIA GPU with 16GB and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). No paid API is called.

Start the ingestion API with vLLM, then ask it to download the dataset and to index it:

```bash
make ingest-api
curl -X POST http://127.0.0.1:8002/corpus/download
curl -X POST http://127.0.0.1:8002/corpus/index
```

Each call answers at once with a job. `curl http://127.0.0.1:8002/jobs/<id>` shows the step it is at and the error if it failed, `curl http://127.0.0.1:8002/jobs` lists all jobs. Jobs run one at a time, so the index waits for the download.

The download puts the [FinanceBench](https://github.com/patronus-ai/financebench) questions and the 84 reports they refer to into `data/financebench/`, about 160MB. It skips the files you already have.

The index parses the PDFs, splits them into chunks, adds an LLM context line to each chunk and writes them into Qdrant. On an RTX 5070 Ti the 84 reports take 2h50m from scratch and give 27402 chunks: Docling takes 1h22min, the LLM context 1h10min. vLLM prefix caching makes the context about 1.8 times faster, since the chunks of a report share its text. A stopped run goes on where it was, and a repeat run skips the finished steps in 4 minutes.

`curl -X POST http://127.0.0.1:8002/recall` measures search on the dev questions, the job then holds MRR and Recall@k of dense, BM25 and hybrid search: dense search puts 47% of the answer pages in its top 5. To add one new PDF, send it with `curl -F file=@report.pdf http://127.0.0.1:8002/documents`.

## Search API

`make up` also starts the RAG agent. Other services call it at `http://rag-agent:8003`, from the host it is on the same port. The first start downloads the embedding model and the reranker, 2.9GB. It searches the reports `make index` has written to Qdrant.

```bash
curl http://127.0.0.1:8003/search -H 'Content-Type: application/json' \
  -d '{"question": "What was the net revenue of 3M in 2018?"}'
```

The answer is a list of up to 30 chunks, best first, each with its text, report and page. Pages are counted from zero.

Hybrid search finds the chunks, then [gte-reranker-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) sorts them. The reranker takes an NVIDIA GPU if `make up` finds one, and the CPU otherwise. It reads 90 chunks on the GPU and 30 on the CPU, and the best 30 are returned. On the 75 dev questions with evidence, without a reranker 49% of the answer pages are in the top 5 and MRR is 0.37:

| Reranker on | Answer pages in the top 5 | MRR | One search |
|---|---|---|---|
| RTX 5070 Ti | 67% | 0.58 | 0.6s. |
| Ryzen 7 9800X3D | 61% | 0.51 | 3.5s. |

The [comparison of 24 rerankers](docs/experiments/2026-12-23-reranker-comparison.md) (in Ukrainian) explains the choice. The image is 19.8GB with CUDA and 4.2GB without.

## Answer API

The RAG agent answers a question from the 30 chunks that search returns. Claude Sonnet writes the answer through LiteLLM, so this is a paid API call, about $0.05 per question. Put your key into `ANTHROPIC_API_KEY` in `infra/litellm/.env` and run `make up` again. `LLM_API_KEY` in `.env` must be the same as `LITELLM_MASTER_KEY` in `infra/litellm/.env`. Search works without a key.

```bash
curl http://127.0.0.1:8003/answer -H 'Content-Type: application/json' \
  -d '{"question": "What was the net revenue of 3M in 2018?"}'
```

The answer has `text`, `value`, `unit`, `period`, `confidence` and `sources`, a list of reports and pages counted from zero. The model names only the chunks it used, and code turns them into pages, so it cannot make up a page. If the found chunks are not enough, `text` says "I don't have enough context to answer this question" and what is missing, `sources` is empty and `value` is `null`.

On 15 dev questions Sonnet and GPT answered about equally well. The [comparison](docs/experiments/2026-12-26-sonnet-vs-gpt.md) (in Ukrainian) has the details.

## Compared with the old RAG

ZeroFiction replaces [contextual-retrieval-rag](https://github.com/highbrow-228/contextual-retrieval-rag). Both searched the same 84 reports for the same 75 frozen test questions. ZeroFiction was not tuned on them:

| System | Chunks | Characters of text | Context recall | Context precision |
|---|---|---|---|---|
| Old RAG | 7 | 5473 | 0.277 | 0.332 |
| Old RAG with LLM context | 7 | 5343 | 0.347 | 0.405 |
| ZeroFiction, about the same amount of text | 4 | 6248 | 0.461 | **0.685** |
| ZeroFiction, as `/answer` uses it | 30 | 42123 | **0.573** | 0.543 |

Context recall is the share of the correct answer that the found text supports. Context precision shows whether useful chunks come before useless ones. Both are scored by RAGAS with `gpt-4o-mini`. On the same amount of text the gain in precision over the old RAG with LLM context is significant (p < 0.001), the gain in recall is not (p = 0.056).

The judge gives a low recall when the answer has to be calculated, even if the right page is found. The [full comparison](docs/experiments/2026-12-26-old-rag-baseline.md) (in Ukrainian) covers this and how the rerun differs from the original.

## Data and license

The code is under Apache 2.0. The reports are not stored in this repository. The evaluation questions in [`evals/datasets/golden_a`](evals/datasets/golden_a/README.md) and `evals/judge/calibration.csv` come from FinanceBench and are under CC BY-NC 4.0, so they are for non-commercial use only.

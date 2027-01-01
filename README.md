# ZeroFiction

[![tests](https://github.com/highbrow-228/zerofiction/actions/workflows/tests.yml/badge.svg)](https://github.com/highbrow-228/zerofiction/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

ZeroFiction answers questions about companies' financial reports and names the pages each answer comes from. It works on 84 PDF reports from [FinanceBench](https://github.com/patronus-ai/financebench). If the reports do not have the answer, it says so instead of guessing.

The goal is an agent that never makes up a number. Checking every figure against its source page is not built yet. For now you get hybrid search and answers with sources.

## Results

ZeroFiction replaces my earlier [contextual-retrieval-rag](https://github.com/highbrow-228/contextual-retrieval-rag), the code of a published paper. Both searched the same 84 reports for the same 75 test questions, and ZeroFiction was not tuned on them.

| System | Chunks | Characters of text | Context recall | Context precision |
|---|---|---|---|---|
| Old RAG | 7 | 5473 | 0.277 | 0.332 |
| Old RAG with LLM context | 7 | 5343 | 0.347 | 0.405 |
| ZeroFiction, about the same amount of text | 4 | 6248 | 0.461 | **0.685** |
| ZeroFiction, as it works now | 30 | 42123 | **0.573** | 0.543 |

- **Context recall** is the share of the correct answer that the found text supports.
- **Context precision** shows whether useful chunks come before useless ones.

On about the same amount of text, ZeroFiction puts useful chunks clearly higher (p < 0.001). Its lead in context recall there is not proven (p = 0.056). With all 30 chunks context recall is higher, but the model also reads eight times more text.

Only the found text was compared, not the answers. The scores come from RAGAS with `gpt-4o-mini` as the judge. It often gives a low context recall when the answer has to be calculated, even if the right page was found.

Each design choice was settled by an experiment ([all experiments](docs/experiments/README.md)):

- **A one-line LLM context for each chunk** lifted Recall@5 from 0.553 to 0.633 on 75 questions
- **24 rerankers compared** on quality, speed and memory; `gte-reranker-modernbert-base` lifted Recall@5 from 0.487 to 0.667
- **Claude Sonnet and GPT** wrote about equally good answers on 15 questions, so Sonnet answers and GPT judges

## How it works

```mermaid
flowchart TB
    subgraph index["Indexing, once, on the GPU"]
        direction LR
        pdf["84 PDF reports"] --> docling["Docling<br/>PDF to Markdown, OCR"]
        docling --> ctx["Qwen3-8B on vLLM<br/>one line of context per chunk"]
        ctx --> emb["bge-m3 vectors<br/>+ BM25 text index"]
    end
    emb --> qdrant[("Qdrant")]
    subgraph ask["rag-agent, FastAPI: POST /answer"]
        direction LR
        hybrid["Hybrid search<br/>dense + BM25, RRF"] --> rerank["Reranker<br/>gte-reranker-modernbert-base"]
        rerank --> llm["Claude Sonnet via LiteLLM<br/>structured output"]
        llm --> out["Answer, value, unit, pages<br/>or a refusal"]
    end
    qdrant --> hybrid
    subgraph planned["Planned"]
        direction LR
        verify["Check every figure<br/>against its page"] ~~~ next["LangGraph orchestrator,<br/>MCP server, Chainlit UI"]
    end
    out -.-> verify
```

**Stack:** Python 3.12 (uv workspace), FastAPI, LlamaIndex, Qdrant, Docling, vLLM, LiteLLM, Claude Sonnet, RAGAS with a GPT judge, Docker Compose, pytest on every push in GitHub Actions.

Built with Claude Code: the project's agents, hooks and rules are in [`.claude/`](.claude).

## What you need

- Linux or WSL2 with `git`, `make` and `curl`
- [Docker](https://docs.docker.com/get-docker/) with Compose
- an NVIDIA GPU with 16GB and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for indexing. Once the reports are indexed, search and answers also run on the CPU, one search takes 3.5 s on the CPU and 0.6 s on the GPU
- about 100GB of disk for the Docker images and models
- an [Anthropic API key](https://console.anthropic.com/) for answers. Indexing and search are free

## Settings in `.env`

Clone the repository and create the `.env` files from their examples:

```bash
git clone https://github.com/highbrow-228/zerofiction.git
cd zerofiction
make env
```

Only `ANTHROPIC_API_KEY` has to be filled in. The rest works as it is:

| File | Variable | What it is for |
|---|---|---|
| `infra/litellm/.env` | `ANTHROPIC_API_KEY` | **Fill in.** Claude Sonnet writes the answers |
| `infra/litellm/.env` | `OPENAI_API_KEY` | Optional, for the GPT model used in the evals |
| `infra/litellm/.env` | `LITELLM_MASTER_KEY` | Password of the local LiteLLM proxy. `make env` fills it with a random key, you can change it to your own |
| `.env` | `LLM_API_KEY` | The same key, `make env` copies it here. If you change `LITELLM_MASTER_KEY`, change this one too |
| `.env` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Optional, the services do not use them yet |

The other `infra/*/.env` files hold image versions, the vLLM model and the local Postgres password.

## Quick start

> [!IMPORTANT]
> **Index the reports before you start the stack.** On a fresh clone the database is empty, so search and answers do not work until step 0 is done. It takes about 3 hours and you do it only once.

0. **Index the reports.** Required, before anything else. Follow [Indexing the reports](ingestion/README.md): it shows how to download the reports, index them and check the result. Go on only when the check has passed.

1. **Start the stack.** It uses the GPU if there is one.
   ```bash
   make up
   ```

2. **Check that it is ready.** The first start downloads 2.9GB of models, so the connection may be refused for a few minutes.
   ```bash
   curl http://127.0.0.1:8003/health
   ```
   The stack is ready when it returns `{"status":"ok"}`.

3. **Ask a question**, in the browser or with `curl`. One question costs about $0.05.
   - In the browser: open Swagger at http://127.0.0.1:8003/docs, choose `POST /answer`, press **Try it out**, type your question into the `question` field (it already has an example) and press **Execute**.
   - With `curl`:
     ```bash
     curl http://127.0.0.1:8003/answer \
       --data-urlencode 'question=What was the net revenue of 3M in 2018?'
     ```

   You get the answer in `text`, the number in `value` and `unit`, and the reports and pages in `sources`. Pages are counted from zero. If the reports do not have the answer, the agent says so and `sources` is empty.

   To see only the chunks that were found, send the same request to `/search`. It is free and needs no API key.

4. **Stop it.** The index and the databases stay, so next time `make up` is enough.
   ```bash
   make down
   ```

> To add your own PDF, see [Add your own PDF](ingestion/README.md#add-your-own-pdf).

## License

The code is under [Apache 2.0](LICENSE).

The questions in [`evals/datasets/golden_a`](evals/datasets/golden_a/README.md) and `evals/judge/calibration.csv` come from FinanceBench and are under CC BY-NC 4.0, for non-commercial use only. The reports themselves are not stored in this repository.

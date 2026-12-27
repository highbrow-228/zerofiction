# Indexing the reports

This service fills the database. It downloads the 84 [FinanceBench](https://github.com/patronus-ai/financebench) reports and writes them to Qdrant, where search finds them. You do this once, before the first `make up`.

You need an NVIDIA GPU with 16GB and the `.env` files from the [main README](../README.md#settings-in-env). No paid API is called. Run all commands from the root of the repository.

## 1. Start the ingestion API

```bash
make ingest-api
```

This also starts Qdrant and a local LLM in vLLM.

The steps below use `curl`. You can send the same requests from the browser, in Swagger at http://127.0.0.1:8002/docs.

## 2. Download and index

```bash
curl -X POST http://127.0.0.1:8002/corpus/download
curl -X POST http://127.0.0.1:8002/corpus/index
```

Both calls return at once and the work goes on in the background, one job after the other. See how far it is:

```bash
curl http://127.0.0.1:8002/jobs
```

The download is about 160MB. Indexing takes 2h50m on an RTX 5070 Ti and goes through these steps:

| `status` | What happens | Time |
|---|---|---|
| `parsing` | Docling turns the PDFs into Markdown | 1h22min |
| `chunking` | The text is split into chunks of up to 512 tokens, a table stays whole | 3s. |
| `describing` | The local LLM writes one line about each chunk | 1h10min |
| `indexing` | The chunks get embeddings and go to Qdrant | 3 min |

The rest of the time goes to building the Docker image. If indexing stops halfway, send the index request again and it goes on from where it was.

## 3. Check that everything was indexed

1. In `/jobs` both jobs have `"status": "done"`, and the index job has `"chunks"` close to 27402. A failed job has the reason in `"error"`, and the details are in `logs/ingestion.log`.
2. Search finds the right pages. Start the check, then look at its `metrics` in `/jobs`:
   ```bash
   curl -X POST http://127.0.0.1:8002/recall
   curl http://127.0.0.1:8002/jobs
   ```
   For `dense`, `Recall@5` should be about 0.47. This is the share of answer pages found in the top 5, on 75 questions and before reranking.

## 4. Stop the ingestion API

```bash
make down
```

This frees the GPU, and the index stays. Now go on with [step 1 of the quick start](../README.md#quick-start).

## Add your own PDF

Start the ingestion API with `make ingest-api`, then send the file:

```bash
curl -F file=@report.pdf http://127.0.0.1:8002/documents
```

Its progress is in `/jobs` too. A PDF with the same name replaces the old one.

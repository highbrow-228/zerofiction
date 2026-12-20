.PHONY: env up down gpu-up gpu-down smoke-trace download golden-a parse chunk context index ingest-api clean

ENV_EXAMPLES := .env.example $(wildcard infra/*/.env.example)

# Containers run as the host user, compose reads these
export UID := $(shell id -u)
export GID := $(shell id -g)

# Local runs keep their model caches in .cache too
export XDG_CACHE_HOME := $(CURDIR)/.cache
export TIKTOKEN_CACHE_DIR := $(CURDIR)/.cache/tiktoken

# Creates every missing .env/.cache from its example on first run
# logs/ too, Docker would make it owned by root
env:
	@for example in $(ENV_EXAMPLES); do \
		test -f "$${example%.example}" || cp "$$example" "$${example%.example}"; \
	done
	@mkdir -p .cache logs

up: env
	docker compose up -d --build

down:
	docker compose down

# Starts vLLM and waits until the model is loaded
gpu-up: env
	docker compose -f docker-compose.gpu.yml up -d --wait

# Frees the GPU, the downloaded model stays in .cache
# the ingestion API goes down too
gpu-down:
	docker compose -f docker-compose.gpu.yml --profile api down

# Sends one test trace to Langfuse and prints its link
smoke-trace:
	uv run --package common --env-file .env python -m common.smoke_trace

# Downloads FinanceBench questions and their PDFs into data/
download:
	uv run --package ingestion python -m ingestion.download

# Splits golden set A into dev and test, needs `make download` first
golden-a:
	uv run --package evals python evals/build_golden_a.py

# Parses the PDFs on the GPU into data/parsed/<doc>.md
# needs `make download` first
parse: env
	docker compose -f docker-compose.gpu.yml run --rm --build ingestion

# Splits data/parsed/<doc>.md into data/chunks/<doc>.jsonl
# needs `make parse` first, runs on the CPU in a few minutes
chunk: env
	uv run --package ingestion python -m ingestion.chunk

# Adds report metadata and an LLM context to every chunk
# into data/context/<doc>.jsonl, needs `make chunk` first
# starts vLLM, `make gpu-down` frees the GPU after
context: gpu-up
	uv run --package ingestion python -m ingestion.contextualize

# Writes data/context/<doc>.jsonl into Qdrant with their vectors
# needs `make context` first, starts Qdrant, embeds on the GPU
index: env
	docker compose up -d --wait qdrant
	uv run --package ingestion --extra embed python -m ingestion.index

# Starts the ingestion API on 127.0.0.1:8002 with vLLM and Qdrant
# POST /documents takes a new PDF and runs it through every step
# up to Qdrant, GET /documents/<id> tells how far it is
ingest-api: env
	docker compose up -d --wait qdrant
	docker compose -f docker-compose.gpu.yml --profile api up -d --build --wait

# Deletes every cache of the project, the models too
# they are downloaded again on the next run
# vLLM is stopped first, it reads its model from .cache
clean: gpu-down
	rm -rf .cache .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +

.PHONY: env up down download index recall ingest-api clean

GPU := docker-compose.gpu.yml
RAG_GPU := docker-compose.rag-gpu.yml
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

# The RAG agent gets the GPU if the host and Docker both have it
up: env
	@files="-f docker-compose.yml"; \
	if nvidia-smi >/dev/null 2>&1 && docker info 2>/dev/null | grep -q nvidia; then \
		files="$$files -f $(RAG_GPU)"; \
	fi; \
	set -x; docker compose $$files up -d --build

down:
	docker compose -f $(GPU) --profile api down
	docker compose down

# Downloads FinanceBench questions and their PDFs into data/
download:
	uv run --package ingestion python -m ingestion.download

# Indexes data/financebench/pdfs into Qdrant on the GPU, about 2.5h
# parse, chunk, describe with vLLM, embed, each step reuses the last run
# a stopped run goes on where it was
index: env
	docker compose up -d --wait qdrant
	docker compose -f $(GPU) run --rm --build ingestion
	uv run --package ingestion python -m ingestion.chunk
	docker compose -f $(GPU) up -d --wait
	uv run --package ingestion python -m ingestion.contextualize
	docker compose -f $(GPU) down
	uv run --package ingestion --extra embed python -m ingestion.index

# How often search over Qdrant finds the answer pages of golden_a dev
recall: env
	docker compose up -d --wait qdrant
	uv run --package ingestion --extra embed python -m ingestion.recall

# API on INGESTION_PORT, POST /documents indexes one new PDF
# `make down` stops it and frees the GPU
ingest-api: env
	docker compose up -d --wait qdrant
	docker compose -f $(GPU) --profile api up -d --build --wait

# Deletes every cache of the project, the models too
# they are downloaded again on the next run
clean: down
	rm -rf .cache .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +

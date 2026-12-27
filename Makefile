.PHONY: env up down ingest-api clean

GPU := docker-compose.gpu.yml
RAG_GPU := docker-compose.rag-gpu.yml
ENV_EXAMPLES := .env.example $(wildcard infra/*/.env.example)

# Containers run as the host user, compose reads these
export UID := $(shell id -u)
export GID := $(shell id -g)

# Local runs keep their model caches in .cache too
export XDG_CACHE_HOME := $(CURDIR)/.cache
export TIKTOKEN_CACHE_DIR := $(CURDIR)/.cache/tiktoken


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

# Ingestion API on INGESTION_PORT with vLLM, both on the GPU
# it downloads the dataset, indexes the corpus or one PDF, measures recall
# `make down` stops it and frees the GPU
ingest-api: env
	docker compose up -d --wait qdrant
	docker compose -f $(GPU) --profile api up -d --build --wait

# Deletes every cache of the project, the models too
# they are downloaded again on the next run
clean: down
	rm -rf .cache .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +

# Creates every missing .env/.cache from its example on first run
# logs/ and data/ too, Docker would make them owned by root
# An empty LiteLLM key gets a random value, one already set is kept
env:
	@for example in $(ENV_EXAMPLES); do \
		test -f "$${example%.example}" || cp "$$example" "$${example%.example}"; \
	done
	@mkdir -p .cache logs data
	@if grep -q '^LITELLM_MASTER_KEY=$$' infra/litellm/.env; then \
		key="sk-$$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"; \
		sed -i "s/^LITELLM_MASTER_KEY=$$/&$$key/" infra/litellm/.env; \
	fi
	@if grep -q '^LLM_API_KEY=$$' .env; then \
		key="$$(sed -n 's/^LITELLM_MASTER_KEY=//p' infra/litellm/.env)"; \
		rest="$$(grep -v '^LLM_API_KEY=$$' .env)"; \
		printf '%s\nLLM_API_KEY=%s\n' "$$rest" "$$key" > .env; \
	fi

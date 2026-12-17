.PHONY: up down smoke-trace download golden-a

ENV_EXAMPLES := .env.example $(wildcard infra/*/.env.example)

# Creates every missing .env from its example on first run
up:
	@for example in $(ENV_EXAMPLES); do \
		test -f "$${example%.example}" || cp "$$example" "$${example%.example}"; \
	done
	docker compose up -d --build

down:
	docker compose down

# Sends one test trace to Langfuse and prints its link
smoke-trace:
	uv run --package common --env-file .env python -m common.smoke_trace

# Downloads FinanceBench questions and their PDFs into data/
download:
	uv run --package ingestion python -m ingestion.download

# Splits golden set A into dev and test, needs `make download` first
golden-a:
	uv run --package evals python evals/build_golden_a.py

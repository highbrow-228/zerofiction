.PHONY: up smoke-trace

ENV_EXAMPLES := .env.example $(wildcard infra/*/.env.example)

# Creates every missing .env from its example on first run
up:
	@for example in $(ENV_EXAMPLES); do \
		test -f "$${example%.example}" || cp "$$example" "$${example%.example}"; \
	done
	docker compose up -d --build

# Sends one test trace to Langfuse and prints its link
smoke-trace:
	uv run --package common --env-file .env python -m common.smoke_trace

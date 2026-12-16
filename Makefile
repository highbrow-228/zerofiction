.PHONY: up

ENV_EXAMPLES := .env.example $(wildcard infra/*/.env.example)

# Creates every missing .env from its example on first run
up:
	@for example in $(ENV_EXAMPLES); do \
		test -f "$${example%.example}" || cp "$$example" "$${example%.example}"; \
	done
	docker compose up -d --build

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

ENV UV_LINK_MODE=copy
ENV UV_FROZEN=1
ENV UV_NO_DEV=1
ENV PATH="/app/.venv/bin:$PATH"

# Dependencies of every workspace package, without their code
# this layer is rebuilt only when uv.lock or pyproject.toml change
COPY pyproject.toml uv.lock ./

# The uv cache lives in a BuildKit mount, not in the image
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync \
        --all-packages \
        --no-install-workspace

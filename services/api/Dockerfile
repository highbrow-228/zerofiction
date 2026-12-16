FROM base

# The build context is the repo root
# uv needs every workspace member's pyproject.toml
COPY . .

# Dependencies come from the base image, this installs only api and common
# --inexact keeps the other services' dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync \
        --package api \
        --inexact

CMD ["python", "-m", "api"]

FROM base

# The build context is the repo root
COPY . .

# Docling, CUDA torch and the embedding model come only with
# the parse and embed extras, so the other images stay small
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync \
        --package ingestion \
        --extra parse \
        --extra embed \
        --inexact

CMD ["python", "-m", "ingestion.parse"]

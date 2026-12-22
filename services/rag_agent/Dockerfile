FROM base

COPY . .

# uv.lock has the CUDA build of torch, about 10 GB more than the CPU one
# so the locked versions go in as constraints and torch comes for the CPU
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export \
        --package rag-agent \
        --extra embed \
        --no-emit-workspace \
        --no-hashes \
        --output-file /tmp/constraints.txt \
        --quiet \
    && uv pip install \
        --torch-backend cpu \
        --constraints /tmp/constraints.txt \
        "./services/rag_agent[embed]"

CMD ["python", "-m", "rag_agent.api"]

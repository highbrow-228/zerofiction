FROM base

COPY . .

# uv.lock has the CUDA build of torch, about 10GB more than the CPU one
# so the locked versions go in as constraints and torch comes for the CPU
# docker-compose.rag-gpu.yml empties TORCH_BACKEND to get the CUDA build
ARG TORCH_BACKEND=cpu
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export \
        --package rag-agent \
        --extra embed \
        --no-emit-workspace \
        --no-hashes \
        --output-file /tmp/constraints.txt \
        --quiet \
    && uv pip install \
        ${TORCH_BACKEND:+--torch-backend $TORCH_BACKEND} \
        --constraints /tmp/constraints.txt \
        "./services/rag_agent[embed]"

CMD ["python", "-m", "rag_agent.api"]

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates git gcc libc6-dev python3 python3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /app

COPY pyproject.toml .python-version README.md ./
COPY sdwebui_ng ./sdwebui_ng

RUN uv sync --no-dev

EXPOSE 7860
VOLUME ["/app/models", "/app/embeddings", "/app/outputs"]

ENTRYPOINT [".venv/bin/python", "-m", "sdwebui_ng.cli", "--listen", "--port", "7860"]

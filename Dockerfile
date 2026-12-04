FROM python:3.12-slim AS base-builder

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./


FROM base-builder AS app-builder

RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM base-builder AS worker-builder

RUN uv sync --frozen --no-dev --extra worker --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra worker --no-editable


FROM python:3.12-slim AS worker

RUN useradd --system --create-home app

WORKDIR /app

COPY --from=worker-builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 BOOKREC_WORKER_HOST=0.0.0.0

USER app

EXPOSE 8001

CMD ["bookrec-worker"]


FROM python:3.12-slim AS app

RUN useradd --system --no-create-home app

WORKDIR /app

COPY --from=app-builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

CMD ["uvicorn", "bookrec.main:app", "--host", "0.0.0.0", "--port", "8000"]

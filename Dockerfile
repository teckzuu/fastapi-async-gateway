FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8000
CMD ["uv", "run", "--no-project", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen
CMD ["uv", "run", "uvicorn", "research_agent.main:app", "--host", "0.0.0.0", "--port", "8000"]
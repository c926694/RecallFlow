FROM python:3.13-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY backend/pyproject.toml backend/uv.lock* backend/alembic.ini ./
RUN uv sync --no-dev --frozen || uv sync --no-dev

COPY backend/app ./app
COPY backend/migrations ./migrations
COPY backend/testdata ./testdata

EXPOSE 38080

CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "38080"]

.PHONY: infra infra-down migrate server worker eval test frontend-dev frontend-build

infra:
	docker compose -f deployments/docker-compose.yml up -d postgres redis minio

infra-down:
	docker compose -f deployments/docker-compose.yml down

migrate:
	cd backend && uv run alembic upgrade head

server:
	cd backend && uv run uvicorn app.main:app --host 0.0.0.0 --port 38080 --reload

worker:
	cd backend && uv run python -m app.worker

eval:
	cd backend && uv run python -m app.cli.eval

test:
	cd backend && uv run pytest -v

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

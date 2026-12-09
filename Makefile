.PHONY: install lint typecheck test run-backend run-frontend ingest eval docker-up

PYTHON ?= python3
BACKEND_DIR = backend
FRONTEND_DIR = frontend

install:
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -e ".[dev]"

lint:
	cd $(BACKEND_DIR) && ruff check app tests
	cd $(BACKEND_DIR) && ruff format --check app tests

typecheck:
	cd $(BACKEND_DIR) && mypy app

test:
	cd $(BACKEND_DIR) && pytest --cov=app --cov-report=term-missing

run-backend:
	cd $(BACKEND_DIR) && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd $(FRONTEND_DIR) && npm run dev

ingest:
	cd $(BACKEND_DIR) && $(PYTHON) -m app.ingestion.cli --dir ../data/raw

eval:
	$(PYTHON) eval/run_eval.py

docker-up:
	docker compose up --build

.PHONY: install lint typecheck test run-backend run-frontend ingest delete-doc reset-index eval docker-up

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

delete-doc:
	@test -n "$(FILE)" || (echo "Usage: make delete-doc FILE=<filename_or_document_id>" && exit 1)
	cd $(BACKEND_DIR) && $(PYTHON) -m app.ingestion.cli --delete "$(FILE)"

reset-index:
	cd $(BACKEND_DIR) && $(PYTHON) -m app.ingestion.cli --reset --yes

eval:
	$(PYTHON) eval/run_eval.py

docker-up:
	docker compose up --build

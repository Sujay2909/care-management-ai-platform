.PHONY: help install dev test lint format build up down logs clean fine-tune eval-models

PYTHON := python3
PIP    := pip3
APP    := app.main:app

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install all Python dependencies
	$(PIP) install -r requirements.txt

dev: ## Start local dev server with hot-reload
	uvicorn $(APP) --reload --host 0.0.0.0 --port 8000

test: ## Run all pytest tests with coverage
	pytest tests/ -v --cov=app --cov=ml --cov=mlops --cov-report=term-missing

lint: ## Lint and type-check
	ruff check . && mypy app/ ml/ mlops/ --ignore-missing-imports

format: ## Auto-format with ruff
	ruff format .
	ruff check --fix .

build: ## Build the API Docker image
	docker build -f infra/docker/Dockerfile.api -t care-mgmt-api:local .

up: ## Start all services via docker-compose
	docker compose up -d

down: ## Stop all services
	docker compose down

logs: ## Tail API logs
	docker compose logs -f api

clean: ## Remove compiled Python files and test artifacts
	find . -type d -name __pycache__ | xargs rm -rf
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml

seed: ## Seed local database with sample data
	$(PYTHON) scripts/seed_data.py

fine-tune: ## Launch SageMaker fine-tuning (requires AWS creds)
	$(PYTHON) -m ml.models.fine_tune \
		--task claim_classification \
		--epochs 5 \
		--train-s3 s3://care-mgmt-models/training/claims_train.jsonl \
		--val-s3   s3://care-mgmt-models/training/claims_val.jsonl

eval-models: ## Evaluate all deployed models and log to MLflow
	$(PYTHON) scripts/evaluate_models.py --model all

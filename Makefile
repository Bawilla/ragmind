# AgentMind — common tasks. Needs GNU make (Linux/macOS, or Git Bash/WSL on Windows).
PYTHON ?= python
IMAGE  ?= agentmind
PORT   ?= 10000
CONFIG ?= baseline

.PHONY: help install dev-install lint format typecheck test eval eval-retrieval run docker-build docker-run

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	$(PYTHON) -m pip install -r requirements.txt

dev-install: install  ## Install runtime + dev tools and the pre-commit hooks
	$(PYTHON) -m pip install -r requirements-dev.txt
	pre-commit install

lint:  ## Ruff lint + format check
	ruff check .
	ruff format --check .

format:  ## Auto-fix lint issues and format
	ruff check --fix .
	ruff format .

typecheck:  ## Mypy (lenient for now)
	mypy api.py embeddings.py mlflow_tracker.py sagemaker_tracker.py monitoring scripts

test:  ## Run the test suite
	$(PYTHON) -m pytest

eval:  ## Full evaluation: retrieval + generation (needs GROQ_API_KEY)
	@test -f evals/run_eval.py || { echo "evals/run_eval.py does not exist yet (phase 2)"; exit 1; }
	$(PYTHON) evals/run_eval.py --config $(CONFIG)

eval-retrieval:  ## Retrieval-only evaluation (no LLM calls)
	@test -f evals/run_eval.py || { echo "evals/run_eval.py does not exist yet (phase 2)"; exit 1; }
	$(PYTHON) evals/run_eval.py --config $(CONFIG) --retrieval-only

run:  ## Run the API locally with auto-reload (default port 10000)
	$(PYTHON) -m uvicorn api:app --reload --port $(PORT)

docker-build:  ## Build the image Render deploys
	docker build -t $(IMAGE) .

docker-run:  ## Run the image with .env, capped at 512 MB like Render free
	docker run --rm -p $(PORT):10000 --memory=512m --env-file .env $(IMAGE)

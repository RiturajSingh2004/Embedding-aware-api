.PHONY: setup test gen tune run report clean lint

PYTHON ?= python
VENV := .venv

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/Scripts/pip install -e ".[dev]"

test:
	$(VENV)/Scripts/pytest -q

gen:
	$(VENV)/Scripts/semstate-bench gen --config configs/main.yaml

tune:
	$(VENV)/Scripts/semstate-bench tune --config configs/dev_tuning.yaml

run:
	$(VENV)/Scripts/semstate-bench run --config configs/main.yaml

report:
	$(VENV)/Scripts/semstate-bench report --config configs/main.yaml

lint:
	$(VENV)/Scripts/ruff check src/ tests/
	$(VENV)/Scripts/mypy src/semstate/

clean:
	rm -rf $(VENV) build/ dist/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +

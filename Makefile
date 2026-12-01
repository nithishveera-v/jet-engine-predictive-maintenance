.PHONY: setup data test lint format eda train evaluate p3 clean serve dashboard docker drift

PYTHON ?= $(shell command -v python3.12 || command -v python3.11 || command -v python3)
VENV := .venv
VENV_PY := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
VENV_RUFF := $(VENV)/bin/ruff
VENV_PYTEST := $(VENV)/bin/pytest
CONFIG ?= configs/default.yaml
HOST ?= 127.0.0.1
API_PORT ?= 8000
DASH_PORT ?= 8501

setup:
	@if [ ! -d "$(VENV)" ]; then \
		$(PYTHON) -m venv $(VENV); \
	fi
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -e ".[dev]"

data:
	$(VENV_PY) scripts/download_data.py --config $(CONFIG)

eda:
	$(VENV_PY) scripts/run_eda.py --config $(CONFIG)
	$(VENV_PY) -m jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --inplace --ExecutePreprocessor.timeout=300 2>/dev/null || \
	$(VENV_PY) -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('notebooks/01_eda.ipynb', as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); nbformat.write(nb, 'notebooks/01_eda.ipynb')"

train:
	$(VENV_PY) -u scripts/train_rul.py --config $(CONFIG)

evaluate:
	$(VENV_PY) -u scripts/evaluate_rul.py --config $(CONFIG)

serve:
	$(VENV_PY) -m uvicorn turbofan_pdm.api.app:app --host $(HOST) --port $(API_PORT)

dashboard:
	$(VENV_PY) -m streamlit run src/turbofan_pdm/dashboard/app.py --server.port $(DASH_PORT)

drift:
	$(VENV_PY) scripts/drift_report.py --config $(CONFIG)

docker:
	docker compose build

p3:
	$(VENV_PY) -u scripts/run_p3.py --config $(CONFIG)

test:
	$(VENV_PYTEST)

lint:
	$(VENV_RUFF) check src tests scripts
	$(VENV_RUFF) format --check src tests scripts

format:
	$(VENV_RUFF) check --fix src tests scripts
	$(VENV_RUFF) format src tests scripts

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__
	find src tests scripts -type d -name "__pycache__" -exec rm -rf {} +

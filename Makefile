PYTHON ?= python3
VENV   := .venv
PY     := $(VENV)/bin/python
PIP    := $(VENV)/bin/pip

.PHONY: help setup sample-data ingest reindex run eval clean

help:
	@echo "make setup        Create .venv and install dependencies"
	@echo "make sample-data  Regenerate the sample documents"
	@echo "make ingest       Index new or changed documents"
	@echo "make reindex      Rebuild the index from scratch"
	@echo "make run          Start the app"
	@echo "make eval         Run the evaluation questions"
	@echo "make clean        Delete the index, logs and caches"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -r requirements.txt
	@test -f .env || cp .env.example .env
	@echo "Setup complete. Next: make ingest && make run"

sample-data:
	$(PY) scripts/generate_sample_docs.py

ingest:
	$(PY) -m app.ingest

reindex:
	$(PY) -m app.ingest --rebuild

run:
	$(VENV)/bin/streamlit run app/ui/streamlit_app.py

eval:
	$(PY) scripts/run_eval.py

clean:
	rm -rf vectorstore logs
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

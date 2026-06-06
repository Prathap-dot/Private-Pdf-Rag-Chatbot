.PHONY: install test lint serve ingest

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check .

serve:
	rag serve --reload

ingest:
	rag ingest


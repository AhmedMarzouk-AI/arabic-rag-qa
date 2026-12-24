.PHONY: data corpus index eval eval-dense figures readme ask test lint all

all: data corpus index eval readme

data:
	python scripts/download_data.py

corpus:
	python scripts/build_corpus.py

index: corpus
	python -m ragqa build --corpus data/processed/corpus.jsonl --out index/bm25

eval: index
	python scripts/run_eval.py

eval-dense: eval
	python scripts/run_dense.py

figures:
	python scripts/figures.py

readme: figures
	python scripts/report.py

ask:
	python -m ragqa ask "$(q)"

test:
	python -m pytest -q

lint:
	python -m ruff check .

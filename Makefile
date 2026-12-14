# Convenience targets. Every target is a thin wrapper around a command in README.md.
PY ?= python3
DATA ?= data
RESULTS ?= results
SMOKE_DIR ?= /tmp/prepmem_mock
MODELS ?= qwen3.5:9b,gemma4:12b
DATASETS ?= wtq,tabfact,tablebench

.PHONY: help install data test smoke matrix ablation compare

help:
	@echo 'make install | data | test | smoke | matrix | ablation | compare'

install:
	$(PY) -m pip install -r requirements.txt

# WTQ + TableBench are downloaded, TabFact is copied from data_bundle/.
data:
	$(PY) scripts/download_data.py --data-root $(DATA) --datasets all --bundle data_bundle

test:
	$(PY) -m pytest -q

# Offline smoke test: mock LLM + hashing embedder, both model names, all 3 datasets.
# Needs only WTQ in $(DATA) (TabFact comes from data_bundle/, TableBench from the test fixture).
smoke:
	$(PY) scripts/download_data.py --data-root $(DATA) --datasets wtq
	rm -rf $(SMOKE_DIR) && mkdir -p $(SMOKE_DIR)/data/tablebench
	ln -s $(abspath $(DATA))/WikiTableQuestions $(SMOKE_DIR)/data/WikiTableQuestions
	cp -r data_bundle/tabfact $(SMOKE_DIR)/data/tabfact
	cp tests/fixtures/tablebench_sample.jsonl $(SMOKE_DIR)/data/tablebench/TableBench.jsonl
	$(PY) scripts/run_matrix.py --backend mock --embed-backend hashing --data-root $(SMOKE_DIR)/data --results-dir $(SMOKE_DIR)/results --n-tables 2 --q-per-table 2 --log-level WARNING

# Real runs: need `ollama serve` with the models and nomic-embed-text pulled. Resumable.
matrix:
	$(PY) scripts/run_matrix.py --models $(MODELS) --datasets $(DATASETS) --conditions none,prepmem --backend ollama --embed-backend ollama --embed-model nomic-embed-text --data-root $(DATA) --results-dir $(RESULTS)

ablation:
	$(PY) scripts/run_matrix.py --models qwen3.5:9b --datasets wtq --conditions none,prepmem --ablation --backend ollama --embed-backend ollama --embed-model nomic-embed-text --data-root $(DATA) --results-dir $(RESULTS)

compare:
	$(PY) scripts/compare_runs.py --results-dir $(RESULTS)

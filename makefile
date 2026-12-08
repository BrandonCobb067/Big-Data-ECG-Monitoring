# Modular ECG Big Data Pipeline Makefile
.DEFAULT_GOAL := help
SHELL := /bin/bash

# Configurable Variables (override via CLI, e.g. make bench DATASET=mitbih)
VENV             ?= heart
VENV_DIR         := $(CURDIR)/$(VENV)
PYTHON           := $(VENV_DIR)/bin/python
PIP              := $(VENV_DIR)/bin/pip
RUFF             := $(VENV_DIR)/bin/ruff
SPARK_SUBMIT     := $(VENV_DIR)/bin/spark-submit
SYS_PYTHON       := $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null)
REQUIREMENTS     ?= requirements.txt
VENV_STAMP       := $(VENV_DIR)/.installed

KAFKA_DIR        ?= $(HOME)/kafka_2.13-4.4.0
KAFKA_BIN        ?= $(KAFKA_DIR)/bin/kafka-topics.sh
SPARK_KAFKA_PKG  ?= org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0

ALL_DATASETS     := chapman mitbih peco transfer ptbxl
DATASET          ?= chapman
PIPELINE         ?= A
WAVELET          ?= 0
WAVELET_FLAG     := $(if $(filter 1,$(WAVELET)),--include-wavelet,)
MAX_RECORDS      ?= 2000
EPOCHS           ?= 15
MONGO_BATCH_SIZE ?= 50

# Automatically route all recipes and child subprocesses (run_benchmarks.py, Spark) into the project virtual environment even if it was not manually activated.
export PATH                  := $(VENV_DIR)/bin:$(PATH)
export VIRTUAL_ENV           := $(VENV_DIR)
export PYSPARK_PYTHON        := $(PYTHON)
export PYSPARK_DRIVER_PYTHON := $(PYTHON)

# Expected raw archives produced/verified by setup_workspace.sh
REQUIRED_DATA := \
	data/mitbih/raw/mit-bih-dataset.zip \
	data/ptbxl/raw/ptb-xl-dataset.zip \
	data/ieee_peco/raw/peco-dataset.zip \
	data/chapman/raw/ECGData.zip \
	data/ieee_transfer_learning/raw/DataFall.zip

.PHONY: help install install-force setup setup-force \
        check-java check-mongo check-kafka check-services \
        all bench-all bench validate spark simulate status \
        reset rerun-all rerun format format-check

# Help
help:
	@echo "ECG Pipeline Makefile Targets:"
	@echo "  make all                       - Auto-setup '$(VENV)' venv, dependencies, data, service checks, & all 5 benchmarks"
	@echo "  make install                   - Create '$(VENV)' venv (if missing) and ensure requirements.txt dependencies are installed"
	@echo "  make install-force             - Force-reinstall all packages from $(REQUIREMENTS) into '$(VENV)'"
	@echo "  make setup                     - Run setup_workspace.sh ONLY if any dataset archive is missing"
	@echo "  make setup-force               - Force-run setup_workspace.sh"
	@echo "  make bench-all                 - Ensure env & services, then stream, process, and validate all 5 datasets"
	@echo "  make bench DATASET=<name>      - Run one or more datasets (e.g. DATASET='mitbih peco')"
	@echo "  make bench DATASET='chapman mitbih' WAVELET=1 - Compare A/B/C"
	@echo "  make validate DATASET=<name>   - Run PyTorch/DSP validator only (MongoDB required; Kafka/Spark not needed)"
	@echo "  make spark                     - Start Spark Structured Streaming consumer standalone"
	@echo "  make simulate DATASET=x PIPELINE=A|B|C - Run Async Stream Simulator standalone"
	@echo "  make status                    - Show MongoDB document counts by dataset and pipeline"
	@echo "  make format                    - Format all Python files in place using Ruff (AST-preserving)"
	@echo "  make format-check              - Preview Ruff formatting diffs without modifying any files"
	@echo "  make reset                     - Wipe MongoDB, Spark checkpoints, Kafka topic, and ./results (keeps data/ & $(VENV)/)"
	@echo "  make rerun-all                 - Reset runtime state and rerun all 5 datasets from scratch"
	@echo "  make rerun DATASET=<name>      - Reset runtime state and rerun a specific dataset"

# 0. Automatic Virtual Environment & Dependency Management
$(VENV_STAMP): $(REQUIREMENTS)
	@if [ ! -f "$(REQUIREMENTS)" ]; then \
		echo ""; \
		echo "[env] ERROR: '$(REQUIREMENTS)' not found in $(CURDIR)."; \
		echo "      Restore it from git or create it before running make."; \
		echo ""; \
		exit 1; \
	fi
	@if [ ! -x "$(PYTHON)" ]; then \
		if [ -z "$(SYS_PYTHON)" ]; then \
			echo ""; \
			echo "[env] ERROR: Neither 'python3' nor 'python' was found on PATH."; \
			echo "      Install Python 3.10+ first: sudo apt update && sudo apt install -y python3 python3-venv python3-pip"; \
			echo ""; \
			exit 1; \
		fi; \
		echo "[env] Creating virtual environment at '$(VENV_DIR)'..."; \
		$(SYS_PYTHON) -m venv "$(VENV_DIR)" || { \
			echo ""; \
			echo "[env] ERROR: Failed to create virtual environment '$(VENV)'."; \
			echo "      On Ubuntu/Debian, install the venv module with:"; \
			echo "        sudo apt update && sudo apt install -y python3-venv python3-pip"; \
			echo ""; \
			rm -rf "$(VENV_DIR)"; \
			exit 1; \
		}; \
	fi
	@echo "[env] Verifying dependencies inside '$(VENV)'..."
	@if $(PYTHON) -c "import importlib.metadata as m, re, sys; norm = lambda s: re.sub(r'[-_.]+', '-', s).lower(); installed = {norm(d.metadata['Name']) for d in m.distributions() if d.metadata and d.metadata.get('Name')}; reqs = [re.split(r'[<>=!~;\s\[]', l.strip())[0] for l in open('$(REQUIREMENTS)') if l.strip() and not l.strip().startswith('#')]; missing = [r for r in reqs if r and norm(r) not in installed]; print('[env] Missing packages in $(VENV): ' + ', '.join(missing)) if missing else None; sys.exit(1 if missing else 0)"; then \
		echo "[env] All dependencies in '$(VENV)' are satisfied."; \
	else \
		echo "[env] Installing missing dependencies from $(REQUIREMENTS) into '$(VENV)'..."; \
		$(PIP) install --upgrade pip && $(PIP) install -r "$(REQUIREMENTS)" || { \
			echo ""; \
			echo "[env] ERROR: Failed to install dependencies into '$(VENV)'."; \
			echo "      Check your internet connection or $(REQUIREMENTS), then retry 'make install'."; \
			echo ""; \
			exit 1; \
		}; \
	fi
	@touch "$(VENV_STAMP)"

install: $(VENV_STAMP)

install-force:
	@rm -f "$(VENV_STAMP)"
	@$(MAKE) $(VENV_STAMP)
	$(PIP) install --upgrade pip
	$(PIP) install --force-reinstall -r "$(REQUIREMENTS)"
	@touch "$(VENV_STAMP)"

# 1. Workspace Setup (Idempotent / Skips if Already Complete)
setup:
	@missing=0; \
	for f in $(REQUIRED_DATA); do \
		if [ ! -f "$$f" ]; then \
			echo "[setup] Missing: $$f"; \
			missing=1; \
		fi; \
	done; \
	if [ $$missing -eq 0 ]; then \
		echo "[setup] All 5 dataset archives are present. Skipping setup_workspace.sh."; \
	else \
		echo "[setup] Running setup_workspace.sh..."; \
		bash setup_workspace.sh; \
		still_missing=0; \
		for f in $(REQUIRED_DATA); do \
			if [ ! -f "$$f" ]; then \
				echo "[setup] ERROR: Still missing manual archive: $$f"; \
				still_missing=1; \
			fi; \
		done; \
		if [ $$still_missing -ne 0 ]; then \
			echo "[setup] Please complete the manual downloads listed above, then re-run 'make all'."; \
			exit 1; \
		fi; \
	fi

setup-force:
	bash setup_workspace.sh

# 2. Pre-Flight Service & Runtime Checks (Fail Fast with Actionable Commands)
check-java:
	@command -v java >/dev/null 2>&1 && echo "[check] Java (for Spark): OK" || { \
		echo ""; \
		echo "[check] ERROR: Java runtime not found (required by PySpark)."; \
		echo "Install OpenJDK 17 on Ubuntu/Debian with:"; \
		echo "  sudo apt update && sudo apt install -y openjdk-17-jdk"; \
		echo ""; \
		exit 1; \
	}

check-mongo: install
	@$(PYTHON) -c "from pymongo import MongoClient; c = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=3000); c.admin.command('ping'); c.close(); print('[check] MongoDB: OK')" \
		|| { \
			echo ""; \
			echo "[check] ERROR: MongoDB is not reachable on localhost:27017."; \
			echo "Start MongoDB in a terminal with:"; \
			echo "  sudo systemctl start mongod"; \
			echo "  sudo systemctl status mongod"; \
			echo ""; \
			exit 1; \
		}

check-kafka: install
	@$(PYTHON) -c "import socket; s = socket.create_connection(('localhost', 9092), timeout=3); s.close(); print('[check] Kafka: OK')" \
		|| { \
			echo ""; \
			echo "[check] ERROR: Kafka is not reachable on localhost:9092."; \
			echo "Open a SEPARATE terminal, run 'cd $(KAFKA_DIR)', then run:"; \
			echo ""; \
			echo "  # First two commands (required after a reboot if /tmp logs were cleared):"; \
			echo '  KAFKA_CLUSTER_ID="$$(bin/kafka-storage.sh random-uuid)"'; \
			echo '  bin/kafka-storage.sh format -t $$KAFKA_CLUSTER_ID -c config/server.properties --standalone'; \
			echo ""; \
			echo "  # Start Kafka broker (leave this terminal open):"; \
			echo '  bin/kafka-server-start.sh config/server.properties'; \
			echo ""; \
			exit 1; \
		}

check-services: check-java check-mongo check-kafka

# 3. End-to-End & Modular Benchmark Runs
all: install setup check-services bench-all

bench-all: install check-services
	PYTHONPATH=. $(PYTHON) run_benchmarks.py --datasets $(ALL_DATASETS) $(WAVELET_FLAG)

bench: install check-services
	PYTHONPATH=. $(PYTHON) run_benchmarks.py --datasets $(DATASET) $(WAVELET_FLAG)

# 4. Independent Component Execution
validate: install check-mongo
	PYTHONPATH=. $(PYTHON) -m src.ml_consumer.pytorch_validator \
		--dataset $(DATASET) \
		--max_records $(MAX_RECORDS) \
		--epochs $(EPOCHS) \
		--mongo_batch_size $(MONGO_BATCH_SIZE)

spark: install check-services
	PYTHONPATH=. $(SPARK_SUBMIT) --packages $(SPARK_KAFKA_PKG) src/processing/spark_streaming.py

simulate: install check-kafka
	PYTHONPATH=. $(PYTHON) src/stream_simulator.py --dataset $(DATASET) --pipeline $(PIPELINE)

status: install check-mongo
	@$(PYTHON) -c "\
from pymongo import MongoClient; \
import src.config as c; \
col = MongoClient(c.MONGO_URI)[c.MONGO_DB_NAME][c.MONGO_COLLECTION_NAME]; \
pipeline = [{'\$$group': {'_id': {'dataset': '\$$dataset', 'mode': '\$$pipeline_mode'}, 'count': {'\$$sum': 1}}}, {'\$$sort': {'_id.dataset': 1, '_id.mode': 1}}]; \
rows = list(col.aggregate(pipeline)); \
print('MongoDB Document Counts:' if rows else 'MongoDB collection is currently empty.'); \
[print(f\"  {r['_id'].get('dataset', 'unknown'):10s} | Pipeline {r['_id'].get('mode', '?')} : {r['count']:,}\") for r in rows]"

# 5. Code Formatting (Ruff)
format: install
	$(RUFF) format .

format-check: install
	$(RUFF) format --check --diff .

# 6. Reset & Clean Rerun (Preserves data/ and heart/ venv)
reset:
	@echo "[reset] Removing ./results and ./spark_checkpoints (keeping ./data and ./$(VENV) untouched)..."
	rm -rf ./results ./spark_checkpoints
	@PY="$(PYTHON)"; [ -x "$$PY" ] || PY="$(SYS_PYTHON)"; \
	echo "[reset] Dropping MongoDB collection (if MongoDB is running)..."; \
	$$PY -c "from pymongo import MongoClient; c = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=2000); c['ecg_pipeline']['processed_signals'].drop(); c.close(); print('[reset] MongoDB collection dropped.')" 2>/dev/null \
		|| echo "[reset] WARNING: MongoDB unreachable or pymongo not installed; skipped DB drop."; \
	echo "[reset] Resetting Kafka topic 'ecg_topic' (if Kafka is running)..."; \
	if [ -x "$(KAFKA_BIN)" ] && $$PY -c "import socket; socket.create_connection(('localhost', 9092), timeout=2).close()" 2>/dev/null; then \
		$(KAFKA_BIN) --delete --topic ecg_topic --bootstrap-server localhost:9092 >/dev/null 2>&1 || true; \
		sleep 3; \
		$(KAFKA_BIN) --create --topic ecg_topic --partitions 1 --replication-factor 1 --bootstrap-server localhost:9092 >/dev/null 2>&1 || true; \
		echo "[reset] Kafka topic recreated."; \
	else \
		echo "[reset] WARNING: Kafka unreachable or KAFKA_BIN missing; skipped topic reset."; \
	fi
	@echo "[reset] Complete."

rerun-all: reset bench-all

rerun: reset bench
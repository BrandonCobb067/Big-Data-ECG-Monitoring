# Big Data ECG Monitoring: Dual-Pipeline Streaming Benchmark

A modular big-data streaming architecture and benchmarking suite designed to evaluate **edge-side digital signal processing (DSP) and compression** for multi-source IoT electrocardiogram (ECG) ingestion.

This project compares a raw-ingestion baseline (**Pipeline A**) against an edge-compressed pipeline (**Pipeline B**) across five heterogeneous ECG datasets using **Apache Kafka**, **PySpark Structured Streaming**, **MongoDB**, and **PyTorch**.

## Optional Wavelet Comparison (Pipeline C)

Pipeline C implements a simplified four-level Haar discrete wavelet transform. It keeps the approximation coefficients and the largest detail coefficients per lead (25% total coefficient budget by default), encodes the sparse coefficient matrix as compressed binary data, and embeds it as Base64 in the JSON payload. Spark reconstructs the original number of samples before normalization. This gives a transmission-compression baseline; it is not expected to halve MongoDB storage because the reconstructed waveform is stored at its original sampling rate. The method is inspired by wavelet ECG compression research, not a reproduction of a particular paper.

Run `make bench DATASET="chapman mitbih" WAVELET=1` to compare all three pipelines. The runner replaces the existing local `results/`, streaming checkpoints, Kafka topic and benchmark MongoDB collection; back up any previous results and use an isolated benchmark environment. Waveform validation writes the regular A/B JSON and a separate A/C `_wavelet.json` file using shared A/B/C record IDs. Classification trains separately with the same seed and split where possible. The original A/B command remains unchanged.

Run `python -m unittest test_wavelet_processor` for codec tests.

## Architecture Overview

Both pipelines stream standardized 10-second ECG chunks from simulated IoT edge nodes through Kafka and Spark into MongoDB, where an offline validator measures signal fidelity and downstream machine learning utility.

* **Pipeline A (Raw Baseline):** Streams raw ECG waveforms directly to Kafka $\rightarrow$ PySpark (vectorized Z-score normalization) $\rightarrow$ MongoDB.
* **Pipeline B (Edge-Compressed):** Applies lightweight edge DSP (`src/edge/edge_processor.py`) prior to transmission:
  1. **Anti-Aliasing & Denoising:** 4th-order zero-phase SOS Butterworth bandpass filter ($0.5\text{ Hz}$ high-pass for baseline wander removal; low-pass below target Nyquist).
  2. **Temporal Decimation:** $2\times$ integer downsampling.
  3. **Quantization:** `float16` precision reduction with an automatic overflow guard.

```text
[ECG .zip Archives]
        │
        ▼
[Async Stream Simulator] ──(Pipeline A: Raw)──────────────┐
        │                                                 ▼
        └──(Pipeline B: SOS Filter + 2x Decimate + fp16)─▶ [Apache Kafka (ecg_topic)]
                                                                  │
                                                                  ▼
                                                     [PySpark Structured Streaming]
                                                      (Z-Score Normalization UDF)
                                                                  │
                                                                  ▼
                                                             [MongoDB]
                                                                  │
                                                                  ▼
                                                 [Offline Validator (PyTorch + DSP)]
                                                 (PRD, Pearson r, HR Error, 1D-CNN)
```

## Supported Datasets

| Dataset | Leads | Sample Rate | Type | Setup |
| :--- | :---: | :---: | :--- | :--- |
| **Chapman** | 12-lead | $500\text{ Hz}$ | Clinical Arrhythmia (Labeled, 9 classes) | Manual download |
| **PTB-XL** | 12-lead | $500\text{ Hz}$ | Clinical Diagnostic ECG | Automated via `setup_workspace.sh` |
| **MIT-BIH** | 1-lead (`MLII`) | $360\text{ Hz}$ | Clinical Arrhythmia | Automated via `setup_workspace.sh` |
| **PECO** | 1-lead | $360\text{ Hz}$ | Clinical PCG-ECG | Automated via `setup_workspace.sh` |
| **IEEE Transfer** | 1-lead | $250\text{ Hz}$ | Noisy Wearable Fall-Detection | Manual download |

## Prerequisites

Before running the pipeline on a fresh machine, ensure the following system tools and services are installed:

* **Python 3.10+** with `venv` and `pip` (`sudo apt install -y python3 python3-venv python3-pip`)
* **Java 17+** for PySpark (`sudo apt install -y openjdk-17-jdk`)
* **MongoDB** (`mongod` running on `localhost:27017`)
* **Apache Kafka** (KRaft mode running on `localhost:9092`; default `KAFKA_DIR=~/kafka_2.13-4.4.0`, overridable via `make ... KAFKA_DIR=/path/to/kafka`)
* **GNU Make** and `wget`

### Recommended MongoDB Configuration (Prevent OOM on 12-Lead Datasets)

To prevent Linux OOM kills when ingesting large 12-lead datasets (such as PTB-XL) on a single host, cap MongoDB's WiredTiger cache in `/etc/mongod.conf`:

```yaml
storage:
  dbPath: /var/lib/mongodb
  wiredTiger:
    engineConfig:
      cacheSizeGB: 2
```

Restart MongoDB after editing:

```bash
sudo systemctl restart mongod
sudo systemctl status mongod
```

## Quick Start (Zero-Config Environment & End-to-End Run)

This project runs inside a local Python virtual environment named **`heart/`** in the repository root. You do **not** need to create or manually activate `heart/` before running `make`—every target automatically creates `heart/` if missing, verifies dependencies against `requirements.txt`, and routes all Python and Spark subprocesses through `heart/bin/`.

1. **Clone the repository and enter the project root:**
   ```bash
   git clone https://github.com/BrandonCobb067/Big-Data-ECG-Monitoring.git
   cd Big-Data-ECG-Monitoring
   ```

2. **Start MongoDB and Kafka:**
   ```bash
   # Terminal 1: Start MongoDB
   sudo systemctl start mongod
   ```
   ```bash
   # Terminal 2: Start Kafka (leave this terminal open)
   cd ~/kafka_2.13-4.4.0

   # Run these two commands after a reboot if /tmp logs were cleared:
   KAFKA_CLUSTER_ID="$(bin/kafka-storage.sh random-uuid)"
   bin/kafka-storage.sh format -t $KAFKA_CLUSTER_ID -c config/server.properties --standalone

   # Start the broker:
   bin/kafka-server-start.sh config/server.properties
   ```
   *(If either service is down, `make` will fail fast and print these exact startup commands.)*

3. **Run the full pipeline in a third terminal in your project directory:**
   ```bash
   make all
   ```
   `make all` will automatically:
   1. Create `./heart` (if missing) and verify/install all packages from `requirements.txt`.
   2. Run `setup_workspace.sh` if any of the 5 dataset archives are missing (skipping it if all 5 are already present).
   3. Verify Java, MongoDB, and Kafka are reachable.
   4. Stream, process, benchmark, and validate all 5 datasets across Pipeline A and Pipeline B.

> **Manual Downloads:** `setup_workspace.sh` automatically downloads MIT-BIH, PTB-XL, and PECO. Chapman (`ECGData.zip`) and IEEE Transfer Learning (`DataFall.zip`) require manual downloads—if missing, `make all` will print the exact URLs and target paths and stop cleanly so you can drop them in and re-run `make all`.

> **Using an Existing or Custom Virtual Environment:**
> * If `./heart` already exists and is **not activated**, `make` automatically executes inside `./heart`, checks that all dependencies in `requirements.txt` are present (skipping `pip install` when satisfied), and proceeds with the pipeline.
> * To use a different venv name, pass `VENV=<name>` (e.g., `make all VENV=myenv`).
> * If you want to run Python scripts directly outside of `make`, activate the environment with `source heart/bin/activate`.

## Makefile Command Reference

| Command | Description |
| :--- | :--- |
| `make all` | End-to-end run: auto-create/verify `heart/`, download/verify datasets, check Java/MongoDB/Kafka, and benchmark + validate all 5 datasets. |
| `make install` | Create `./heart` (if missing) and verify/install `requirements.txt` dependencies. |
| `make install-force` | Force-reinstall all packages from `requirements.txt` into `./heart`. |
| `make setup` | Run `setup_workspace.sh` only if any required `.zip` archive is missing. |
| `make bench DATASET=mitbih` | Benchmark and validate a single dataset (or multiple: `make bench DATASET="mitbih peco"`). |
| `make bench-all` | Benchmark and validate all 5 datasets (skips `setup_workspace.sh`). |
| `make validate DATASET=chapman` | Run `pytorch_validator.py` standalone against existing MongoDB records (override `MAX_RECORDS`, `EPOCHS`, `MONGO_BATCH_SIZE`). |
| `make status` | Display MongoDB document counts grouped by dataset and pipeline mode. |
| `make format` | Format all Python files in place using Ruff (AST-preserving; never alters code logic). |
| `make format-check` | Preview Ruff formatting diffs across the codebase without modifying any files. |
| `make reset` | Wipe `./results`, `./spark_checkpoints`, MongoDB collection, and Kafka topic while preserving `data/` and `heart/`. |
| `make rerun-all` | Run `make reset` followed by `make bench-all`. |
| `make rerun DATASET=ptbxl` | Run `make reset` followed by `make bench DATASET=ptbxl`. |
| `make spark` / `make simulate` | Run Spark Structured Streaming or the Async Stream Simulator standalone for debugging. |

## Code Formatting & Style

This repository uses **[Ruff](https://docs.astral.sh/ruff/)** (`ruff format`) for deterministic, AST-preserving Python formatting alongside `.gitattributes` to enforce Unix (`LF`) line endings across platforms.

- **Preview formatting changes (dry run):**
  ```bash
  make format-check
  ```
- **Apply formatting in place:**
  ```bash
  make format
  ```

Both targets automatically verify `./heart` and install `ruff` from `requirements.txt` if needed. Because only `ruff format` is used (rather than `ruff check --fix`), formatting standardizes indentation, quotes, and line wrapping without altering AST logic or removing unused variables. Line endings are kept consistent (`LF`) across `.py`, `.sh`, `.md`, `.tsv`, `.java`, and `makefile` via `.gitattributes` and `ruff.toml`.
## Key Benchmark Results

Across **42,515** 10-second ECG chunks spanning all five datasets, Pipeline B reduced total network payload by **34.58%** ($12.38\text{ GB} \rightarrow 8.10\text{ GB}$) and cut total MongoDB storage by **50.08%** ($24.27\text{ GB} \rightarrow 12.12\text{ GB}$).

| Dataset | Chunks (A / B) | Bandwidth Saved | Storage Saved | Latency $\Delta$ | Baseline-Corrected PRD | Pearson $r$ | Mean HR Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chapman** (12-lead) | 10,646 / 10,646 | **39.38%** | **50.06%** | **-8.94%** | 14.54% | **0.9913** | 0.94 BPM |
| **MIT-BIH** (1-lead) | 8,192 / 8,186 | **43.68%** | **50.62%** | +17.65% | 15.52% | **0.9933** | 0.63 BPM |
| **PECO** (1-lead) | 1,502 / 1,502 | **57.98%** | **50.58%** | +20.60% | 23.68% | **0.9928** | 0.40 BPM |
| **PTB-XL** (12-lead) | 21,799 / 21,799 | **31.42%** | **50.06%** | +22.26% | 19.69% | **0.9969** | 0.23 BPM |
| **Transfer** (wearable) | 376 / 376 | **37.52%** | **50.84%** | +13.06% | 37.02% | **0.9219** | 14.67 BPM |

### Downstream ML Validation (Chapman 9-Class Arrhythmia 1D-CNN)

* **Pipeline A (Raw):** Accuracy = **78.2%** | Macro-F1 = **0.4343**
* **Pipeline B (Edge-Compressed):** Accuracy = **80.2%** (**+2.0%**) | Macro-F1 = **0.4543** (**+0.0200**)

Edge-side bandpass filtering acts as a denoising regularizer—improving downstream arrhythmia classification while cutting database storage in half.

## Project Structure

```text
Big-Data-ECG-Monitoring/
├── .gitattributes
├── .gitignore
├── makefile                        # Zero-config venv, health checks, orchestration, and clean resets
├── README.md
├── requirements.txt                # Top-level Python dependencies
├── ruff.toml
├── run_benchmarks.py               # Automated end-to-end A/B benchmark runner
├── setup_workspace.sh              # Idempotent directory scaffolding & dataset downloader
├── test_readers.py                 # Reader verification script
├── heart/                          # Auto-managed Python virtual environment (gitignored)
├── spark_checkpoints/              # Spark Structured Streaming checkpoints (gitignored)
├── data/
│   ├── chapman/
│   │   ├── cleaned/
│   │   └── raw/
│   │       ├── AttributesDictionary.xlsx
│   │       ├── ConditionNames.xlsx
│   │       ├── Diagnostics.xlsx
│   │       ├── ECGData.zip
│   │       └── RhythmNames.xlsx
│   ├── ieee_peco/
│   │   ├── cleaned/
│   │   └── raw/
│   │       └── peco-dataset.zip
│   ├── ieee_transfer_learning/
│   │   ├── cleaned/
│   │   └── raw/
│   │       └── DataFall.zip
│   ├── mitbih/
│   │   ├── cleaned/
│   │   └── raw/
│   │       └── mit-bih-dataset.zip
│   ├── ptbxl/
│   │   ├── cleaned/
│   │   └── raw/
│   │       └── ptb-xl-dataset.zip
│   └── ziptree.sh
├── results/
│   ├── benchmark_metrics.csv
│   ├── validation_chapman.json
│   ├── validation_mitbih.json
│   ├── validation_peco.json
│   ├── validation_ptbxl.json
│   └── validation_transfer.json
└── src/
    ├── config.py                   # MongoDB, Kafka, and edge compute configuration
    ├── metrics_collector.py        # Network, latency, and MongoDB storage logger
    ├── stream_simulator.py         # Async Kafka producer simulating IoT edge nodes
    ├── utils.py                    # Shared WFDB & zip archive utilities
    ├── database/
    │   └── mongo_writer.py         # Spark foreachBatch MongoDB sink
    ├── edge/
    │   └── edge_processor.py       # Pipeline B SOS Butterworth filter, decimation, & fp16 quantization
    ├── ml_consumer/
    │   └── pytorch_validator.py    # Bounded-memory DSP fidelity & PyTorch 1D-CNN validator
    ├── models/
    │   └── ecg_record.py           # Standardized 10-second ECGRecord data model
    ├── preprocessing/
    │   └── data_cleaner.py         # Data cleaning utilities
    ├── processing/
    │   └── spark_streaming.py      # PySpark Structured Streaming job
    └── readers/
        ├── base_reader.py
        ├── chapman_reader.py
        ├── mitbih_reader.py
        ├── peco_reader.py
        ├── ptbxl_reader.py
        └── transfer_reader.py

```

## Roadmap

* **PTB-XL Diagnostic Classification:** Map `ptbxl_database.csv` and `scp_statements.csv` to the 5 diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`) in `ptbxl_reader.py` to validate morphological pathology preservation alongside Chapman's rhythm classes.
* **GPU-Accelerated Full-Dataset Training:** Remove the `max_records=2000` cap using memory-mapped arrays (`np.memmap`), upgrade `ECGClassifier1DCNN` to a **1D ResNet**, and add stratified/patient-grouped hyperparameter tuning on CUDA.
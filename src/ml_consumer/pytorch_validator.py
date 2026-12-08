"""
Offline Information Preservation Validator (DSP Fidelity + PyTorch 1D-CNN).
Streams Pipeline A and Pipeline B records from MongoDB in bounded batches by record_id, measures waveform/clinical fidelity, and evaluates downstream classification degradation with minimal RAM overhead.
"""

import argparse
import gc
import json
import os
from typing import Dict, Iterator, List, Tuple

import numpy as np
from pymongo import MongoClient
from pymongo.collection import Collection
from scipy.signal import butter, filtfilt, find_peaks, resample
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import src.config as config


# 1. DSP & Clinical Feature Fidelity Metrics


def highpass_baseline_correct(sig: np.ndarray, fs: int, cutoff: float = 0.5) -> np.ndarray:
    """Removes baseline wander from Pipeline A so PRD isn't inflated by DC drift."""
    nyq = 0.5 * fs
    b, a = butter(4, cutoff / nyq, btype="high")
    return filtfilt(b, a, sig, axis=0).astype(np.float32)


def compute_prd(ref: np.ndarray, approx: np.ndarray) -> float:
    """Percent Root-mean-square Difference (biomedical ECG compression standard)."""
    denom = np.linalg.norm(ref)
    if denom == 0:
        return 0.0
    return float(100.0 * np.linalg.norm(ref - approx) / denom)


def compute_pearson(ref: np.ndarray, approx: np.ndarray) -> float:
    """Mean Pearson correlation across all leads."""
    corrs = []
    for lead in range(ref.shape[1]):
        r_lead = ref[:, lead]
        a_lead = approx[:, lead]
        if np.std(r_lead) > 1e-8 and np.std(a_lead) > 1e-8:
            corrs.append(np.corrcoef(r_lead, a_lead)[0, 1])
    return float(np.mean(corrs)) if corrs else 0.0


def estimate_hr_bpm(sig_1d: np.ndarray, fs: int) -> float:
    """Estimates heart rate (BPM) from a single lead using R-peak detection."""
    min_dist = max(1, int(0.35 * fs))
    threshold = np.mean(sig_1d) + 1.5 * np.std(sig_1d)
    peaks, _ = find_peaks(sig_1d, distance=min_dist, height=threshold)
    if len(peaks) < 2:
        return 0.0
    rr_intervals_sec = np.diff(peaks) / float(fs)
    return float(60.0 / np.mean(rr_intervals_sec))


# 2. Zero-Copy Dataset & Compact PyTorch 1D-CNN


class IndexedECGDataset(Dataset):
    """Zero-copy Dataset indexing directly into pre-allocated float32 NumPy arrays."""

    def __init__(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.X = X
        self.y = y
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        x_tensor = torch.from_numpy(self.X[real_idx])
        y_tensor = torch.tensor(self.y[real_idx], dtype=torch.long)
        return x_tensor, y_tensor


class ECGClassifier1DCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def evaluate_model(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets.extend(yb.numpy())
    acc = accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    return float(acc), float(macro_f1)


def run_pytorch_validation(
    X_a: np.ndarray,
    X_b: np.ndarray,
    labels: List[str],
    epochs: int = 15,
    batch_size: int = 32,
    comparison_pipeline: str = "B",
    seed: int | None = None,
) -> Dict:
    """
    Trains 1D-CNN on Pipeline A (train split) and evaluates on both
    Pipeline A (test split) and Pipeline B (same test record_ids).
    Input arrays expected shape: [N, leads, samples].
    """
    le = LabelEncoder()
    y = le.fit_transform(labels)
    num_classes = len(le.classes_)

    if num_classes < 2 or len(y) < 20:
        return {"skipped": True, "reason": "Insufficient classes or labeled samples."}

    indices = np.arange(len(y))
    try:
        train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=42, stratify=y)
    except ValueError:
        train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin_memory = device.type == "cuda"
    print(
        f"Training 1D-CNN on {device} ({len(train_idx)} train / {len(test_idx)} test samples, {num_classes} classes)..."
    )

    train_ds = IndexedECGDataset(X_a, y, train_idx)
    test_a_ds = IndexedECGDataset(X_a, y, test_idx)
    test_b_ds = IndexedECGDataset(X_b, y, test_idx)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_pin_memory
    )
    test_a_loader = DataLoader(
        test_a_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory
    )
    test_b_loader = DataLoader(
        test_b_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory
    )

    if seed is not None:
        torch.manual_seed(seed)
    model = ECGClassifier1DCNN(in_channels=X_a.shape[1], num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(1, epochs + 1):
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch {epoch}/{epochs} complete")

    acc_a, f1_a = evaluate_model(model, test_a_loader, device)
    acc_b, f1_b = evaluate_model(model, test_b_loader, device)

    return {
        "skipped": False,
        "device": str(device),
        "num_classes": num_classes,
        "test_samples": len(test_idx),
        "pipeline_a_accuracy": round(acc_a, 4),
        f"pipeline_{comparison_pipeline.lower()}_accuracy": round(acc_b, 4),
        "accuracy_delta": round(acc_a - acc_b, 4),
        "pipeline_a_macro_f1": round(f1_a, 4),
        f"pipeline_{comparison_pipeline.lower()}_macro_f1": round(f1_b, 4),
        "macro_f1_delta": round(f1_a - f1_b, 4),
    }


# 3. Bounded-Memory MongoDB Batch Streamer & Orchestrator


def get_shared_record_ids(
    col: Collection,
    dataset: str,
    max_records: int,
    comparison_pipeline: str = "B",
    match_all: bool = False,
) -> List[str]:
    """Fetches only record_id strings (no waveform payloads) to find paired A/B IDs."""
    id_proj = {"record_id": 1, "_id": 0}

    query_a = {"pipeline_mode": "A"}
    if dataset:
        query_a["dataset"] = dataset

    ids_a = [
        d["record_id"]
        for d in (
            col.find(query_a, id_proj).sort("record_id", 1)
            if match_all
            else col.find(query_a, id_proj)
        ).limit(max_records)
        if d.get("record_id")
    ]
    if not ids_a:
        return []

    shared = set(ids_a)
    for pipeline in ["B", "C"] if match_all else [comparison_pipeline]:
        query = {"pipeline_mode": pipeline, "record_id": {"$in": ids_a}}
        if dataset:
            query["dataset"] = dataset
        shared &= {d["record_id"] for d in col.find(query, id_proj) if d.get("record_id")}
    return sorted(shared)


def iter_paired_batches(
    col: Collection,
    dataset: str,
    shared_ids: List[str],
    mongo_batch_size: int = 50,
    comparison_pipeline: str = "B",
) -> Iterator[List[Tuple[Dict, Dict]]]:
    """Yields small batches of matched (doc_a, doc_b) pairs to keep peak RAM bounded."""
    projection = {
        "record_id": 1,
        "original_fs": 1,
        "label": 1,
        "normalized_data": 1,
        "_id": 0,
    }

    for start in range(0, len(shared_ids), mongo_batch_size):
        batch_ids = shared_ids[start : start + mongo_batch_size]

        query_a = {"pipeline_mode": "A", "record_id": {"$in": batch_ids}}
        query_b = {"pipeline_mode": comparison_pipeline, "record_id": {"$in": batch_ids}}
        if dataset:
            query_a["dataset"] = dataset
            query_b["dataset"] = dataset

        docs_a = {
            d["record_id"]: d
            for d in col.find(query_a, projection).batch_size(mongo_batch_size)
            if d.get("record_id") and d.get("normalized_data")
        }
        docs_b = {
            d["record_id"]: d
            for d in col.find(query_b, projection).batch_size(mongo_batch_size)
            if d.get("record_id") and d.get("normalized_data")
        }

        pairs = [(docs_a[rid], docs_b[rid]) for rid in batch_ids if rid in docs_a and rid in docs_b]
        yield pairs

        del docs_a, docs_b, pairs
        gc.collect()


def validate_dataset(
    dataset: str,
    max_records: int = 2000,
    epochs: int = 15,
    mongo_batch_size: int = 50,
    comparison_pipeline: str = "B",
    match_all: bool = False,
) -> Dict:
    client = MongoClient(config.MONGO_URI)
    try:
        col = client[config.MONGO_DB_NAME][config.MONGO_COLLECTION_NAME]
        shared_ids = get_shared_record_ids(
            col,
            dataset,
            max_records=max_records,
            comparison_pipeline=comparison_pipeline,
            match_all=match_all,
        )
        if not shared_ids:
            raise RuntimeError(
                f"No paired A/{comparison_pipeline} records found in MongoDB for dataset='{dataset}'. "
                "Verify that record_id is populated and MongoDB is not wiped between pipelines."
            )

        total_ids = len(shared_ids)
        print(
            f"Found {total_ids} paired A/{comparison_pipeline} records for '{dataset}'. Streaming in batches of {mongo_batch_size}..."
        )

        prd_raw_list, prd_hp_list, pearson_list, hr_err_list = [], [], [], []
        symmetric_prd, symmetric_pearson, raw_pearson = [], [], []
        ml_labels: List[str] = []
        target_shape = None
        X_a = None
        X_b = None
        ml_count = 0
        paired_count = 0

        for batch_pairs in iter_paired_batches(
            col,
            dataset,
            shared_ids,
            mongo_batch_size=mongo_batch_size,
            comparison_pipeline=comparison_pipeline,
        ):
            for doc_a, doc_b in batch_pairs:
                sig_a = np.nan_to_num(
                    np.asarray(doc_a["normalized_data"], dtype=np.float32), nan=0.0
                )
                sig_b = np.nan_to_num(
                    np.asarray(doc_b["normalized_data"], dtype=np.float32), nan=0.0
                )
                fs_a = int(doc_a.get("original_fs", 500))

                if sig_a.ndim == 1:
                    sig_a = sig_a[:, np.newaxis]
                if sig_b.ndim == 1:
                    sig_b = sig_b[:, np.newaxis]

                # Reconstruct Pipeline B back to Pipeline A's exact sample count
                sig_b_up = (
                    sig_b
                    if sig_b.shape[0] == sig_a.shape[0]
                    else resample(sig_b, sig_a.shape[0], axis=0).astype(np.float32)
                )

                # Baseline-corrected copy of A for fair comparison against B's 0.5 Hz highpass
                sig_a_hp = highpass_baseline_correct(sig_a, fs_a)

                prd_raw_list.append(compute_prd(sig_a, sig_b_up))
                prd_hp_list.append(compute_prd(sig_a_hp, sig_b_up))
                pearson_list.append(compute_pearson(sig_a_hp, sig_b_up))
                if match_all or comparison_pipeline == "C":
                    sig_b_hp = highpass_baseline_correct(sig_b_up, fs_a)
                    symmetric_prd.append(compute_prd(sig_a_hp, sig_b_hp))
                    symmetric_pearson.append(compute_pearson(sig_a_hp, sig_b_hp))
                    raw_pearson.append(compute_pearson(sig_a, sig_b_up))

                hr_a = estimate_hr_bpm(sig_a_hp[:, 0], fs_a)
                hr_b = estimate_hr_bpm(sig_b_up[:, 0], fs_a)
                if hr_a > 0 and hr_b > 0:
                    hr_err_list.append(abs(hr_a - hr_b))

                paired_count += 1

                # Pre-allocate float32 buffers on first labeled signal to avoid np.stack RAM doubling
                label = doc_a.get("label")
                if label is not None:
                    if target_shape is None:
                        target_shape = sig_a.shape
                        n_samples, n_leads = target_shape
                        X_a = np.empty((total_ids, n_leads, n_samples), dtype=np.float32)
                        X_b = np.empty((total_ids, n_leads, n_samples), dtype=np.float32)
                    if sig_a.shape == target_shape:
                        X_a[ml_count] = sig_a.T
                        X_b[ml_count] = sig_b_up.T
                        ml_labels.append(str(label))
                        ml_count += 1

            print(f"  Processed {paired_count}/{total_ids} pairs...")
    finally:
        client.close()

    if paired_count == 0:
        raise RuntimeError(
            f"No valid paired A/{comparison_pipeline} waveforms loaded for dataset='{dataset}'."
        )

    pytorch_results = (
        run_pytorch_validation(
            X_a[:ml_count],
            X_b[:ml_count],
            ml_labels,
            epochs=epochs,
            comparison_pipeline=comparison_pipeline,
            seed=42 if match_all else None,
        )
        if ml_count > 0 and X_a is not None and X_b is not None
        else {
            "skipped": True,
            "reason": "No ground-truth labels found in MongoDB documents.",
        }
    )

    report = {
        "dataset": dataset,
        "paired_records": paired_count,
        "comparison_pipeline": comparison_pipeline,
        "matched_all_pipelines": match_all,
        "signal_fidelity": {
            "mean_prd_vs_raw_pct": round(float(np.mean(prd_raw_list)), 3),
            "mean_prd_vs_baseline_corrected_pct": round(float(np.mean(prd_hp_list)), 3),
            "mean_pearson_r": round(float(np.mean(pearson_list)), 4),
            "mean_hr_error_bpm": round(float(np.mean(hr_err_list)), 3) if hr_err_list else None,
            "valid_hr_pairs": len(hr_err_list),
        },
        "pytorch_classification": pytorch_results,
    }

    if symmetric_prd:
        report["signal_fidelity"].update(
            {
                "mean_prd_both_baseline_corrected_pct": round(float(np.mean(symmetric_prd)), 3),
                "mean_pearson_both_baseline_corrected": round(float(np.mean(symmetric_pearson)), 4),
                "mean_pearson_vs_raw": round(float(np.mean(raw_pearson)), 4),
            }
        )

    os.makedirs("./results", exist_ok=True)
    suffix = "" if comparison_pipeline == "B" else "_wavelet"
    out_path = f"./results/validation_{dataset}{suffix}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Saved validation report to {out_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate ECG Information Preservation (Pipeline A vs B or C)"
    )
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name stored in MongoDB")
    parser.add_argument("--max_records", type=int, default=2000, help="Max paired records to load")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for PyTorch 1D-CNN")
    parser.add_argument(
        "--mongo_batch_size",
        type=int,
        default=50,
        help="Records per MongoDB fetch batch",
    )
    parser.add_argument("--comparison-pipeline", choices=["B", "C"], default="B")
    parser.add_argument("--match-all", action="store_true", help="Require common A/B/C record IDs")
    args = parser.parse_args()

    validate_dataset(
        args.dataset,
        max_records=args.max_records,
        epochs=args.epochs,
        mongo_batch_size=args.mongo_batch_size,
        comparison_pipeline=args.comparison_pipeline,
        match_all=args.match_all,
    )

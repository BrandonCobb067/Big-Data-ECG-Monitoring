"""Compare payload sizes and waveform fidelity without Kafka, Spark, or MongoDB."""

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, resample

from src import config
from src.edge.edge_processor import process_edge_chunk
from src.edge.wavelet_processor import compress_wavelet, reconstruct_wavelet


def synthetic_windows(fs, leads, count):
    """Deterministic ECG-like test signals, not patient recordings."""
    rng = np.random.default_rng(42)
    t = np.arange(10 * fs) / fs
    for index in range(count):
        beat_period = 60 / rng.uniform(55, 95)
        phase = (t / beat_period) % 1
        wave = sum(
            amplitude * np.exp(-(((phase - position) / width) ** 2))
            for amplitude, position, width in [
                (0.13, 0.15, 0.04),
                (-0.15, 0.31, 0.012),
                (1.0, 0.35, 0.018),
                (-0.23, 0.39, 0.014),
                (0.3, 0.60, 0.08),
            ]
        )
        samples = (
            np.column_stack(
                [
                    wave * (0.75 + 0.4 * rng.random())
                    + 0.12 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 2 * np.pi))
                    + rng.normal(0, 0.025, t.size)
                    for _ in range(leads)
                ]
            )
            * 1000
        )
        yield str(index), None, fs, samples


def dataset_windows(dataset, limit):
    # Use the project's original readers when the dataset archives are available.
    if dataset == "chapman":
        from src.readers.chapman_reader import ChapmanReader

        reader = ChapmanReader("data/chapman/raw/ECGData.zip")
    elif dataset == "mitbih":
        from src.readers.mitbih_reader import MitBihReader

        reader = MitBihReader("data/mitbih/raw/mit-bih-dataset.zip")
    else:
        raise ValueError(dataset)
    from itertools import islice

    for record in islice(reader.yield_chunks(), limit):
        yield (
            str(record.record_id),
            getattr(record, "label", None),
            record.sample_rate,
            record.samples,
        )


def normalize(samples):
    data = np.asarray(samples, dtype=np.float32)
    std = np.std(data, axis=0)
    return (data - np.mean(data, axis=0)) / np.where(std == 0, 1e-6, std)


def prd(ref, result):
    return (
        float(100 * np.linalg.norm(ref - result) / np.linalg.norm(ref))
        if np.linalg.norm(ref)
        else 0.0
    )


def pearson(ref, result):
    corrs = [
        np.corrcoef(ref[:, i], result[:, i])[0, 1]
        for i in range(ref.shape[1])
        if np.std(ref[:, i]) > 1e-8 and np.std(result[:, i]) > 1e-8
    ]
    return float(np.mean(corrs)) if corrs else 0.0


def hr(sig, fs):
    peaks, _ = find_peaks(
        sig, distance=max(1, int(0.35 * fs)), height=np.mean(sig) + 1.5 * np.std(sig)
    )
    return float(60 / (np.diff(peaks).mean() / fs)) if len(peaks) >= 2 else None


async def encode(mode, dataset, record_id, label, fs, samples):
    payload = {
        "record_id": record_id,
        "dataset": dataset,
        "label": label,
        "node_id": 0,
        "pipeline_mode": mode,
        "original_fs": int(fs),
        "data": None,
    }
    if mode == "A":
        payload["data"] = np.round(samples, 4).tolist()
        payload["transmitted_fs"] = int(fs)
    elif mode == "B":
        target = max(1, min(250, int(fs) // 2))
        processed = await process_edge_chunk(samples, int(fs), target)
        payload["data"] = np.round(np.asarray(processed, dtype=np.float64), 4).tolist()
        payload["transmitted_fs"] = round(fs / max(1, int(fs) // target))
    else:
        payload["wavelet_data"] = compress_wavelet(samples)
        payload["transmitted_fs"] = int(fs)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


async def benchmark(dataset, windows):
    # Ignore the artificial sleep: report local compute + JSON encoding/decoding only.
    config.COMPUTE_DELAY_SECONDS = 0
    stats = {
        mode: {
            "dataset": dataset,
            "pipeline": mode,
            "windows": 0,
            "payload_bytes": 0,
            "normalized_values": 0,
            "codec_ms": 0.0,
            "raw_prd": [],
            "corrected_prd": [],
            "pearson_raw": [],
            "pearson_corrected": [],
            "symmetric_prd": [],
            "symmetric_pearson": [],
            "hr_error": [],
        }
        for mode in "ABC"
    }
    for rid, label, fs, source in windows:
        source = np.asarray(source, dtype=np.float64)
        if source.ndim == 1:
            source = source[:, None]
        if not np.isfinite(source).all():
            continue
        reference = None
        for mode in "ABC":
            start = time.perf_counter()
            wire = await encode(mode, dataset, rid, label, fs, source)
            message = json.loads(wire)
            received = (
                reconstruct_wavelet(message["wavelet_data"]) if mode == "C" else message["data"]
            )
            normalized = normalize(received)
            row = stats[mode]
            row["codec_ms"] += (time.perf_counter() - start) * 1000
            row["windows"] += 1
            row["payload_bytes"] += len(wire)
            row["normalized_values"] += normalized.size
            if mode == "A":
                reference = normalized
                continue
            reconstructed = (
                normalized
                if normalized.shape[0] == reference.shape[0]
                else resample(normalized, reference.shape[0], axis=0).astype(np.float32)
            )
            b, a = butter(4, 0.5 / (0.5 * fs), btype="high")
            corrected = filtfilt(b, a, reference, axis=0).astype(np.float32)
            row["raw_prd"].append(prd(reference, reconstructed))
            row["corrected_prd"].append(prd(corrected, reconstructed))
            row["pearson_raw"].append(pearson(reference, reconstructed))
            row["pearson_corrected"].append(pearson(corrected, reconstructed))
            reconstructed_hp = filtfilt(b, a, reconstructed, axis=0).astype(np.float32)
            row["symmetric_prd"].append(prd(corrected, reconstructed_hp))
            row["symmetric_pearson"].append(pearson(corrected, reconstructed_hp))
            hr_a, hr_b = hr(corrected[:, 0], fs), hr(reconstructed[:, 0], fs)
            if hr_a is not None and hr_b is not None:
                row["hr_error"].append(abs(hr_a - hr_b))
    baseline = stats["A"]["payload_bytes"]
    if baseline == 0:
        raise RuntimeError("No finite ECG windows were processed")
    for row in stats.values():
        row["payload_reduction_pct"] = round(100 * (1 - row["payload_bytes"] / baseline), 2)
        row["codec_ms"] = round(row["codec_ms"], 2)
        row["valid_hr_pairs"] = len(row["hr_error"])
        for key in (
            "raw_prd",
            "corrected_prd",
            "pearson_raw",
            "pearson_corrected",
            "symmetric_prd",
            "symmetric_pearson",
            "hr_error",
        ):
            row[key] = round(float(np.mean(row[key])), 4) if row[key] else ""
    return list(stats.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["synthetic", "chapman", "mitbih"], default="synthetic"
    )
    parser.add_argument("--max-records", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("wavelet_local_metrics.csv"))
    args = parser.parse_args()
    if args.max_records < 1:
        parser.error("--max-records must be positive")
    if args.dataset == "synthetic":
        jobs = [
            ("synthetic_360hz_1lead", synthetic_windows(360, 1, args.max_records)),
            ("synthetic_500hz_12lead", synthetic_windows(500, 12, args.max_records)),
        ]
    else:
        jobs = [(args.dataset, dataset_windows(args.dataset, args.max_records))]
    results = []
    for name, windows in jobs:
        results.extend(asyncio.run(benchmark(name, windows)))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row)
    print(f"Wrote {args.output} (local payload/DSP test; no Kafka, Spark, MongoDB or CNN run)")


if __name__ == "__main__":
    main()

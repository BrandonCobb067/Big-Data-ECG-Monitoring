"""
Asynchronous orchestrator to simulate concurrent virtual edge nodes transmitting ECG data.
"""

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiokafka import AIOKafkaProducer

import src.config as config
from src.edge.edge_processor import process_edge_chunk
from src.edge.wavelet_processor import process_wavelet_chunk
from src.models.ecg_record import ECGRecord
from src.readers.base_reader import BaseReader

# Shared dictionary to track metrics across asynchronous coroutines
benchmarks = {
    "total_bytes": 0,
    "total_chunks": 0,
}


class NumpyEncoder(json.JSONEncoder):
    """Custom encoder to serialize NumPy arrays and float values to JSON."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float16, np.float32, np.float64)):
            return float(obj)
        return super().default(obj)


async def progress_reporter(
    dataset_name: str,
    pipeline_mode: str,
    start_time: float,
    done_event: asyncio.Event,
):
    """Prints a live progress counter to stderr every 0.5 seconds."""
    while not done_event.is_set():
        elapsed = max(0.001, time.perf_counter() - start_time)
        chunks = benchmarks["total_chunks"]
        mb = benchmarks["total_bytes"] / (1024 * 1024)
        rate = chunks / elapsed
        print(
            f"\r[{dataset_name.upper()} | Pipeline {pipeline_mode}] "
            f"Sent: {chunks:,} chunks | {mb:,.1f} MB | {rate:,.1f} chunks/s | Elapsed: {elapsed:.1f}s",
            end="",
            file=sys.stderr,
            flush=True,
        )
        try:
            await asyncio.wait_for(done_event.wait(), timeout=0.5)
        except asyncio.TimeoutError:
            pass

    elapsed = max(0.001, time.perf_counter() - start_time)
    chunks = benchmarks["total_chunks"]
    mb = benchmarks["total_bytes"] / (1024 * 1024)
    rate = chunks / elapsed
    print(
        f"\r[{dataset_name.upper()} | Pipeline {pipeline_mode}] "
        f"Sent: {chunks:,} chunks | {mb:,.1f} MB | {rate:,.1f} chunks/s | Elapsed: {elapsed:.1f}s",
        file=sys.stderr,
        flush=True,
    )


async def virtual_edge_node(
    node_id: int,
    queue: asyncio.Queue,
    pipeline_mode: str,
    dataset_name: str,
    producer: AIOKafkaProducer,
    stop_event: threading.Event,
):
    """
    Simulates a single concurrent IoT device processing and transmitting data via Kafka.
    """
    try:
        while not stop_event.is_set():
            try:
                ecg_record: ECGRecord = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            if ecg_record is None:
                queue.task_done()
                break

            # Guarantee 2D shape [samples, leads] in float64 to avoid float32 JSON precision bloat
            samples_arr = np.asarray(ecg_record.samples, dtype=np.float64)
            if samples_arr.ndim == 1:
                samples_arr = samples_arr[:, np.newaxis]

            payload = {
                "record_id": str(ecg_record.record_id),
                "dataset": dataset_name,
                "label": getattr(ecg_record, "label", None),
                "node_id": node_id,
                "pipeline_mode": pipeline_mode,
                "original_fs": int(ecg_record.sample_rate),
                "data": None,
            }

            if pipeline_mode == "A":
                # Pipeline A: Transmit raw arrays immediately (rounded to 4 decimals for clean JSON)
                payload["data"] = np.round(samples_arr, 4)
                payload["transmitted_fs"] = int(ecg_record.sample_rate)

            elif pipeline_mode == "B":
                # Pipeline B: Route through edge_processor.py downsampling and delay
                target_fs = max(1, min(250, int(ecg_record.sample_rate) // 2))
                decimation_factor = max(1, int(ecg_record.sample_rate) // target_fs)
                actual_fs = int(round(ecg_record.sample_rate / decimation_factor))

                processed_samples = await process_edge_chunk(
                    ecg_samples=samples_arr,
                    original_fs=int(ecg_record.sample_rate),
                    target_fs=target_fs,
                )
                payload["data"] = np.round(np.asarray(processed_samples, dtype=np.float64), 4)
                payload["transmitted_fs"] = actual_fs

            elif pipeline_mode == "C":
                payload["wavelet_data"] = await process_wavelet_chunk(samples_arr)
                payload["transmitted_fs"] = int(ecg_record.sample_rate)

            # Compact JSON encoding keeps 12-lead chunks well under Kafka's 1 MB limit
            serialized_data = json.dumps(payload, cls=NumpyEncoder, separators=(",", ":"))
            encoded_data = serialized_data.encode("utf-8")

            await producer.send_and_wait("ecg_topic", encoded_data)

            benchmarks["total_bytes"] += len(encoded_data)
            benchmarks["total_chunks"] += 1

            queue.task_done()

    except Exception as e:
        print(
            f"\nNode {node_id} error (aborting stream): {e}",
            file=sys.stderr,
            flush=True,
        )
        stop_event.set()


def blocking_reader_bridge(
    reader_instance: BaseReader,
    queue: asyncio.Queue,
    loop: asyncio.AbstractEventLoop,
    stop_event: threading.Event,
):
    """
    Runs in a background thread to prevent zip-file I/O from blocking the async event loop.
    """
    try:
        for chunk in reader_instance.yield_chunks():
            if stop_event.is_set():
                break
            while not stop_event.is_set():
                future = asyncio.run_coroutine_threadsafe(
                    asyncio.wait_for(queue.put(chunk), timeout=1.0),
                    loop,
                )
                try:
                    future.result()
                    break
                except asyncio.TimeoutError:
                    continue
    except Exception as e:
        print(f"\nCRITICAL READER ERROR: {e}", file=sys.stderr, flush=True)
        stop_event.set()
    finally:
        # Send termination sentinels unless aborting due to an error
        for _ in range(config.SIMULATED_DEVICES_COUNT):
            if stop_event.is_set():
                break
            try:
                asyncio.run_coroutine_threadsafe(
                    asyncio.wait_for(queue.put(None), timeout=1.0),
                    loop,
                ).result()
            except Exception:
                break


async def main(reader_instance, pipeline_mode: str, dataset_name: str):
    """
    The main asyncio engine bridging readers to the Spark cluster via Kafka.
    """
    benchmarks["total_bytes"] = 0
    benchmarks["total_chunks"] = 0

    queue = asyncio.Queue(maxsize=config.SIMULATED_DEVICES_COUNT * 2)
    loop = asyncio.get_running_loop()
    stop_event = threading.Event()
    done_event = asyncio.Event()

    producer = AIOKafkaProducer(bootstrap_servers="localhost:9092")
    await producer.start()

    executor = ThreadPoolExecutor(max_workers=1)
    loop.run_in_executor(executor, blocking_reader_bridge, reader_instance, queue, loop, stop_event)

    start_time = time.perf_counter()
    progress_task = asyncio.create_task(
        progress_reporter(dataset_name, pipeline_mode, start_time, done_event)
    )

    tasks = [
        asyncio.create_task(
            virtual_edge_node(i, queue, pipeline_mode, dataset_name, producer, stop_event)
        )
        for i in range(config.SIMULATED_DEVICES_COUNT)
    ]

    await asyncio.gather(*tasks)
    stop_event.set()
    executor.shutdown(wait=True)

    await producer.stop()

    done_event.set()
    await progress_task

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    print(
        f"BENCHMARK_RESULT|{dataset_name}|{pipeline_mode}|"
        f"{benchmarks['total_chunks']}|{benchmarks['total_bytes']}|{elapsed_time:.2f}"
    )


if __name__ == "__main__":
    import argparse
    from src.readers.chapman_reader import ChapmanReader
    from src.readers.mitbih_reader import MitBihReader
    from src.readers.peco_reader import PecoReader
    from src.readers.ptbxl_reader import PTBXLReader
    from src.readers.transfer_reader import TransferReader

    parser = argparse.ArgumentParser(description="ECG Stream Simulator Orchestrator")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["chapman", "mitbih", "peco", "transfer", "ptbxl"],
        help="Select the dataset reader to instantiate.",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        required=True,
        choices=["A", "B", "C"],
        help="Select Pipeline A (Raw), B (Edge-Assisted), or C (Wavelet).",
    )

    args = parser.parse_args()

    reader_map = {
        "chapman": ChapmanReader,
        "mitbih": MitBihReader,
        "peco": PecoReader,
        "transfer": TransferReader,
        "ptbxl": PTBXLReader,
    }

    path_map = {
        "chapman": "data/chapman/raw/ECGData.zip",
        "mitbih": "data/mitbih/raw/mit-bih-dataset.zip",
        "peco": "data/ieee_peco/raw/peco-dataset.zip",
        "transfer": "data/ieee_transfer_learning/raw/DataFall.zip",
        "ptbxl": "data/ptbxl/raw/ptb-xl-dataset.zip",
    }

    reader_instance = reader_map[args.dataset](path_map[args.dataset])

    print(
        f"Starting Stream Simulator | Dataset: {args.dataset.upper()} | Pipeline: {args.pipeline}",
        file=sys.stderr,
        flush=True,
    )
    asyncio.run(main(reader_instance, pipeline_mode=args.pipeline, dataset_name=args.dataset))

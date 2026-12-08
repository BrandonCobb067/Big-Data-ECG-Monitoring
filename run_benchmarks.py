import argparse
import os
import re
import shutil
import subprocess
import time
from pymongo import MongoClient

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "ecg_pipeline"
COLLECTION_NAME = "processed_signals"
DATASETS = ["chapman", "mitbih", "peco", "transfer", "ptbxl"]
PIPELINES = ["A", "B"]

# Map to Kafka extraction path
KAFKA_BIN = os.path.expanduser("~/kafka_2.13-4.4.0/bin/kafka-topics.sh")


def wipe_mongo():
    print("Wiping MongoDB collection for new dataset...")
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    db[COLLECTION_NAME].drop()
    client.close()


def wipe_streaming_state():
    print("Wiping Spark checkpoints...")
    checkpoint_dir = "./spark_checkpoints"
    if os.path.exists(checkpoint_dir):
        shutil.rmtree(checkpoint_dir)

    print("Wiping Kafka topic...")
    subprocess.run(
        [
            KAFKA_BIN,
            "--delete",
            "--topic",
            "ecg_topic",
            "--bootstrap-server",
            "localhost:9092",
        ],
        capture_output=True,
    )

    print("Waiting for Kafka deletion to resolve...")
    time.sleep(5)

    print("Pre-creating fresh Kafka topic...")
    subprocess.run(
        [
            KAFKA_BIN,
            "--create",
            "--topic",
            "ecg_topic",
            "--partitions",
            "1",
            "--replication-factor",
            "1",
            "--bootstrap-server",
            "localhost:9092",
        ],
        capture_output=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
        help="Space-separated list of datasets to benchmark.",
    )
    parser.add_argument("--include-wavelet", action="store_true", help="Also benchmark Pipeline C")
    args = parser.parse_args()
    print("=" * 80)
    print("STARTING ECG PIPELINE AUTOMATED BENCHMARK SUITE (KAFKA EDITION)")
    print("=" * 80)

    results_dir = "./results"
    if os.path.exists(results_dir):
        print(f"Wiping existing {results_dir} directory for a fresh run...")
        shutil.rmtree(results_dir)
    os.makedirs(results_dir, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()

    for dataset in args.datasets:
        # Wipe MongoDB once per dataset so Pipeline A and Pipeline B coexist for validation
        wipe_mongo()

        for pipeline in PIPELINES + ["C"] if args.include_wavelet else PIPELINES:
            print(f"\n{'-' * 80}")
            print(f"Testing Dataset: {dataset.upper()} | Pipeline: {pipeline}")
            print(f"{'-' * 80}")

            wipe_streaming_state()

            print("Starting Spark Structured Streaming background job...")
            spark_cmd = [
                "spark-submit",
                "--packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0",
                "src/processing/spark_streaming.py",
            ]
            spark_process = subprocess.Popen(spark_cmd, env=env)

            time.sleep(15)

            print("Spinning up Async Stream Simulator...")
            simulator_cmd = [
                "python",
                "src/stream_simulator.py",
                "--dataset",
                dataset,
                "--pipeline",
                pipeline,
            ]
            # Capture only stdout so the live progress bar and errors stream to the terminal via stderr
            sim_result = subprocess.run(simulator_cmd, stdout=subprocess.PIPE, text=True, env=env)

            match = re.search(r"(BENCHMARK_RESULT\|.*)", sim_result.stdout)
            benchmark_data = None
            expected_chunks = 0
            if match:
                benchmark_data = match.group(1)
                expected_chunks = int(benchmark_data.split("|")[3])
                print(f"Simulator complete. Emitted Metrics: {benchmark_data}")
            else:
                print("ERROR: Simulator did not output BENCHMARK_RESULT.")

            # KAFKA DRAIN LOGIC (WAIT FOR EXACT CHUNK COUNT)
            print(f"\nWaiting for Spark to drain Kafka buffer ({expected_chunks} expected)...")
            client = MongoClient(MONGO_URI)
            db = client[DB_NAME]

            previous_count = -1
            stalled_checks = 0
            query_filter = {"dataset": dataset, "pipeline_mode": pipeline}

            while True:
                if spark_process.poll() is not None:
                    print("\nERROR: Spark process died unexpectedly.")
                    break

                time.sleep(5)
                current_count = db[COLLECTION_NAME].count_documents(query_filter)
                print(
                    f" -> MongoDB Records Stored ({dataset.upper()} - {pipeline}): {current_count}/{expected_chunks}"
                )

                if expected_chunks > 0 and current_count >= expected_chunks:
                    break

                # Safety net: abort only if zero progress for 120 seconds (24 * 5s)
                if current_count == previous_count:
                    stalled_checks += 1
                    if stalled_checks >= 24:
                        print("\nWARNING: Drain stalled for 120s. Proceeding.")
                        break
                else:
                    stalled_checks = 0

                previous_count = current_count

            client.close()
            print("Spark processing complete!")

            # Collect storage metrics AFTER all chunks are persisted in MongoDB
            if benchmark_data:
                subprocess.run(
                    [
                        "python",
                        "src/metrics_collector.py",
                        "--benchmark_data",
                        benchmark_data,
                    ],
                    env=env,
                )

            print("Shutting down Spark process...")
            spark_process.terminate()
            try:
                spark_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                spark_process.kill()

        # Compare against the same raw windows; with C enabled, require shared A/B/C IDs.
        print(f"\nRunning Information Preservation Validator for {dataset.upper()}...")
        for comparison in ["B", "C"] if args.include_wavelet else ["B"]:
            validator_cmd = [
                "python",
                "src/ml_consumer/pytorch_validator.py",
                "--dataset",
                dataset,
            ]
            if args.include_wavelet:
                validator_cmd.extend(["--comparison-pipeline", comparison, "--match-all"])
            subprocess.run(validator_cmd, env=env, check=args.include_wavelet)

    print("\n" + "=" * 80)
    print("BENCHMARKING COMPLETE.")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
Central big-data compute layer for PySpark Structured Streaming.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, pandas_udf, when
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    StringType,
    ArrayType,
    FloatType,
)
import pandas as pd
import numpy as np

from src.database.mongo_writer import spark_mongo_sink
from src.edge.wavelet_processor import reconstruct_wavelet

# Defines the schema matching the JSON payload sent from stream_simulator.py
payload_schema = StructType(
    [
        StructField("record_id", StringType(), True),
        StructField("dataset", StringType(), True),
        StructField("label", StringType(), True),
        StructField("node_id", IntegerType(), True),
        StructField("pipeline_mode", StringType(), True),
        StructField("original_fs", IntegerType(), True),
        StructField("transmitted_fs", IntegerType(), True),
        StructField("data", ArrayType(ArrayType(FloatType())), True),
        StructField("wavelet_data", StringType(), True),
    ]
)


@pandas_udf(ArrayType(ArrayType(FloatType())))
def decode_wavelet_udf(payload_series: pd.Series) -> pd.Series:
    """Reconstruct Pipeline C ECG data before normalization."""
    return payload_series.apply(
        lambda payload: (
            reconstruct_wavelet(payload).tolist() if isinstance(payload, str) and payload else None
        )
    )


@pandas_udf(ArrayType(ArrayType(FloatType())))
def z_score_normalize_udf(data_series: pd.Series) -> pd.Series:
    """
    Vectorized Pandas UDF to execute Z-score normalization across Spark worker nodes.
    """

    def normalize_array(matrix):
        if matrix is None or len(matrix) == 0:
            return None

        # Handle both NumPy object arrays and nested Python lists safely
        raw = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        arr = np.asarray(raw, dtype=np.float32)
        if arr.size == 0:
            return None

        # Calculate mean and standard deviation along the time axis
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)

        # Prevent division by zero
        std = np.where(std == 0, 1e-6, std)
        normalized = (arr - mean) / std
        return normalized.tolist()

    return data_series.apply(normalize_array)


def start_streaming_job():
    """
    Initializes the PySpark Structured Streaming context and processes incoming Kafka traffic.
    """
    spark = (
        SparkSession.builder.appName("ECG_Distributed_Processor")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .getOrCreate()
    )

    # Suppress excessive logging
    spark.sparkContext.setLogLevel("WARN")

    # 1. Read from Kafka from earliest offset so startup lag never drops messages
    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "ecg_topic")
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", 400)
        .load()
    )

    # 2. Kafka values arrive as binary. Cast to string before parsing JSON.
    parsed_stream = (
        raw_stream.selectExpr("CAST(value AS STRING)")
        .select(from_json(col("value"), payload_schema).alias("parsed"))
        .select("parsed.*")
    )

    # 3. Execute parallelized statistical transformations and drop raw duplicate array
    decoded_stream = parsed_stream.withColumn(
        "data",
        when(col("pipeline_mode") == "C", decode_wavelet_udf(col("wavelet_data"))).otherwise(
            col("data")
        ),
    ).drop("wavelet_data")
    processed_stream = decoded_stream.withColumn(
        "normalized_data", z_score_normalize_udf(col("data"))
    ).drop("data")

    # 4. Route processed data to the MongoDB storage layer
    query = (
        processed_stream.writeStream.foreachBatch(spark_mongo_sink)
        .outputMode("append")
        .option("checkpointLocation", "./spark_checkpoints")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    start_streaming_job()

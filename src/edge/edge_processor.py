import asyncio
import numpy as np
from scipy.signal import butter, sosfiltfilt
import src.config as config


def apply_butterworth_filter(
    data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 4
) -> np.ndarray:
    """
    Applies a numerically stable SOS Butterworth bandpass filter to remove baseline wander and high-frequency noise prior to downsampling to prevent aliasing.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = min(highcut / nyquist, 0.99)

    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=0)


async def process_edge_chunk(
    ecg_samples: np.ndarray, original_fs: int, target_fs: int, lowcut: float = 0.5
) -> np.ndarray:
    """
    Executes the Pipeline B edge compute simulation on a 10-second chunk of ECG data.
    """
    # 1. Simulate Edge Compute Delay
    await asyncio.sleep(config.COMPUTE_DELAY_SECONDS)

    # 2. Anti-Aliasing (Bandpass Filter)
    highcut = (target_fs / 2.0) - 1.0
    filtered_data = apply_butterworth_filter(ecg_samples, lowcut, highcut, original_fs)

    # 3. Decimation (Subsampling)
    decimation_factor = int(original_fs // target_fs)
    downsampled_data = filtered_data[::decimation_factor]

    # 4. Quantization (Precision Reduction to float16 with overflow guard)
    max_abs = float(np.nanmax(np.abs(downsampled_data))) if downsampled_data.size else 0.0
    if max_abs > 30000.0:
        downsampled_data = downsampled_data * (1000.0 / max_abs)

    quantized_payload = downsampled_data.astype(np.float16)
    return quantized_payload

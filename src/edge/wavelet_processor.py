"""Pipeline C: Haar wavelet compression and reconstruction."""

import asyncio
import base64
import struct
import zlib

import numpy as np

from src.config import COMPUTE_DELAY_SECONDS

LEVELS = 4
KEEP_RATIO = 0.25
_HEADER = struct.Struct("<IHB")


def compress_wavelet(samples: np.ndarray, keep_ratio: float = KEEP_RATIO) -> str:
    """Retain approximation coefficients and the largest detail coefficients per lead."""
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected a nonempty finite ECG sample matrix")
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be between 0 and 1")

    samples_count, leads = data.shape
    block = 2**LEVELS
    padded_count = ((samples_count + block - 1) // block) * block
    if samples_count > 100000 or leads > 64:
        raise ValueError("ECG window exceeds supported dimensions")
    coeffs = np.pad(data, ((0, padded_count - samples_count), (0, 0)), mode="edge")
    width = padded_count
    root_two = np.sqrt(2.0)
    for _ in range(LEVELS):
        even = coeffs[:width:2].copy()
        odd = coeffs[1:width:2].copy()
        half = width // 2
        coeffs[:half] = (even + odd) / root_two
        coeffs[half:width] = (even - odd) / root_two
        width = half

    # Keep all approximation coefficients. Use a fixed total coefficient budget per lead.
    details = coeffs[width:]
    keep = max(0, min(len(details), int(np.ceil(padded_count * keep_ratio)) - width))
    if keep == 0:
        details[:] = 0
    elif keep < len(details):
        for lead in range(leads):
            indices = np.argpartition(np.abs(details[:, lead]), -keep)[-keep:]
            retained = np.zeros(len(details), dtype=np.float32)
            retained[indices] = details[indices, lead]
            details[:, lead] = retained

    # DEFLATE encodes the zero runs instead of sending a dense array of JSON zeros.
    header = _HEADER.pack(samples_count, leads, LEVELS)
    payload = zlib.compress(coeffs.astype("<f4", copy=False).tobytes())
    return base64.b64encode(header + payload).decode("ascii")


def reconstruct_wavelet(payload: str) -> np.ndarray:
    """Decode the coefficient matrix and perform the inverse Haar transform."""
    encoded = base64.b64decode(payload, validate=True)
    if len(encoded) <= _HEADER.size:
        raise ValueError("Invalid wavelet payload")
    samples_count, leads, levels = _HEADER.unpack_from(encoded)
    if not 0 < samples_count <= 100000 or not 0 < leads <= 64 or levels != LEVELS:
        raise ValueError("Invalid wavelet dimensions")
    block = 2**levels
    padded_count = ((samples_count + block - 1) // block) * block
    expected_bytes = padded_count * leads * 4
    decoder = zlib.decompressobj()
    raw = decoder.decompress(encoded[_HEADER.size :], expected_bytes + 1)
    if len(raw) != expected_bytes or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid wavelet coefficient length")
    coeffs = np.frombuffer(raw, dtype="<f4").reshape(padded_count, leads).copy()
    if not np.isfinite(coeffs).all():
        raise ValueError("Nonfinite wavelet coefficients")

    width = padded_count // block
    root_two = np.sqrt(2.0)
    for _ in range(levels):
        approx = coeffs[:width].copy()
        detail = coeffs[width : width * 2].copy()
        coeffs[: width * 2 : 2] = (approx + detail) / root_two
        coeffs[1 : width * 2 : 2] = (approx - detail) / root_two
        width *= 2
    return coeffs[:samples_count]


async def process_wavelet_chunk(samples: np.ndarray) -> str:
    """Apply the same simulated compute delay used by Pipeline B."""
    await asyncio.sleep(COMPUTE_DELAY_SECONDS)
    return compress_wavelet(samples)

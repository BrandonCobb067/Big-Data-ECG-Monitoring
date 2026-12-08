import unittest

import numpy as np

from src.edge.wavelet_processor import compress_wavelet, reconstruct_wavelet


class WaveletProcessorTest(unittest.TestCase):
    def test_round_trip_full_coefficients(self):
        rng = np.random.default_rng(42)
        for shape in [(3600, 1), (5000, 12), (2501, 1), (1, 1)]:
            data = rng.normal(size=shape).astype(np.float32)
            result = reconstruct_wavelet(compress_wavelet(data, keep_ratio=1.0))
            self.assertEqual(result.shape, data.shape)
            np.testing.assert_allclose(result, data, atol=2e-6, rtol=2e-6)

    def test_compressed_payload_and_finite_reconstruction(self):
        time = np.arange(5000) / 500
        data = np.column_stack([np.sin(2 * np.pi * time + i) for i in range(12)])
        full = compress_wavelet(data, keep_ratio=1.0)
        compressed = compress_wavelet(data)
        result = reconstruct_wavelet(compressed)
        self.assertLess(len(compressed), len(full))
        self.assertEqual(result.shape, data.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(np.corrcoef(data[:, 0], result[:, 0])[0, 1], 0.99)

    def test_single_lead_vector(self):
        self.assertEqual(reconstruct_wavelet(compress_wavelet(np.arange(17))).shape, (17, 1))

    def test_invalid_samples(self):
        for data in [np.empty((0, 1)), np.array([np.nan]), np.array([np.inf])]:
            with self.assertRaises(ValueError):
                compress_wavelet(data)
        with self.assertRaises(ValueError):
            compress_wavelet(np.arange(17), keep_ratio=0)

    def test_invalid_payload(self):
        with self.assertRaises(ValueError):
            reconstruct_wavelet("AAAA")

    def test_spark_decoder_accepts_missing_wavelet_fields(self):
        import pandas as pd

        from src.processing.spark_streaming import decode_wavelet_udf

        payload = compress_wavelet(np.arange(17))
        mixed_payloads = pd.Series([None, np.nan, pd.NA, "", payload], dtype=object)
        decoded = decode_wavelet_udf.func(mixed_payloads)

        self.assertTrue(decoded.iloc[:4].isna().all())
        np.testing.assert_array_equal(decoded.iloc[4], reconstruct_wavelet(payload))


if __name__ == "__main__":
    unittest.main()

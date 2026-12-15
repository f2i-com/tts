"""Compatibility checks for shared pulse model packing."""

import struct
import unittest

import numpy as np

import pack_tract as pack


class PackTract(unittest.TestCase):
    def test_second_refiner_preserves_both_preceding_models(self):
        v6 = bytearray(np.random.default_rng(6).bytes(pack.V6_SIZE))
        struct.pack_into("<4sIBBH", v6, 0, b"TTSO", 6, 2, 8, 160)
        struct.pack_into("<f", v6, pack.BASE_SIZE, 0.38)
        v5 = v6[: pack.V5_SIZE]
        struct.pack_into("<I", v5, 4, 5)
        base = v5[: pack.BASE_SIZE]
        struct.pack_into("<I", base, 4, 4)
        for mix in (0, 0.25, 1):
            struct.pack_into("<f", v6, pack.V5_SIZE, mix)
            self.assertEqual(pack.extract_v5(v6), v5)
            self.assertEqual(pack.extract_base(v6), base)
            self.assertEqual(pack.extract_base(pack.extract_v5(v6)), base)
        with self.assertRaises(ValueError):
            pack.extract_v5(v5)
        for extract in (pack.extract_v5, pack.extract_base):
            for bad in (v6[:-1], v6 + b"x", b"BAD!" + v6[4:]):
                with self.assertRaises(ValueError):
                    extract(bad)
            for offset in (pack.BASE_SIZE, pack.V5_SIZE):
                for mix in (float("nan"), float("inf"), -0.1, 1.1):
                    bad = v6.copy()
                    struct.pack_into("<f", bad, offset, mix)
                    with self.assertRaises(ValueError):
                        extract(bad)

    def test_refiner_base_extraction_preserves_all_quantized_bytes(self):
        base = bytearray(np.random.default_rng(5).bytes(pack.BASE_SIZE))
        struct.pack_into("<4sIBBH", base, 0, b"TTSO", 4, 2, 8, 160)
        data = base + bytearray(pack.V5_SIZE - pack.BASE_SIZE)
        struct.pack_into("<I", data, 4, 5)
        for mix in (0, 0.38, 1):
            struct.pack_into("<f", data, pack.BASE_SIZE, mix)
            self.assertEqual(pack.extract_base(data), base)
        for bad in (base, data[:-1], data + b"x", b"BAD!" + data[4:]):
            with self.assertRaises(ValueError):
                pack.extract_base(bad)
        for mix in (float("nan"), float("inf"), -0.1, 1.1):
            struct.pack_into("<f", data, pack.BASE_SIZE, mix)
            with self.assertRaises(ValueError):
                pack.extract_base(data)

    def test_signed_limit_codes_match_runtime_layout(self):
        groups = bytes.fromhex("c0 07 fe 81 3f f0")
        q = np.frombuffer(pack.unpack_matrix(groups), "i1")
        np.testing.assert_array_equal(q, [0, 31, -32, -1, 1, -2, 3, -4])
        data, scales = pack.pack_matrix(q.reshape(1, 8), np.array([0.5]))
        self.assertEqual(data, groups)
        self.assertEqual(scales.tolist(), [0.5])

    def test_best_scale_per_row(self):
        rng = np.random.default_rng(31)
        rows = rng.integers(-127, 128, (12, 216), dtype=np.int8)
        rows[0] = 0
        for row in rows:
            codes, factor = pack.fit_row(row)
            self.assertGreater(factor, 0)
            self.assertTrue(np.all((codes >= -32) & (codes <= 31)))
            # Compare against a dense brute-force sweep over the same codes.
            grid = np.linspace(0.001, 6, 1200)[:, None]
            recon = np.rint(row / grid).clip(-32, 31) * grid
            grid_loss = np.min(np.sum((row - recon) ** 2, axis=1))
            self.assertLessEqual(np.sum((row - codes * factor) ** 2), grid_loss + 1e-8)

    def test_only_pulse_weights_change(self):
        rng = np.random.default_rng(5)
        data = bytearray(rng.bytes(pack.TRUNK))
        struct.pack_into("<4sIBBH", data, 0, b"TTSO", 3, 2, 8, 160)
        for n, m in pack.LAYERS:
            data.extend(rng.integers(-127, 128, n * m, dtype=np.int8).tobytes())
            data.extend(rng.uniform(1e-5, 0.01, n).astype("<f4").tobytes())
            data.extend(rng.normal(size=n).astype("<f4").tobytes())
        packed = pack.convert(data)
        self.assertEqual(packed[:8], b"TTSO\x04\0\0\0")
        self.assertEqual(len(packed), 980_616)
        self.assertEqual(packed[8 : pack.TRUNK], data[8 : pack.TRUNK])
        expanded = pack.convert(packed, unpack=True)
        self.assertEqual(expanded[: pack.TRUNK], data[: pack.TRUNK])
        pos = pack.TRUNK
        for n, m in pack.LAYERS:

            def weights(raw):
                q = np.frombuffer(raw, "i1", n * m, pos).reshape(n, m)
                scale = np.frombuffer(raw, "<f4", n, pos + n * m)
                return q * scale[:, None]

            x, y = weights(data), weights(expanded)
            self.assertLess(np.linalg.norm(y - x) / np.linalg.norm(x), 0.025)
            pos += n * (m + 4)
            self.assertEqual(expanded[pos : pos + 4 * n], data[pos : pos + 4 * n])
            pos += 4 * n
        self.assertEqual(pos, len(expanded))

    def test_malformed_payloads(self):
        data = bytearray(992_280)
        struct.pack_into("<4sIBBH", data, 0, b"TTSO", 3, 2, 8, 160)
        for raw in (data[:11], data[:-1], data + b"\0", b"BAD!" + data[4:]):
            with self.assertRaises(ValueError):
                pack.convert(raw)
        with self.assertRaises(ValueError):
            pack.convert(data, unpack=True)
        struct.pack_into("<f", data, pack.TRUNK + 216 * 200, float("inf"))
        with self.assertRaises(ValueError):
            pack.convert(data)


if __name__ == "__main__":
    unittest.main()

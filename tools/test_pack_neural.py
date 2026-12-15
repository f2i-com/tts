"""Offline TTSN v4 tensor I/O and compatibility with the v2 packer."""
import struct
import unittest

import numpy as np

from pack_neural import encode, pack, pack_int4, read_vocoder


def fixture():
    # Tiny v2 tensors in the same order as the full network. The encoder,
    # decoder and PostNet have one, one and two layers respectively.
    source = bytearray(84)
    struct.pack_into("<4s11I", source, 0, b"TTSN", 2, 4, 1, 1, 46, 100, 4, 2, 4, 32, 8)
    vector = struct.pack("<BII2f", 0, 1, 2, 0.5, -1.5)
    matrix = struct.pack("<BII4f", 0, 2, 2, 1, 2, 3, 4)
    int8 = struct.pack("<BII2f4b", 1, 2, 2, 0.5, 2, -6, 3, 0, 9)
    int4 = struct.pack("<BIIe", 2, 1, 32, 0.25) + bytes([0xf0, 0x87]) * 8
    source += vector * 79
    source += int8 + vector * 3
    source += (matrix + vector * 3 + int4 + vector + int4 + vector * 2) * 8
    source += vector * 2 + int8 + vector
    offsets = {}
    return pack(source, True, offsets=offsets), offsets


class VocoderIOTest(unittest.TestCase):
    def test_v2_to_v4_offsets_shapes_and_signed_codes(self):
        source, offsets = fixture()
        start, end, tensors = read_vocoder(bytes(source))
        self.assertEqual((start, end), (offsets[83], offsets[155]))
        self.assertEqual(len(tensors), 80)
        np.testing.assert_array_equal(tensors[0], [[-3, 1.5], [0, 18]])
        np.testing.assert_array_equal(tensors[4], [[1, 2], [3, 4]])
        np.testing.assert_array_equal(tensors[-2], tensors[0])
        np.testing.assert_array_equal(tensors[-1], [0.5, -1.5])
        codes, scales = tensors[8]
        self.assertEqual(codes.dtype, np.int8)
        for a in (scales, tensors[0], tensors[4], tensors[-1]):
            self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(codes, [[-8, 7, -1, 0] * 8])
        np.testing.assert_array_equal(scales, [[0.25]])
        repacked = pack_int4(codes, np.full(256, 0.25), np.zeros((1, 1), dtype="u1"))
        self.assertEqual(repacked, source[offsets[87]:offsets[88]])

    def test_raw_and_compressed_scale_indices(self):
        rng = np.random.default_rng(17)
        table = np.linspace(0.125, 1, 256).astype("<f2")
        for groups in (4095, 4096):
            with self.subTest(groups=groups):
                codes = rng.integers(-8, 8, (groups, 32), dtype="i1")
                indices = rng.integers(0, 256, (groups, 1), dtype="u1")
                packed = pack_int4(codes, table, indices)
                stream = indices.tobytes()
                if groups == 4096:
                    stream = encode(stream)
                self.assertEqual(packed[521:521 + len(stream)], stream)
                source, offsets = fixture()
                source[offsets[87]:offsets[88]] = packed
                struct.pack_into("<I", source, 84, len(source) - 4)
                _, _, tensors = read_vocoder(source)
                decoded, scales = tensors[8]
                np.testing.assert_array_equal(decoded, codes)
                np.testing.assert_array_equal(scales, table[indices])

    def test_bad_version_offset_truncation_and_frequency(self):
        source, offsets = fixture()
        with self.assertRaisesRegex(ValueError, "v4"):
            read_vocoder(source[:4] + bytes(4) + source[8:])
        with self.assertRaisesRegex(ValueError, "bank offset"):
            read_vocoder(source[:-1])
        short = source[:-6]
        struct.pack_into("<I", short, 84, len(short) - 4)
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_vocoder(short)
        # First row-INT8 stream begins after the header and two row scales.
        pos = offsets[79] + 9 + 8
        source[pos:pos + 2] = bytes([128, 0])
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            read_vocoder(source)

    def test_reject_invalid_int4_inputs_before_casting(self):
        codes = np.zeros((1, 32), dtype=int)
        table = np.ones(256)
        indices = np.zeros((1, 1), dtype=int)
        for bad in (codes[:, 1:], codes - 9, codes + 8):
            with self.assertRaisesRegex(ValueError, "codes"):
                pack_int4(bad, table, indices)
        with self.assertRaisesRegex(ValueError, "index"):
            pack_int4(codes, table, indices + 256)
        with self.assertRaisesRegex(ValueError, "table"):
            pack_int4(codes, table[:-1], indices)


if __name__ == "__main__":
    unittest.main()

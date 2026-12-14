"""Tests for palette.

PNG fixtures are built byte-by-byte here (no binary files, no third-party
libraries): each test states its pixels, and the helper applies real PNG
scanline filtering + zlib compression, so the decoder is exercised exactly
as it would be by a file from an image editor.
"""

import binascii
import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from palette import (  # noqa: E402
    PNGError,
    decode_png,
    extract_palette,
    extract_palette_from_bytes,
    main,
)

SIGNATURE = b"\x89PNG\r\n\x1a\n"
RED = (255, 0, 0)
GREEN = (0, 200, 0)
BLUE = (0, 0, 255)


def chunk(chunk_type, data, corrupt_crc=False):
    crc = binascii.crc32(chunk_type + data) & 0xFFFFFFFF
    if corrupt_crc:
        crc ^= 0xFF
    return struct.pack(">I", len(data)) + chunk_type + data + \
        struct.pack(">I", crc)


def _predictor(filter_type, left, up, up_left):
    if filter_type == 0:
        return 0
    if filter_type == 1:
        return left
    if filter_type == 2:
        return up
    if filter_type == 3:
        return (left + up) // 2
    if filter_type == 4:  # Paeth
        p = left + up - up_left
        pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
        if pa <= pb and pa <= pc:
            return left
        return up if pb <= pc else up_left
    raise AssertionError(f"test helper cannot encode filter {filter_type}")


def encode_scanlines(rows, filters):
    """Apply PNG filtering to rows of pixel tuples; return raw bytes."""
    if isinstance(filters, int):
        filters = [filters] * len(rows)
    channels = len(rows[0][0])
    out = bytearray()
    prev = bytes(len(rows[0]) * channels)
    for row_pixels, filter_type in zip(rows, filters):
        row = bytes(component for pixel in row_pixels
                    for component in pixel)
        out.append(filter_type)
        for i, value in enumerate(row):
            left = row[i - channels] if i >= channels else 0
            up_left = prev[i - channels] if i >= channels else 0
            out.append((value - _predictor(filter_type, left, prev[i],
                                            up_left)) & 0xFF)
        prev = row
    return bytes(out)


def make_png(rows, colour_type=None, bit_depth=8, interlace=0, filters=0,
             width=None, height=None, raw=None, idat_payload=None,
             extra_chunks=(), omit_idat=False, omit_iend=False,
             corrupt_crc_of=None, split_idat=False):
    """Build a PNG from rows of RGB/RGBA tuples, with knobs for bad files."""
    channels = len(rows[0][0])
    if colour_type is None:
        colour_type = 2 if channels == 3 else 6
    ihdr = struct.pack(">IIBBBBB",
                       width if width is not None else len(rows[0]),
                       height if height is not None else len(rows),
                       bit_depth, colour_type, 0, 0, interlace)
    parts = [SIGNATURE, chunk(b"IHDR", ihdr,
                              corrupt_crc=(corrupt_crc_of == b"IHDR"))]
    for chunk_type, data in extra_chunks:
        parts.append(chunk(chunk_type, data,
                           corrupt_crc=(corrupt_crc_of == chunk_type)))
    if not omit_idat:
        if idat_payload is None:
            if raw is None:
                raw = encode_scanlines(rows, filters)
            idat_payload = zlib.compress(raw)
        if split_idat:
            half = len(idat_payload) // 2
            parts.append(chunk(b"IDAT", idat_payload[:half]))
            parts.append(chunk(b"IDAT", idat_payload[half:],
                               corrupt_crc=(corrupt_crc_of == b"IDAT")))
        else:
            parts.append(chunk(b"IDAT", idat_payload,
                               corrupt_crc=(corrupt_crc_of == b"IDAT")))
    if not omit_iend:
        parts.append(chunk(b"IEND", b""))
    return b"".join(parts)


def solid(colour, width, height):
    return [[colour] * width for _ in range(height)]


def flattened(rows):
    return bytes(component for row in rows for pixel in row
                 for component in pixel)


# A non-trivial image: neighbouring pixels differ in every channel, so a
# wrong predictor in any filter shows up as wrong bytes.
RGB_IMAGE = [
    [((x * 37 + y * 11) % 256, (x * 17 + y * 53) % 256,
      (x * 91 + y * 7) % 256) for x in range(7)]
    for y in range(5)
]
RGBA_IMAGE = [
    [((x * 41 + y * 3) % 256, (x * 13 + y * 67) % 256,
      (x * 29 + y * 19) % 256, (x * 101 + y * 43) % 256)
     for x in range(6)]
    for y in range(4)
]


class TestDecoding(unittest.TestCase):
    def test_each_filter_type_rgb(self):
        for filter_type in range(5):
            with self.subTest(filter_type=filter_type):
                image = decode_png(make_png(RGB_IMAGE, filters=filter_type))
                self.assertEqual((image.width, image.height), (7, 5))
                self.assertEqual(image.colour_type, 2)
                self.assertEqual(image.pixels, flattened(RGB_IMAGE))

    def test_each_filter_type_rgba(self):
        for filter_type in range(5):
            with self.subTest(filter_type=filter_type):
                image = decode_png(make_png(RGBA_IMAGE, filters=filter_type))
                self.assertEqual((image.width, image.height), (6, 4))
                self.assertEqual(image.colour_type, 6)
                self.assertEqual(image.pixels, flattened(RGBA_IMAGE))

    def test_mixed_filters_per_row(self):
        image = decode_png(make_png(RGB_IMAGE, filters=[0, 1, 2, 3, 4]))
        self.assertEqual(image.pixels, flattened(RGB_IMAGE))

    def test_split_idat_and_ancillary_chunks(self):
        data = make_png(
            RGB_IMAGE, filters=4, split_idat=True,
            extra_chunks=[(b"tEXt", b"Comment\x00hello"),
                          (b"gAMA", struct.pack(">I", 45455)),
                          (b"abCD", b"unknown ancillary chunk")])
        self.assertEqual(decode_png(data).pixels, flattened(RGB_IMAGE))

    def test_single_pixel(self):
        image = decode_png(make_png([[(12, 34, 56)]]))
        self.assertEqual(image.pixels, bytes([12, 34, 56]))


class TestPalette(unittest.TestCase):
    def test_solid_colour_is_100_percent(self):
        palette = extract_palette_from_bytes(make_png(solid(RED, 4, 4)))
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0].hex, "#FF0000")
        self.assertEqual(palette[0].rgb, RED)
        self.assertEqual(palette[0].count, 16)
        self.assertEqual(palette[0].proportion, 1.0)
        self.assertEqual(palette[0].percentage, 100.0)

    def test_proportions_and_ordering(self):
        # 12 red, 4 blue -> 75% / 25%.
        rows = [[RED] * 4, [RED] * 4, [RED] * 4, [BLUE] * 4]
        palette = extract_palette_from_bytes(make_png(rows))
        self.assertEqual([c.hex for c in palette], ["#FF0000", "#0000FF"])
        self.assertEqual([c.proportion for c in palette], [0.75, 0.25])
        self.assertEqual([c.count for c in palette], [12, 4])

    def test_ties_have_deterministic_order(self):
        rows = [[RED, BLUE], [BLUE, RED]]
        palette = extract_palette_from_bytes(make_png(rows))
        self.assertEqual([c.proportion for c in palette], [0.5, 0.5])
        # Equal counts: sorted by mean colour, so blue precedes red.
        self.assertEqual([c.hex for c in palette], ["#0000FF", "#FF0000"])

    def test_top_n_limit_and_fewer_colours_than_requested(self):
        rows = [[RED, GREEN, BLUE]]
        palette = extract_palette_from_bytes(make_png(rows), colors=2)
        self.assertEqual(len(palette), 2)
        palette = extract_palette_from_bytes(make_png(rows), colors=10)
        self.assertEqual(len(palette), 3)

    def test_quantisation_merges_similar_shades(self):
        # Both reds fall in the same 4-bit bin; the reported colour is
        # their mean, and together they are 100% of the image.
        rows = [[(248, 8, 8), (255, 15, 15)]]
        palette = extract_palette_from_bytes(make_png(rows), bits=4)
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0].count, 2)
        self.assertEqual(palette[0].proportion, 1.0)
        self.assertAlmostEqual(palette[0].rgb[0], 251.5, delta=1)
        self.assertAlmostEqual(palette[0].rgb[1], 11.5, delta=1)

    def test_bits_8_counts_exact_colours(self):
        rows = [[(248, 8, 8), (255, 15, 15)]]
        palette = extract_palette_from_bytes(make_png(rows), bits=8)
        self.assertEqual(len(palette), 2)
        self.assertEqual({c.rgb for c in palette},
                         {(248, 8, 8), (255, 15, 15)})

    def test_transparent_pixels_are_ignored(self):
        rows = [[(255, 0, 0, 255), (0, 0, 255, 0)],
                [(0, 0, 255, 0), (255, 0, 0, 255)]]
        palette = extract_palette_from_bytes(make_png(rows))
        self.assertEqual(len(palette), 1)
        self.assertEqual(palette[0].hex, "#FF0000")
        self.assertEqual(palette[0].proportion, 1.0)
        self.assertEqual(palette[0].count, 2)

    def test_alpha_threshold_is_configurable(self):
        rows = [[(255, 0, 0, 255), (0, 0, 255, 100)]]
        # Default threshold 128: the faint blue is ignored...
        palette = extract_palette_from_bytes(make_png(rows))
        self.assertEqual([c.hex for c in palette], ["#FF0000"])
        # ...but counted when the threshold is lowered.
        palette = extract_palette_from_bytes(make_png(rows),
                                             alpha_threshold=50)
        self.assertEqual({c.hex for c in palette}, {"#FF0000", "#0000FF"})

    def test_fully_transparent_image_is_an_error(self):
        rows = solid((10, 20, 30, 0), 3, 3)
        with self.assertRaisesRegex(PNGError, "fully transparent"):
            extract_palette_from_bytes(make_png(rows))

    def test_sampling_caps_counted_pixels(self):
        # 50 red then 50 blue; sampling 10 of 100 (every 10th pixel)
        # still sees 5 of each.
        rows = [[RED] * 10 for _ in range(5)] + \
               [[BLUE] * 10 for _ in range(5)]
        palette = extract_palette_from_bytes(make_png(rows),
                                             max_samples=10)
        self.assertEqual(sum(c.count for c in palette), 10)
        self.assertEqual([c.proportion for c in palette], [0.5, 0.5])

    def test_extract_palette_from_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cover.png"
            path.write_bytes(make_png(solid(GREEN, 2, 2)))
            palette = extract_palette(path)
            self.assertEqual(palette[0].hex, "#00C800")
            # str paths work too.
            self.assertEqual(extract_palette(str(path))[0].hex, "#00C800")

    def test_invalid_parameters(self):
        data = make_png(solid(RED, 1, 1))
        for kwargs in ({"colors": 0}, {"max_samples": 0}, {"bits": 0},
                       {"bits": 9}, {"alpha_threshold": -1},
                       {"alpha_threshold": 256}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    extract_palette_from_bytes(data, **kwargs)


class TestErrors(unittest.TestCase):
    def assert_png_error(self, data, pattern):
        with self.assertRaisesRegex(PNGError, pattern):
            decode_png(data)

    def test_bad_signature(self):
        self.assert_png_error(b"this is not a png at all", "not a PNG")
        self.assert_png_error(b"", "not a PNG")
        self.assert_png_error(b"\x89PNG", "not a PNG")

    def test_truncated_file(self):
        data = make_png(RGB_IMAGE)
        self.assert_png_error(data[:len(data) // 2], "truncated")

    def test_missing_iend(self):
        self.assert_png_error(make_png(RGB_IMAGE, omit_iend=True),
                              "truncated")

    def test_missing_idat(self):
        self.assert_png_error(make_png(RGB_IMAGE, omit_idat=True),
                              "no IDAT")

    def test_crc_mismatch(self):
        self.assert_png_error(make_png(RGB_IMAGE, corrupt_crc_of=b"IDAT"),
                              "CRC mismatch in chunk IDAT")
        self.assert_png_error(make_png(RGB_IMAGE, corrupt_crc_of=b"IHDR"),
                              "CRC mismatch in chunk IHDR")

    def test_first_chunk_must_be_ihdr(self):
        data = SIGNATURE + chunk(b"tEXt", b"a\x00b") + \
            make_png(RGB_IMAGE)[len(SIGNATURE):]
        self.assert_png_error(data, "first chunk is tEXt")

    def test_duplicate_ihdr(self):
        ihdr = struct.pack(">IIBBBBB", 7, 5, 8, 2, 0, 0, 0)
        self.assert_png_error(
            make_png(RGB_IMAGE, extra_chunks=[(b"IHDR", ihdr)]),
            "duplicate IHDR")

    def test_unknown_critical_chunk(self):
        self.assert_png_error(
            make_png(RGB_IMAGE, extra_chunks=[(b"ABCD", b"???")]),
            "unsupported critical chunk ABCD")

    def test_unsupported_colour_types(self):
        for colour_type, name in ((0, "grayscale"), (3, "palette"),
                                  (4, "grayscale")):
            with self.subTest(colour_type=colour_type):
                self.assert_png_error(
                    make_png(RGB_IMAGE, colour_type=colour_type),
                    f"unsupported colour type {colour_type}")
        self.assert_png_error(make_png(RGB_IMAGE, colour_type=1),
                              "invalid colour type 1")

    def test_unsupported_bit_depth(self):
        for depth in (1, 2, 4, 16):
            with self.subTest(bit_depth=depth):
                self.assert_png_error(
                    make_png(RGB_IMAGE, bit_depth=depth),
                    f"unsupported bit depth {depth}")

    def test_interlaced_is_unsupported(self):
        self.assert_png_error(make_png(RGB_IMAGE, interlace=1),
                              "Adam7")
        self.assert_png_error(make_png(RGB_IMAGE, interlace=2),
                              "invalid interlace")

    def test_zero_dimensions(self):
        self.assert_png_error(make_png(RGB_IMAGE, width=0),
                              "invalid image dimensions 0x5")
        self.assert_png_error(make_png(RGB_IMAGE, height=0),
                              "invalid image dimensions 7x0")

    def test_invalid_filter_type(self):
        raw = bytes([5]) + bytes(7 * 3) + \
            encode_scanlines(RGB_IMAGE[1:], 0)
        self.assert_png_error(make_png(RGB_IMAGE, raw=raw),
                              "invalid scanline filter type 5 on row 0")

    def test_corrupt_zlib_stream(self):
        self.assert_png_error(
            make_png(RGB_IMAGE, idat_payload=b"not a zlib stream"),
            "zlib stream in IDAT is invalid")

    def test_truncated_zlib_stream(self):
        payload = zlib.compress(encode_scanlines(RGB_IMAGE, 0))
        self.assert_png_error(
            make_png(RGB_IMAGE, idat_payload=payload[:len(payload) // 2]),
            "ends early")

    def test_trailing_bytes_after_zlib_stream(self):
        payload = zlib.compress(encode_scanlines(RGB_IMAGE, 0)) + b"junk"
        self.assert_png_error(make_png(RGB_IMAGE, idat_payload=payload),
                              "trailing bytes")

    def test_inflated_data_wrong_length(self):
        raw = encode_scanlines(RGB_IMAGE, 0)
        self.assert_png_error(make_png(RGB_IMAGE, raw=raw + b"\x00"),
                              "longer than")
        self.assert_png_error(make_png(RGB_IMAGE, raw=raw[:-1]),
                              "inflated data is")


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "cover.png"
        rows = [[RED] * 4, [RED] * 4, [RED] * 4, [BLUE] * 4]
        self.path.write_bytes(make_png(rows))

    def run_cli(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_text_output(self):
        code, out, err = self.run_cli([str(self.path)])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("#FF0000", lines[0])
        self.assertIn("75.0%", lines[0])
        self.assertIn("#0000FF", lines[1])
        self.assertIn("25.0%", lines[1])

    def test_json_output_and_colors_flag(self):
        code, out, _ = self.run_cli([str(self.path), "-n", "1", "--json"])
        self.assertEqual(code, 0)
        result = json.loads(out)
        self.assertEqual(result, [{"hex": "#FF0000", "rgb": [255, 0, 0],
                                   "count": 12, "proportion": 0.75}])

    def test_missing_file(self):
        code, out, err = self.run_cli([str(Path(self.tmp.name) / "no.png")])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("error: cannot read", err)

    def test_unsupported_png_reports_error(self):
        bad = Path(self.tmp.name) / "grey.png"
        bad.write_bytes(make_png(RGB_IMAGE, colour_type=0))
        code, out, err = self.run_cli([str(bad)])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("unsupported colour type 0", err)

    def test_invalid_flag_value_reports_error(self):
        code, _, err = self.run_cli([str(self.path), "--bits", "9"])
        self.assertEqual(code, 1)
        self.assertIn("bits must be between 1 and 8", err)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""palette -- extract the dominant colours from a PNG image.

Pure Python standard library.  The PNG is decoded by hand (chunk parsing,
``zlib`` inflate, scanline un-filtering), pixels are sampled, colours are
quantised into bins, and the most common bins are reported as hex values
with their share of the counted pixels -- handy when picking cover art
colours that match an image.

Supported PNG subset (anything else raises :class:`PNGError` with a clear
message instead of producing wrong colours):

* 8-bit depth, colour type 2 (RGB) or 6 (RGBA)
* non-interlaced (no Adam7)
* all five scanline filter types (None, Sub, Up, Average, Paeth)

Usage as a CLI::

    python3 palette.py cover.png
    python3 palette.py cover.png --colors 8 --json

Usage as a library::

    from palette import extract_palette
    for colour in extract_palette("cover.png", colors=5):
        print(colour.hex, colour.proportion)
"""

from __future__ import annotations

import argparse
import binascii
import json
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Union

__all__ = [
    "PNGError",
    "DecodedImage",
    "PaletteColour",
    "decode_png",
    "extract_palette",
    "extract_palette_from_bytes",
    "main",
]

__version__ = "1.0.0"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Colour types defined by the PNG specification.
_COLOUR_TYPE_NAMES = {
    0: "grayscale",
    2: "RGB",
    3: "palette-indexed",
    4: "grayscale+alpha",
    6: "RGBA",
}
_CHANNELS = {2: 3, 6: 4}  # the colour types this tool decodes

# Safety cap so a hostile or corrupt header cannot make us try to inflate
# gigabytes.  100 megapixels is far beyond any cover image.
MAX_PIXELS = 100_000_000


class PNGError(ValueError):
    """The input is not a PNG this tool can decode.

    Raised both for malformed files (bad signature, truncated chunks, CRC
    mismatch, corrupt zlib stream) and for well-formed PNGs outside the
    supported subset (16-bit, palette-indexed, interlaced, ...).  The
    message always says which.
    """


@dataclass(frozen=True)
class DecodedImage:
    """A decoded image: raw 8-bit RGB/RGBA bytes, row-major, no padding."""

    width: int
    height: int
    colour_type: int  # 2 (RGB) or 6 (RGBA)
    pixels: bytes  # len == width * height * channels

    @property
    def channels(self) -> int:
        return _CHANNELS[self.colour_type]


@dataclass(frozen=True)
class PaletteColour:
    """One dominant colour and how much of the image it accounts for."""

    rgb: tuple[int, int, int]
    count: int  # sampled, counted pixels that fell into this colour's bin
    proportion: float  # count / total counted pixels, in [0, 1]

    @property
    def hex(self) -> str:
        return "#{:02X}{:02X}{:02X}".format(*self.rgb)

    @property
    def percentage(self) -> float:
        return self.proportion * 100.0


# --------------------------------------------------------------------------
# PNG decoding
# --------------------------------------------------------------------------

def _iter_chunks(data: bytes):
    """Yield ``(chunk_type, chunk_data)`` pairs, validating structure/CRC."""
    offset = len(PNG_SIGNATURE)
    first = True
    while True:
        if offset + 8 > len(data):
            raise PNGError("truncated PNG: file ends inside a chunk header "
                           "(missing IEND?)")
        (length,) = struct.unpack_from(">I", data, offset)
        chunk_type = data[offset + 4:offset + 8]
        if not all(65 <= b <= 90 or 97 <= b <= 122 for b in chunk_type):
            raise PNGError(f"invalid chunk type {chunk_type!r}: "
                           "chunk types must be ASCII letters")
        end = offset + 8 + length
        if end + 4 > len(data):
            raise PNGError(
                f"truncated PNG: chunk {chunk_type.decode('ascii')} declares "
                f"{length} bytes but the file ends early")
        chunk_data = data[offset + 8:end]
        (stored_crc,) = struct.unpack_from(">I", data, end)
        actual_crc = binascii.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if stored_crc != actual_crc:
            raise PNGError(
                f"CRC mismatch in chunk {chunk_type.decode('ascii')}: "
                "the file is corrupt")
        if first and chunk_type != b"IHDR":
            raise PNGError(
                f"invalid PNG: first chunk is {chunk_type.decode('ascii')}, "
                "expected IHDR")
        first = False
        yield chunk_type, chunk_data
        offset = end + 4
        if chunk_type == b"IEND":
            return


def _parse_ihdr(chunk_data: bytes) -> tuple[int, int, int]:
    """Validate the IHDR chunk; return (width, height, colour_type)."""
    if len(chunk_data) != 13:
        raise PNGError(f"invalid IHDR chunk: {len(chunk_data)} bytes, "
                       "expected 13")
    (width, height, bit_depth, colour_type,
     compression, filter_method, interlace) = struct.unpack(
        ">IIBBBBB", chunk_data)
    if width == 0 or height == 0:
        raise PNGError(f"invalid image dimensions {width}x{height}: "
                       "width and height must be positive")
    if width * height > MAX_PIXELS:
        raise PNGError(
            f"image is {width}x{height} ({width * height:,} pixels), over "
            f"this tool's {MAX_PIXELS:,}-pixel safety limit")
    if colour_type not in _COLOUR_TYPE_NAMES:
        raise PNGError(f"invalid colour type {colour_type}")
    if colour_type not in _CHANNELS:
        raise PNGError(
            f"unsupported colour type {colour_type} "
            f"({_COLOUR_TYPE_NAMES[colour_type]}): only RGB (2) and "
            "RGBA (6) are supported")
    if bit_depth != 8:
        raise PNGError(
            f"unsupported bit depth {bit_depth}: only 8-bit channels "
            "are supported")
    if compression != 0:
        raise PNGError(f"unsupported compression method {compression}")
    if filter_method != 0:
        raise PNGError(f"unsupported filter method {filter_method}")
    if interlace == 1:
        raise PNGError("unsupported interlacing: Adam7-interlaced PNGs "
                       "are not supported (re-export as non-interlaced)")
    if interlace != 0:
        raise PNGError(f"invalid interlace method {interlace}")
    return width, height, colour_type


def _unfilter(raw: bytes, width: int, height: int, channels: int) -> bytes:
    """Reverse the per-scanline filters, returning packed pixel bytes."""
    stride = width * channels
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise PNGError(
            f"corrupt PNG: inflated data is {len(raw)} bytes, expected "
            f"{expected} for a {width}x{height} image")
    out = bytearray(height * stride)
    prev = bytearray(stride)  # the row above; zeros before the first row
    pos = 0
    bpp = channels  # bytes per pixel (8-bit channels)
    for y in range(height):
        filter_type = raw[pos]
        row = bytearray(raw[pos + 1:pos + 1 + stride])
        pos += stride + 1
        if filter_type == 0:  # None
            pass
        elif filter_type == 1:  # Sub: add the pixel to the left
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif filter_type == 2:  # Up: add the pixel above
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif filter_type == 3:  # Average of left and above (floor)
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth predictor
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0      # left
                b = prev[i]                              # above
                c = prev[i - bpp] if i >= bpp else 0     # above-left
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                if pa <= pb and pa <= pc:
                    predictor = a
                elif pb <= pc:
                    predictor = b
                else:
                    predictor = c
                row[i] = (row[i] + predictor) & 0xFF
        else:
            raise PNGError(f"invalid scanline filter type {filter_type} "
                           f"on row {y} (must be 0-4)")
        out[y * stride:(y + 1) * stride] = row
        prev = row
    return bytes(out)


def decode_png(data: bytes) -> DecodedImage:
    """Decode PNG ``data`` (8-bit RGB/RGBA, non-interlaced).

    Raises :class:`PNGError` for anything malformed or unsupported.
    Ancillary chunks (text, gamma, ICC profile, ...) are skipped, so
    colour values are returned exactly as stored, with no colour
    management applied.  An unknown *critical* chunk is an error, as the
    PNG specification requires.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"decode_png expects bytes, got {type(data).__name__}")
    data = bytes(data)
    if len(data) < len(PNG_SIGNATURE) or \
            data[:len(PNG_SIGNATURE)] != PNG_SIGNATURE:
        raise PNGError("not a PNG file: bad 8-byte signature")

    width = height = colour_type = None
    idat = bytearray()
    seen_iend = False
    for chunk_type, chunk_data in _iter_chunks(data):
        if chunk_type == b"IHDR":
            if width is not None:
                raise PNGError("invalid PNG: duplicate IHDR chunk")
            width, height, colour_type = _parse_ihdr(chunk_data)
        elif chunk_type == b"IDAT":
            idat += chunk_data
        elif chunk_type == b"IEND":
            seen_iend = True
        elif 65 <= chunk_type[0] <= 90:  # unknown critical chunk
            raise PNGError(
                f"unsupported critical chunk {chunk_type.decode('ascii')}")
        # else: ancillary chunk -- safe to ignore.
    if not seen_iend:  # _iter_chunks only returns via IEND, but be explicit
        raise PNGError("truncated PNG: missing IEND chunk")
    if not idat:
        raise PNGError("invalid PNG: no IDAT chunk (no image data)")

    channels = _CHANNELS[colour_type]
    expected = height * (width * channels + 1)
    # Inflate with an output cap so corrupt/hostile data cannot expand
    # without bound; one extra byte is enough to detect over-long data.
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(bytes(idat), expected + 1)
    except zlib.error as exc:
        raise PNGError(f"corrupt PNG: zlib stream in IDAT is invalid "
                       f"({exc})") from exc
    if len(raw) > expected:
        raise PNGError("corrupt PNG: inflated data is longer than the "
                       f"{width}x{height} image requires")
    if not decompressor.eof:
        raise PNGError("truncated PNG: IDAT zlib stream ends early")
    if decompressor.unused_data:
        raise PNGError("corrupt PNG: trailing bytes after the IDAT "
                       "zlib stream")
    pixels = _unfilter(raw, width, height, channels)
    return DecodedImage(width=width, height=height,
                        colour_type=colour_type, pixels=pixels)


# --------------------------------------------------------------------------
# Palette extraction
# --------------------------------------------------------------------------

def _validate_params(colors: int, max_samples: int, bits: int,
                     alpha_threshold: int) -> None:
    if colors < 1:
        raise ValueError(f"colors must be >= 1, got {colors}")
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be between 1 and 8, got {bits}")
    if not 0 <= alpha_threshold <= 255:
        raise ValueError("alpha_threshold must be between 0 and 255, "
                         f"got {alpha_threshold}")


def extract_palette_from_bytes(
        data: bytes,
        colors: int = 5,
        max_samples: int = 100_000,
        bits: int = 4,
        alpha_threshold: int = 128) -> list[PaletteColour]:
    """Return the ``colors`` most dominant colours in PNG ``data``.

    Pixels are sampled evenly (every *k*-th pixel in raster order) so at
    most ``max_samples`` pixels are counted; small images are counted in
    full.  Each sampled pixel is quantised to ``bits`` bits per channel
    (default 4, i.e. 4096 bins) so near-identical shades merge; the
    reported RGB is the mean of the actual pixels in the bin, rounded.
    Use ``bits=8`` for exact colour counting.

    RGBA pixels with alpha below ``alpha_threshold`` are ignored (they
    would mostly show whatever is behind the image).  Proportions are
    shares of the counted pixels, so the top ``colors`` need not sum
    to 100%.

    Raises :class:`PNGError` if the image cannot be decoded or contains
    no pixels at/above the alpha threshold, and :class:`ValueError` for
    out-of-range parameters.
    """
    _validate_params(colors, max_samples, bits, alpha_threshold)
    image = decode_png(data)
    total_pixels = image.width * image.height
    step = max(1, -(-total_pixels // max_samples))  # ceil division
    channels = image.channels
    pixels = image.pixels
    shift = 8 - bits

    # bin key -> [count, sum_r, sum_g, sum_b]
    bins: dict[int, list[int]] = {}
    counted = 0
    for pixel_index in range(0, total_pixels, step):
        offset = pixel_index * channels
        if channels == 4 and pixels[offset + 3] < alpha_threshold:
            continue
        r, g, b = pixels[offset], pixels[offset + 1], pixels[offset + 2]
        key = ((r >> shift) << (2 * bits)) | ((g >> shift) << bits) | \
            (b >> shift)
        entry = bins.get(key)
        if entry is None:
            bins[key] = [1, r, g, b]
        else:
            entry[0] += 1
            entry[1] += r
            entry[2] += g
            entry[3] += b
        counted += 1

    if counted == 0:
        raise PNGError(
            f"no pixels with alpha >= {alpha_threshold}: the image is "
            "(nearly) fully transparent, so it has no dominant colour")

    ranked = sorted(
        bins.values(),
        # Most common first; ties broken by mean colour so output is stable.
        key=lambda e: (-e[0], e[1] / e[0], e[2] / e[0], e[3] / e[0]))
    palette = []
    for count, sum_r, sum_g, sum_b in ranked[:colors]:
        rgb = (round(sum_r / count), round(sum_g / count),
               round(sum_b / count))
        palette.append(PaletteColour(rgb=rgb, count=count,
                                     proportion=count / counted))
    return palette


def extract_palette(path: Union[str, Path], **kwargs) -> list[PaletteColour]:
    """Return the dominant colours of the PNG file at ``path``.

    Keyword arguments are those of :func:`extract_palette_from_bytes`.
    ``OSError`` propagates for unreadable files.
    """
    return extract_palette_from_bytes(Path(path).read_bytes(), **kwargs)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="palette",
        description="Extract the dominant colours from a PNG image "
                    "(8-bit RGB/RGBA, non-interlaced).")
    parser.add_argument("image", help="path to a PNG file")
    parser.add_argument("-n", "--colors", type=int, default=5, metavar="N",
                        help="how many dominant colours to show "
                             "(default: 5)")
    parser.add_argument("--max-samples", type=int, default=100_000,
                        metavar="N",
                        help="count at most N sampled pixels "
                             "(default: 100000)")
    parser.add_argument("--bits", type=int, default=4, metavar="B",
                        help="quantisation bits per channel, 1-8; lower "
                             "merges similar shades, 8 counts exact "
                             "colours (default: 4)")
    parser.add_argument("--alpha-threshold", type=int, default=128,
                        metavar="A",
                        help="ignore RGBA pixels with alpha below A, "
                             "0-255 (default: 128)")
    parser.add_argument("--json", action="store_true",
                        help="output JSON instead of text")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        palette = extract_palette(
            args.image, colors=args.colors, max_samples=args.max_samples,
            bits=args.bits, alpha_threshold=args.alpha_threshold)
    except (PNGError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot read {args.image!r}: {exc.strerror or exc}",
              file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([
            {"hex": c.hex, "rgb": list(c.rgb), "count": c.count,
             "proportion": round(c.proportion, 6)}
            for c in palette
        ], indent=2))
    else:
        for colour in palette:
            print(f"{colour.hex}  {colour.percentage:5.1f}%  "
                  f"({colour.count} px)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

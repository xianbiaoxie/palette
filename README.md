# palette

Extract the dominant colours from a PNG image — hex values plus each
colour's share of the image — so cover art, slides, or a web page can be
coloured to match the picture.

Pure Python standard library (3.9+): the PNG is decoded by hand (chunk
parsing with CRC checks, `zlib` inflate, scanline un-filtering), pixels
are sampled, and colours are quantised into bins so near-identical shades
merge into one reported colour. No Pillow, no numpy, nothing to install.

## Usage

```sh
python3 palette.py cover.png
# #1D3557   42.3%  (42310 px)
# #F1FAEE   31.8%  (31802 px)
# #E63946   12.5%  (12544 px)
# ...

python3 palette.py cover.png --colors 8 --json
```

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `-n`, `--colors N` | 5 | How many dominant colours to show |
| `--max-samples N` | 100000 | Count at most N evenly sampled pixels |
| `--bits B` | 4 | Quantisation bits per channel (1–8); lower merges more shades, `8` counts exact colours |
| `--alpha-threshold A` | 128 | Ignore RGBA pixels with alpha below A (0–255) |
| `--json` | off | Output JSON (`hex`, `rgb`, `count`, `proportion`) instead of text |

As a library:

```python
from palette import extract_palette, extract_palette_from_bytes, decode_png

for colour in extract_palette("cover.png", colors=5):
    print(colour.hex, colour.rgb, f"{colour.percentage:.1f}%")
```

`extract_palette_from_bytes(data, ...)` does the same from in-memory PNG
bytes, and `decode_png(data)` returns the raw pixels (`width`, `height`,
`colour_type`, `pixels`) if you want to do your own analysis. Unsupported
or corrupt input raises `palette.PNGError` (a `ValueError`) with a message
saying exactly what is wrong; the CLI prints that message to stderr and
exits with status 1.

## How it works

1. **Decode** — parse PNG chunks (verifying each CRC), concatenate the
   `IDAT` payloads, inflate with `zlib` (with an output-size cap), and
   reverse the per-scanline filter (None / Sub / Up / Average / Paeth).
2. **Sample** — if the image has more than `--max-samples` pixels, count
   every *k*-th pixel in raster order so at most that many are counted.
   Small images are counted in full.
3. **Quantise** — each counted pixel is binned by its top `--bits` bits
   per channel (4 bits ⇒ 4096 bins). The reported RGB for a bin is the
   mean of the actual pixels in it, so `#E63946` is a real average shade,
   not a bin corner.
4. **Rank** — bins are sorted by pixel count (ties broken by mean colour,
   so output is deterministic) and the top N are reported. Proportions
   are shares of the *counted* pixels, so the top N need not sum to 100%.

## Supported PNGs and limitations

Supported:

- 8-bit colour type 2 (RGB) and 6 (RGBA)
- non-interlaced images, all five scanline filter types, split `IDAT`
  chunks, ancillary chunks (text, gamma, …) are skipped

Not supported — each raises a clear `PNGError` rather than guessing:

- grayscale (0), palette-indexed (3), and grayscale+alpha (4) images
- bit depths other than 8 (1/2/4/16)
- Adam7-interlaced images (re-export as non-interlaced)
- images over 100 megapixels (a safety cap against hostile headers)

Other limitations to know about:

- **No colour management.** ICC profiles and gamma chunks are ignored;
  reported values are the bytes stored in the file, which for most
  exported covers is sRGB.
- **Transparency is thresholded, not composited.** RGBA pixels below the
  alpha threshold are ignored entirely; pixels above it count at full
  weight regardless of their exact alpha. A fully transparent image is an
  error.
- **Sampling is approximate on large images**, and systematic sampling
  can alias with perfectly periodic patterns (e.g. fine stripes whose
  period divides the sampling step). Raise `--max-samples` if a result
  looks off.
- **Quantisation merges shades by design.** Two colours in the same bin
  are reported as one averaged colour; use `--bits 8` for exact counts,
  at the cost of gradients splitting into many near-identical entries.
- Decoding is pure Python, so very large images take a moment; the
  sampling cap only limits the counting step, not the decode.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

The tests construct PNG byte streams from scratch — including images
encoded with each of the five filter types — and cover dominant-colour
proportions, quantisation merging, alpha handling, sampling, the CLI,
and the error paths (bad signature, truncation, CRC mismatch, unsupported
colour type / bit depth / interlacing, corrupt zlib data, …).

## License

MIT — see [LICENSE](LICENSE).

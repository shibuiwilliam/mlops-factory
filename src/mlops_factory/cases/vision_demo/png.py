"""The strict PNG reader of rule V1 and a deterministic PNG encoder (U05).

Reading one `image_png` value (`interfaces/cases.py`, V1/V2), in this order:
1. the value is a str of at most `MAX_B64_CHARS` characters (checked before base64 decoding);
2. it is canonical standard base64 (no `data:` prefix, no whitespace, correct padding);
3. the PNG bytes are at most `VISION_MAX_PNG_BYTES`;
4. the signature, then every chunk's length and CRC are checked; the first chunk is IHDR and must
   declare width = height = 28, bit depth 8, colour type 0 (grayscale), compression 0, filter 0,
   no interlace. Only the three critical chunks of such an image are accepted: IHDR, consecutive
   IDAT chunks and an empty IEND at the very end. Every other chunk is refused, ancillary ones
   included (APNG `acTL`/`fcTL`/`fdAT` would change the decoded image, `zTXt`/`iTXt`/`iCCP` would
   be inflated by a general decoder, `tRNS`/`PLTE`/`gAMA`... have no meaning here). Nothing has
   been inflated yet;
5. the concatenated IDAT stream is inflated with an output bound of one byte more than a 28x28
   8-bit image needs (28 x (1 + 28) bytes): more output (a decompression bomb), a truncated or
   trailing stream, or a scanline filter outside 0..4 is refused;
6. the pixels are reconstructed here from exactly that checked stream (PNG filter types 0..4,
   one byte per pixel). No general image decoder is called, so what is decoded is what was checked.

Anything else is a `PngError` (reported as `InvalidInput` by the Predictor); nothing is resized or
converted. Error texts never quote the client's value. Normalisation is not done here: the pixels
are the raw uint8 values (V2), the bundled preprocessing normalises them.
"""

from __future__ import annotations

import base64
import binascii
import zlib

import numpy as np

from mlops_factory.interfaces.cases import VISION_MAX_PNG_BYTES, VISION_SIZE

SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PNG_BYTES = VISION_MAX_PNG_BYTES
MAX_B64_CHARS = 4 * ((MAX_PNG_BYTES + 2) // 3)
ROW_BYTES = 1 + VISION_SIZE  # one filter byte per scanline + 28 one-byte pixels
RAW_BYTES = VISION_SIZE * ROW_BYTES
ACCEPTED_CHUNKS = (b"IHDR", b"IDAT", b"IEND")


class PngError(ValueError):
    """The value is not a 28x28 8-bit grayscale PNG within the limits (the message is safe to show)."""


def decode_base64(value: object) -> bytes:
    if not isinstance(value, str):
        raise PngError("must be a string (standard base64 of a PNG)")
    if len(value) > MAX_B64_CHARS:
        raise PngError(f"encoded image exceeds {MAX_PNG_BYTES} bytes")
    if not value or not value.isascii():
        raise PngError("is not standard base64 (no data: prefix, no whitespace)")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise PngError("is not standard base64 (no data: prefix, no whitespace)") from None
    if base64.b64encode(raw).decode("ascii") != value:
        raise PngError("is not canonical standard base64")
    if len(raw) > MAX_PNG_BYTES:
        raise PngError(f"PNG exceeds {MAX_PNG_BYTES} bytes")
    return raw


def check_structure(data: bytes) -> bytes:
    """Signature, IHDR and chunk checks before any inflation. Returns the concatenated IDAT data."""
    if len(data) > MAX_PNG_BYTES:
        raise PngError(f"PNG exceeds {MAX_PNG_BYTES} bytes")
    if data[:8] != SIGNATURE:
        raise PngError("is not a PNG (signature)")
    pos = 8
    seen_ihdr = False
    idat: list[bytes] = []
    idat_closed = False
    while True:
        if pos + 8 > len(data):
            raise PngError("PNG data is truncated")
        length = int.from_bytes(data[pos : pos + 4], "big")
        ctype = data[pos + 4 : pos + 8]
        if not all(65 <= b <= 90 or 97 <= b <= 122 for b in ctype):
            raise PngError("PNG chunk type is invalid")
        end = pos + 8 + length
        if length > MAX_PNG_BYTES or end + 4 > len(data):
            raise PngError("PNG data is truncated")
        body = data[pos + 8 : end]
        if not seen_ihdr:  # the declared size and format are refused first, whatever follows
            if ctype != b"IHDR" or length != 13:
                raise PngError("PNG does not start with an IHDR header")
            _check_ihdr(body)
        crc = int.from_bytes(data[end : end + 4], "big")
        if zlib.crc32(ctype + body) != crc:
            raise PngError("PNG chunk checksum mismatch")
        pos = end + 4
        if not seen_ihdr:
            seen_ihdr = True
            continue
        if ctype == b"IHDR":
            raise PngError("PNG has a second IHDR header")
        if ctype == b"IDAT":
            if idat_closed:
                raise PngError("PNG image data chunks are not consecutive")
            idat.append(body)
            continue
        if idat:
            idat_closed = True
        if ctype == b"IEND":
            if length != 0:
                raise PngError("PNG end chunk is not empty")
            if pos != len(data):
                raise PngError("PNG has data after its end chunk")
            break
        raise PngError("PNG has a chunk other than IHDR, IDAT and IEND")
    if not idat:
        raise PngError("PNG has no image data")
    return b"".join(idat)


def _check_ihdr(body: bytes) -> None:
    width = int.from_bytes(body[0:4], "big")
    height = int.from_bytes(body[4:8], "big")
    depth, colour, compression, filtering, interlace = body[8], body[9], body[10], body[11], body[12]
    if width != VISION_SIZE or height != VISION_SIZE:
        raise PngError(f"image size is not {VISION_SIZE}x{VISION_SIZE}")
    if depth != 8:
        raise PngError("bit depth is not 8")
    if colour != 0:
        raise PngError("colour type is not 0 (grayscale)")
    if compression != 0 or filtering != 0:
        raise PngError("PNG compression or filter method is not supported")
    if interlace != 0:
        raise PngError("interlaced PNG is not accepted")


def inflate_bounded(idat: bytes) -> bytes:
    """Inflate at most RAW_BYTES + 1 bytes; anything that does not give exactly one 28x28 image is
    refused without producing more output (a decompression bomb stops at the bound)."""
    d = zlib.decompressobj()
    try:
        out = d.decompress(idat, RAW_BYTES + 1)
    except zlib.error:
        raise PngError("compressed pixel data is corrupt") from None
    if len(out) > RAW_BYTES or d.unconsumed_tail:
        raise PngError(f"decompressed pixel data exceeds a {VISION_SIZE}x{VISION_SIZE} image")
    if not d.eof:
        raise PngError("compressed pixel data is truncated")
    if d.unused_data:
        raise PngError("PNG has data after the compressed pixel stream")
    if len(out) != RAW_BYTES:
        raise PngError(f"pixel data does not match a {VISION_SIZE}x{VISION_SIZE} image")
    filters = out[:: VISION_SIZE + 1]
    if any(f > 4 for f in filters):
        raise PngError("PNG scanline filter is invalid")
    return out


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def unfilter(raw: bytes) -> np.ndarray:
    """Reconstruct the (28, 28) uint8 pixels from an inflated 28x28 8-bit grayscale stream
    (PNG filter types 0 None, 1 Sub, 2 Up, 3 Average, 4 Paeth; one byte per pixel)."""
    if len(raw) != RAW_BYTES:
        raise PngError(f"pixel data does not match a {VISION_SIZE}x{VISION_SIZE} image")
    out = np.zeros((VISION_SIZE, VISION_SIZE), dtype=np.uint8)
    prev = np.zeros(VISION_SIZE, dtype=np.uint8)
    for r in range(VISION_SIZE):
        kind = raw[r * ROW_BYTES]
        line = np.frombuffer(raw, dtype=np.uint8, count=VISION_SIZE, offset=r * ROW_BYTES + 1)
        if kind == 0:
            row = line.copy()
        elif kind == 2:
            row = line + prev  # uint8 arithmetic wraps modulo 256, as the PNG filters do
        elif kind in (1, 3, 4):
            row = np.zeros(VISION_SIZE, dtype=np.uint8)
            for i in range(VISION_SIZE):
                a = int(row[i - 1]) if i else 0
                b = int(prev[i])
                c = int(prev[i - 1]) if i else 0
                pred = a if kind == 1 else (a + b) // 2 if kind == 3 else _paeth(a, b, c)
                row[i] = (int(line[i]) + pred) & 0xFF
        else:
            raise PngError("PNG scanline filter is invalid")
        out[r] = row
        prev = row
    return out


def decode_png(data: bytes) -> np.ndarray:
    """The (28, 28) uint8 pixels of a PNG that passed every check above."""
    return unfilter(inflate_bounded(check_structure(data)))


def image_from_base64(value: object) -> np.ndarray:
    """Rule V1 end to end: a request's `image_png` value -> (28, 28) uint8 pixels."""
    return decode_png(decode_base64(value))


# ----------------------------------------------------------------------------- encoder


def _chunk(tag: bytes, body: bytes) -> bytes:
    return len(body).to_bytes(4, "big") + tag + body + zlib.crc32(tag + body).to_bytes(4, "big")


def encode_png(image: np.ndarray) -> bytes:
    """A (28, 28) uint8 array as a minimal grayscale PNG (filter 0, zlib level 9): the same pixels
    always give the same bytes, and the result is always within the V1 limits."""
    img = np.asarray(image)
    if img.shape != (VISION_SIZE, VISION_SIZE) or img.dtype != np.uint8:
        raise ValueError(f"an image must be a ({VISION_SIZE}, {VISION_SIZE}) uint8 array")
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(VISION_SIZE))
    ihdr = VISION_SIZE.to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
    return SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")


def encode_base64(image: np.ndarray) -> str:
    return base64.b64encode(encode_png(image)).decode("ascii")

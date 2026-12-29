# node_editor/exif_time.py
"""
Minimal EXIF date-taken reader.

Reads only the file header (JPEG: the APP1 "Exif" segment, normally within
the first 64 KB; TIFF-based raw files: the first IFDs) and pulls out the
handful of tags needed to time-stamp a photo:

    DateTimeOriginal      0x9003   "YYYY:MM:DD HH:MM:SS"
    SubSecTimeOriginal    0x9291   "7950"  -> 0.7950 s
    OffsetTimeOriginal    0x9011   "+08:00"

with DateTimeDigitized / DateTime (and their SubSec / Offset tags) as
fallbacks. The image itself is never decoded, so thousands of photos can be
scanned in a few seconds. No third-party dependency.
"""

from __future__ import annotations

import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed

HEAD_BYTES = 72 * 1024      # header bytes read first; enough for typical JPEG APP1

TAG_EXIF_IFD = 0x8769
TAG_DATETIME = 0x0132
TAG_DTO, TAG_DTD = 0x9003, 0x9004
TAG_SUB, TAG_SUB_O, TAG_SUB_D = 0x9290, 0x9291, 0x9292
TAG_OFF, TAG_OFF_O, TAG_OFF_D = 0x9010, 0x9011, 0x9012


def _ascii(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", "replace").strip()


def _subsec(raw: bytes) -> str:
    """SubSec* tags are the digits of a decimal fraction. Some cameras (GoPro)
    write them right-aligned with leading spaces (" 820" = 0.0820 s): those
    spaces are zeros, not padding to drop. Trailing spaces / NULs are dropped."""
    s = raw.split(b"\x00", 1)[0].decode("ascii", "replace").rstrip()
    body = s.lstrip(" ")
    if body.isdigit():
        return "0" * (len(s) - len(body)) + body
    return s.strip()


def _parse_ifd(tiff: bytes, offset: int, endian: str) -> dict[int, str | int]:
    """ASCII tags of one IFD as strings, LONG tags (pointers) as ints."""
    out: dict[int, str | int] = {}
    if offset < 0 or offset + 2 > len(tiff):
        return out
    (count,) = struct.unpack_from(endian + "H", tiff, offset)
    for k in range(count):
        pos = offset + 2 + 12 * k
        if pos + 12 > len(tiff):
            break
        tag, typ, n = struct.unpack_from(endian + "HHI", tiff, pos)
        if typ == 2:                                   # ASCII
            if n <= 4:
                raw = tiff[pos + 8:pos + 8 + n]
            else:
                (ptr,) = struct.unpack_from(endian + "I", tiff, pos + 8)
                raw = tiff[ptr:ptr + n]
            out[tag] = _subsec(raw) if tag in (TAG_SUB, TAG_SUB_O, TAG_SUB_D) else _ascii(raw)
        elif typ in (4, 13) and n == 1:                # LONG / IFD pointer
            (out[tag],) = struct.unpack_from(endian + "I", tiff, pos + 8)
    return out


def _parse_tiff(tiff: bytes) -> dict | None:
    if len(tiff) < 8:
        return None
    endian = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if endian is None:
        return None
    (ifd0,) = struct.unpack_from(endian + "I", tiff, 4)
    tags = _parse_ifd(tiff, ifd0, endian)
    exif_ptr = tags.get(TAG_EXIF_IFD)
    exif = _parse_ifd(tiff, exif_ptr, endian) if isinstance(exif_ptr, int) else {}

    def pick(*candidates):
        for src, tag in candidates:
            value = src.get(tag)
            if isinstance(value, str) and value:
                return value
        return ""

    if exif.get(TAG_DTO):
        dt, sub, off = exif.get(TAG_DTO), pick((exif, TAG_SUB_O)), pick((exif, TAG_OFF_O))
    elif exif.get(TAG_DTD):
        dt, sub, off = exif.get(TAG_DTD), pick((exif, TAG_SUB_D)), pick((exif, TAG_OFF_D))
    else:
        dt, sub, off = pick((tags, TAG_DATETIME)), pick((exif, TAG_SUB)), pick((exif, TAG_OFF))
    if not isinstance(dt, str) or not dt:
        return None
    return {"datetime": dt, "subsec": sub, "offset": off}


def _jpeg_app1(f, head: bytes) -> bytes | None:
    """The TIFF block inside the JPEG's Exif APP1 segment, reading past the
    header buffer only if the segment does not fit in it."""
    pos = 2
    while pos + 4 <= len(head):
        if head[pos] != 0xFF:
            return None
        marker = head[pos + 1]
        if marker == 0xFF:                 # fill byte
            pos += 1
            continue
        if marker in (0xD9, 0xDA):         # EOI / SOS: no more metadata
            return None
        (length,) = struct.unpack_from(">H", head, pos + 2)
        start, end = pos + 4, pos + 2 + length
        if marker == 0xE1:
            if end > len(head):
                f.seek(0)
                head = f.read(end)
            seg = head[start:end]
            if seg[:6] == b"Exif\x00\x00":
                return seg[6:]
        pos = end
        if pos + 4 > len(head):            # the next marker lies past the buffer
            f.seek(0)
            more = f.read(pos + HEAD_BYTES)
            if len(more) <= len(head):
                return None
            head = more
    return None


def read_exif_time(path: str) -> dict | None:
    """{"datetime", "subsec", "offset"} strings for one photo, or None when
    the file has no readable date-taken tag."""
    try:
        with open(path, "rb") as f:
            head = f.read(HEAD_BYTES)
            if head[:2] == b"\xff\xd8":
                tiff = _jpeg_app1(f, head)
                return _parse_tiff(tiff) if tiff else None
            if head[:4] in (b"II*\x00", b"MM\x00*"):
                return _parse_tiff(head)
    except (OSError, struct.error, ValueError):
        return None
    return None


def file_signature(path: str) -> tuple[float, int] | None:
    """(mtime, size) used to validate cached EXIF entries."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (round(st.st_mtime, 3), int(st.st_size))


class ReadCancelled(Exception):
    """Raised by read_exif_times() when the progress callback asks to stop."""


def read_exif_times(paths: list[str], workers: int = 8, cache: dict | None = None,
                    progress=None) -> list[dict | None]:
    """read_exif_time() for many files, in parallel threads (header reads are
    I/O bound). `cache` maps path -> {"sig": [mtime, size], "datetime", ...};
    entries whose file signature still matches are reused, and the cache is
    updated in place with every file read.

    `progress(done, total)` is called in the calling thread after each file;
    returning False stops the read and raises ReadCancelled (the files read so
    far stay in the cache)."""
    n = len(paths)
    results: list[dict | None] = [None] * n

    def work(i: int):
        path = paths[i]
        sig = file_signature(path)
        entry = cache.get(path) if cache is not None else None
        if entry is not None and sig is not None and tuple(entry.get("sig", ())) == sig:
            return i, sig, entry, True
        return i, sig, read_exif_time(path), False

    if n == 0:
        return results
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = [pool.submit(work, i) for i in range(n)]
        for done, fut in enumerate(as_completed(futures), 1):
            i, sig, info, cached = fut.result()
            if cached:
                results[i] = info if info.get("datetime") else None
            else:
                results[i] = info
                if cache is not None and sig is not None:
                    cache[paths[i]] = dict(info or {}, sig=list(sig))
            if progress is not None and progress(done, n) is False:
                raise ReadCancelled(f"stopped after {done} of {n} files")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return results

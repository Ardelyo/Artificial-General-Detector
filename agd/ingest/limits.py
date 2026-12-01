"""Streaming upload size limits: never buffer an oversized upload."""

from __future__ import annotations

from starlette.datastructures import UploadFile


class PayloadTooLarge(Exception):
    """Raised as soon as an upload exceeds the permitted size."""


async def read_limited(upload: UploadFile, max_bytes: int, chunk_size: int = 1 << 16) -> bytes:
    """Read ``upload`` in chunks, raising PayloadTooLarge once the total exceeds ``max_bytes``.

    At most ``max_bytes + chunk_size`` bytes are ever buffered. Exactly ``max_bytes`` is accepted.
    """
    if max_bytes < 0:
        raise ValueError("max_bytes must be >= 0")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLarge(f"upload exceeds {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)

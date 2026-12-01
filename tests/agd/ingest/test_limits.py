import asyncio
import io

import pytest
from starlette.datastructures import UploadFile

from agd.ingest.limits import PayloadTooLarge, read_limited


def up(n):
    return UploadFile(file=io.BytesIO(b"x" * n), filename="f")


def test_exact_limit_ok():
    assert len(asyncio.run(read_limited(up(1000), 1000, chunk_size=64))) == 1000


def test_one_over_limit_rejected():
    with pytest.raises(PayloadTooLarge):
        asyncio.run(read_limited(up(1001), 1000, chunk_size=64))


def test_empty_upload_returns_empty_bytes():
    assert asyncio.run(read_limited(up(0), 1000)) == b""


def test_zero_limit_accepts_empty_rejects_nonempty():
    assert asyncio.run(read_limited(up(0), 0)) == b""
    with pytest.raises(PayloadTooLarge):
        asyncio.run(read_limited(up(1), 0))


@pytest.mark.parametrize("max_bytes,chunk_size", [(-1, 64), (10, 0), (10, -5)])
def test_invalid_arguments_raise_value_error(max_bytes, chunk_size):
    with pytest.raises(ValueError):
        asyncio.run(read_limited(up(1), max_bytes, chunk_size=chunk_size))


class CountingUpload:
    def __init__(self, n):
        self._buf = io.BytesIO(b"x" * n)
        self.total_read = 0

    async def read(self, size=-1):
        data = self._buf.read(size)
        self.total_read += len(data)
        return data


def test_stops_reading_early():
    stream = CountingUpload(10_000_000)
    with pytest.raises(PayloadTooLarge):
        asyncio.run(read_limited(stream, 1000, chunk_size=64))
    assert stream.total_read <= 1000 + 64
    assert stream.total_read < 10_000_000

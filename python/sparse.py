"""Canonical, zero-based COO tensors. See README.md for the SPT1 format."""
from bisect import bisect_left
from dataclasses import dataclass
from itertools import islice
from struct import Struct, pack, unpack_from
from zlib import crc32

MAX_RANK = 8
MAX_EXTENT = 2**31 - 1
MAX_ENTRIES = 262_144
MAX_DENSE = 1_048_576
MAX_FRAME = 13 + 4 * MAX_RANK + (8 + 4 * MAX_RANK) * MAX_ENTRIES


def _exact(items, size):
    result = tuple(islice(items, size + 1))
    if len(result) != size:
        raise ValueError("wrong length")
    return result


def _number(x):
    if type(x) not in (int, float):
        raise TypeError("int or float required")
    x = float(x)
    if not abs(x) <= 1e100:
        raise ValueError("value outside permitted range")
    return x


def _coordinate(items, shape):
    point = _exact(items, len(shape))
    if any(type(i) is not int or not 0 <= i < n for i, n in zip(point, shape)):
        raise IndexError("coordinate outside tensor")
    return point


@dataclass(frozen=True, init=False)
class SparseTensor:
    shape: tuple
    entries: tuple

    def __init__(self, shape, entries=()):
        dims = tuple(islice(shape, MAX_RANK + 1))
        if len(dims) > MAX_RANK or any(
            type(n) is not int or not 1 <= n <= MAX_EXTENT for n in dims
        ):
            raise ValueError("invalid shape")

        # Sum in encounter order, checking the range of each final total.
        totals = {}
        for k, item in enumerate(entries):
            if k >= MAX_ENTRIES:
                raise ValueError("too many records")
            point, value = _exact(item, 2)
            key = _coordinate(point, dims)
            totals[key] = totals.get(key, 0.0) + _number(value)

        canonical = tuple((k, _number(totals[k])) for k in sorted(totals) if totals[k])
        object.__setattr__(self, "shape", dims)
        object.__setattr__(self, "entries", canonical)

    @property
    def nnz(self):
        return len(self.entries)

    def at(self, coordinates):
        key = _coordinate(coordinates, self.shape)
        index = bisect_left(self.entries, (key,))
        if index < self.nnz and self.entries[index][0] == key:
            return self.entries[index][1]
        return 0.0

    def to_dense(self):
        """Return a flat row-major tuple, subject to MAX_DENSE."""
        size = 1
        for n in self.shape:
            size *= n
            if size > MAX_DENSE:
                raise ValueError("dense output exceeds limit")
        data = [0.0] * size
        for point, value in self.entries:
            offset = 0
            for i, n in zip(point, self.shape):
                offset = offset * n + i
            data[offset] = value
        return tuple(data)

    def matvec(self, vector):
        if len(self.shape) != 2 or max(self.shape) > MAX_DENSE:
            raise ValueError("expected matrix with bounded vector lengths")
        rows, cols = self.shape
        x = tuple(map(_number, _exact(vector, cols)))
        result = [0.0] * rows
        for (i, j), value in self.entries:
            result[i] += value * x[j]
        return tuple(map(_number, result))

    def to_bytes(self):
        rank = len(self.shape)
        record = Struct("<" + "I" * rank + "d")
        buf = bytearray(pack("<4sB" + "I" * (rank + 1), b"SPT1", rank, *self.shape, self.nnz))
        for point, value in self.entries:
            buf.extend(record.pack(*point, value))
        buf.extend(pack("<I", crc32(buf)))
        return bytes(buf)

    @classmethod
    def from_bytes(cls, frame):
        if type(frame) is not bytes:
            raise TypeError("bytes required")
        if not 13 <= len(frame) <= MAX_FRAME or frame[:4] != b"SPT1":
            raise ValueError("invalid SPT1 frame")
        rank = frame[4]
        if rank > MAX_RANK or len(frame) < 13 + 4 * rank:
            raise ValueError("invalid SPT1 header")
        *shape, count = unpack_from("<" + "I" * (rank + 1), frame, 5)
        record = Struct("<" + "I" * rank + "d")
        start = 9 + 4 * rank
        if count > MAX_ENTRIES or len(frame) != start + count * record.size + 4:
            raise ValueError("invalid SPT1 length")
        body = memoryview(frame)[:-4]
        if crc32(body) != unpack_from("<I", frame, len(body))[0]:
            raise ValueError("invalid SPT1 checksum")
        return cls(shape, ((row[:-1], row[-1]) for row in record.iter_unpack(body[start:])))

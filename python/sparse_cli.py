"""One-shot SPT1 / DAR1 transport."""
import sys
from struct import iter_unpack, pack, unpack_from
from zlib import crc32

from sparse import MAX_DENSE, MAX_FRAME, MAX_RANK, SparseTensor


def dense_frame(shape, data):
    buf = bytearray(pack("<4sB" + "I" * len(shape), b"DAR1", len(shape), *shape))
    for value in data:
        buf.extend(pack("<d", value))
    buf.extend(pack("<I", crc32(buf)))
    return bytes(buf)


def vector(frame, size):
    if size > MAX_DENSE or len(frame) != 13 + 8 * size:
        raise ValueError("invalid vector size")
    if frame[:9] != pack("<4sBI", b"DAR1", 1, size):
        raise ValueError("invalid vector shape")
    body = memoryview(frame)[:-4]
    if crc32(body) != unpack_from("<I", frame, len(body))[0]:
        raise ValueError("invalid vector checksum")
    return (v[0] for v in iter_unpack("<d", body[9:]))


def run(op, buf):
    if len(buf) < 5 or buf[4] > MAX_RANK or len(buf) < 13 + 4 * buf[4]:
        raise ValueError("invalid header")
    rank = buf[4]
    count, = unpack_from("<I", buf, 5 + 4 * rank)
    end = 13 + 4 * rank + count * (8 + 4 * rank)
    a = SparseTensor.from_bytes(buf[:end])
    if op == "matvec" and rank == 2:
        return dense_frame((a.shape[0],), a.matvec(vector(buf[end:], a.shape[1])))
    if len(buf) != end:
        raise ValueError("unexpected data")
    if op == "dense":
        return dense_frame(a.shape, a.to_dense())
    if op == "canonical":
        return a.to_bytes()
    raise ValueError("unknown operation or wrong rank")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    try:
        payload = sys.stdin.buffer.read(MAX_FRAME + 13 + 8 * MAX_DENSE + 1)
        sys.stdout.buffer.write(run(sys.argv[1], payload))
        sys.stdout.buffer.flush()
    except (ValueError, IndexError):
        sys.exit(2)
    except (OSError, MemoryError):
        sys.exit(1)

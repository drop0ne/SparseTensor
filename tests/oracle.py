"""Independent frame writer and subprocess checks. No library imports."""
import sys
from struct import pack
from subprocess import run
from zlib import crc32

DRIVERS = {
    "C": ["./build/sparse-c"],
    "C++": ["./build/sparse-cpp"],
    "Python": [sys.executable, "-B", "python/sparse_cli.py"],
}


def checksum(body):
    return body + pack("<I", crc32(body))


def header(magic, shape):
    return magic + bytes([len(shape)]) + b"".join(pack("<I", n) for n in shape)


def coo(shape, entries):
    buf = bytearray(header(b"SPT1", shape))
    buf.extend(pack("<I", len(entries)))
    for point, x in entries:
        buf.extend(b"".join(pack("<I", i) for i in point))
        buf.extend(pack("<d", x))
    return bytes(checksum(buf))


def dense(shape, data):
    return checksum(header(b"DAR1", shape) + b"".join(pack("<d", v) for v in data))


def execute(driver, operation, payload, expected):
    args = driver + [operation]
    p = run(args, input=payload, capture_output=True, timeout=30)
    status = 2 if expected is None else 0
    assert p.returncode == status, (args, p.returncode, p.stderr)
    assert not p.stderr, (args, p.stderr)
    assert p.stdout == (expected or b""), (args, payload[:100], p.stdout[:100])

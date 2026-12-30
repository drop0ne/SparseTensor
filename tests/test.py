"""Exact binary comparisons against small independently accumulated dense arrays."""
import itertools
import math
import random
import sys
from pathlib import Path
from struct import pack

from oracle import DRIVERS, checksum, coo, dense, execute, header

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sparse import MAX_ENTRIES, SparseTensor


def rejects(fn):
    try:
        fn()
    except (ValueError, TypeError, OverflowError, IndexError):
        return
    raise AssertionError("invalid input accepted")


def python_api():
    entries = [([1, 0], 5), ([0, 1], 7), ([1, 0], 3)]
    a = SparseTensor(iter([2, 2]), iter(entries))
    entries[0][0][0] = 0
    assert a.shape == (2, 2) and a.nnz == 2
    assert a.entries == (((0, 1), 7.0), ((1, 0), 8.0))
    assert a.to_dense() == (0, 7, 8, 0)
    assert a.matvec(iter([2, 3])) == (21, 16)
    assert a.at([1, 0]) == 8 and a.at((0, 0)) == 0 and a.at((1, 1)) == 0
    assert SparseTensor.from_bytes(a.to_bytes()) == a
    rejects(lambda: a.at((1,)))
    rejects(lambda: a.at((1, True)))
    rejects(lambda: a.matvec(itertools.repeat(1)))
    rejects(lambda: SparseTensor(itertools.repeat(1)))
    rejects(lambda: SparseTensor([False]))
    rejects(lambda: SparseTensor([1], [((-1,), 2)]))
    rejects(lambda: SparseTensor([1], [((0,), True)]))
    rejects(lambda: SparseTensor([1], [((0,), 10**999)]))
    rejects(lambda: SparseTensor([1], [(itertools.repeat(0), 1)]))
    rejects(lambda: SparseTensor([1], [itertools.repeat(1)]))
    rejects(lambda: SparseTensor((), itertools.repeat(((), 0))))
    rejects(lambda: SparseTensor.from_bytes(bytearray(a.to_bytes())))
    assert SparseTensor((), [((), 3)]).at(()) == 3


calls = 0


def check(operation, payload, expected=None):
    global calls
    for driver in DRIVERS.values():
        execute(driver, operation, payload, expected)
        calls += 1


def reference(shape, records, x=None):
    # Full Cartesian product is affordable only for these small fixtures.
    table = dict.fromkeys(itertools.product(*(range(n) for n in shape)), 0.0)
    for p, value in records:
        table[p] += value
    expected = [(p, v) for p, v in table.items() if v]
    payload = coo(shape, records)
    result = coo(shape, expected)
    assert SparseTensor.from_bytes(payload).to_bytes() == result
    check("canonical", payload, result)
    check("dense", payload, dense(shape, table.values()))
    if x is not None:
        rows, cols = shape
        y = [sum(table[i, j] * x[j] for j in range(cols)) for i in range(rows)]
        check("matvec", payload + dense((cols,), x), dense((rows,), y))


def samples():
    reference((), [])
    reference((), [((), -3), ((), 0.5)])
    reference((4, 3), [], [1, 2, 3])
    reference((3, 2), [((1, 0), 1e16), ((0, 1), 2), ((1, 0), -1e16),
                       ((2, 0), -0.0), ((1, 0), 1), ((0, 1), -2)], [1, 2])
    reference((1, 2), [((0, 0), -1), ((0, 1), 1 + 2**-27)], [1, 1 - 2**-27])
    reference((1,), [((0,), 1e100), ((0,), 1e100), ((0,), -1e100)])
    rng = random.Random(2412904)
    for rank in [1, 2, 3, 4, 5, 6, 7, 8] + [2] * 10:
        shape = tuple(rng.randint(1, 3 if rank > 3 else 12) for _ in range(rank))
        records = [(tuple(rng.randrange(n) for n in shape), rng.randint(-20, 20) / 8)
                   for _ in range(100)]
        x = [rng.randint(-9, 9) / 4 for _ in range(shape[1])] if rank == 2 else None
        reference(shape, records, x)

    # Huge dimensions remain useful sparsely, even beyond machine word products.
    huge = (2**31 - 1,) * 8
    payload = coo(huge, [((2**31 - 2,) * 8, 1)])
    check("canonical", payload, payload)
    check("dense", payload)
    check("matvec", coo((1048577, 1), []) + dense((1,), [0]))
    # Raw entry cap, fully cancelled output. No oversized Python list needed.
    body = header(b"SPT1", ()) + pack("<I", MAX_ENTRIES)
    check("canonical", checksum(body + pack("<dd", 1, -1) * (MAX_ENTRIES // 2)), coo((), []))


def failures():
    a = coo((1, 2), [((0, 0), 2)])
    v = dense((2,), [1, 2])
    invalid = [
        b"", b"SPT1", a + b"\x00", b"X" + a[1:],
        a[:-1] + bytes([a[-1] ^ 1]), checksum(a[:-5]), checksum(a[:-4] + b"x"),
        coo((1,) * 9, []), coo((0,), []), coo((2**31,), []),
        coo((2,), [((2,), 0)]), coo((2,), [((2**32 - 1,), 3)]),
        coo((), [((), 1e100), ((), 1e100)]),
        checksum(header(b"SPT1", ()) + pack("<I", MAX_ENTRIES + 1)),
        checksum(header(b"SPT1", (1,)) + pack("<I", 2**32 - 1)),
    ]
    invalid.extend(a[:i] for i in (1, 5, 8, 13, 16, 17, 25, 31, len(a) - 1))
    invalid.extend(coo((), [((), t)]) for t in (math.nan, math.inf, -math.inf, 1.01e100))
    for bad in invalid:
        rejects(lambda: SparseTensor.from_bytes(bad))
        check("canonical", bad)

    for bad in (b"", v[:-1], v + b"x", v + v, b"X" + v[1:],
                dense((1,), [1]), dense((1, 2), [1, 2]), dense((2,), [1e100, 0]),
                dense((2,), [1, math.nan]), dense((2,), [1, math.inf])):
        check("matvec", a + bad)
    check("matvec", coo((2,), []) + v)
    check("dense", a + v)
    check("unknown", a)


if __name__ == "__main__":
    python_api()
    samples()
    failures()
    print(f"SparseTensor passed direct API tests and {calls} CLI runs")

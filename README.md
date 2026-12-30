# SparseTensor 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Store and query zero-based coordinates without allocating the full tensor.
A constructor takes a shape and an unordered list of coordinate/value pairs.
It sums repeated coordinates, drops exact zeros and orders the remaining
entries lexicographically. Use sparse matrix–vector multiplication even when
the full matrix would exceed the dense allocation limit.

Each implementation works independently, offline, with its language's
standard library. The optional native command-line tools share a binary
transport header in `cli/frames.h`.

| Language | Files to copy | Main interface |
| --- | --- | --- |
| C11 | c/sparse.h, c/sparse.c | st_create, st_at, st_entries, st_dense, st_matvec, st_free |
| C++17 | cpp/sparse.hpp | sparse::SparseTensor, at, entries, to_dense, matvec |
| Python 3.9+ | python/sparse.py | SparseTensor, at, entries, to_dense, matvec, to_bytes, from_bytes |

## Examples

All three examples multiply the same 2 by 3 matrix by the vector (4, 5, 6).
The two values at (1, 0) combine to give 5. Row zero contributes −6 and
row one contributes 20.

### Python

Put `python/` on PYTHONPATH. The constructor copies bounded iterables into
tuples. Indices and extents must be native integers. Values must be native
integers or floats. Booleans are rejected. Input validation can raise
TypeError, IndexError, ValueError or OverflowError. Allocations can raise
MemoryError.

~~~python
from sparse import SparseTensor

a = SparseTensor((2, 3), [((1, 0), 2), ((0, 2), -1), ((1, 0), 3)])
assert a.nnz == 2 and a.at((1, 0)) == 5
assert a.to_dense() == (0, 0, -1, 5, 0, 0)
assert a.matvec([4, 5, 6]) == (-6, 20)
assert SparseTensor.from_bytes(a.to_bytes()) == a
~~~

### C

Compile with `c/sparse.c` and include `c/`. Pass valid buffers with the
declared lengths and zero unused coordinate slots. A zero-length input
may be NULL. Use a fresh output slot for each call. Failure leaves output
slots unchanged. The status codes distinguish ST_INVALID, ST_LIMIT,
ST_RANGE and ST_NOMEM. st_shape and st_entries return borrowed storage
valid until st_free. Only the first st_rank shape entries are defined.
Release successful dense arrays and vector results with free.

~~~c
#include "sparse.h"
#include <stdlib.h>

int main(void) {
    uint32_t shape[] = {2, 3};
    st_entry entries[] = {{{1, 0}, 2}, {{0, 2}, -1}, {{1, 0}, 3}};
    st_tensor *a = NULL;
    if (st_create(shape, 2, entries, 3, &a) != ST_OK) return 1;
    double x[] = {4, 5, 6}, *y = NULL;
    size_t n = 0;
    int ok = st_matvec(a, x, 3, &y, &n) == ST_OK &&
             n == 2 && y[0] == -6 && y[1] == 20;
    free(y);
    st_free(a);
    return ok ? 0 : 1;
}
~~~

### C++

Include `cpp/`. Shape and entry views are borrowed const references.
The object owns its storage. Standard exceptions report invalid arguments,
out-of-range coordinates, range and length errors, and allocation failures.

~~~cpp
#include "sparse.hpp"
#include <cassert>

int main() {
    sparse::SparseTensor a({2, 3}, {{{1, 0}, 2}, {{0, 2}, -1}, {{1, 0}, 3}});
    auto y = a.matvec({4, 5, 6});
    assert(y[0] == -6 && y[1] == 20);
}
~~~

## Common contract

| Property | Accepted range or behavior |
| --- | --- |
| Rank | 0 through 8. Empty shape is a scalar with coordinate (). |
| Extents | 1 through 2,147,483,647 per axis. Sparse storage never multiplies extents. |
| Coordinates | One nonnegative integer per axis, strictly below its extent. |
| Input records | At most 262,144 before coalescing, including zeros and duplicates. |
| Dense conversion | Flat row-major order, last index fastest. At most 1,048,576 elements. |
| Matrix–vector product | Rank 2, one input per column and one result per row. Each vector is capped at 1,048,576 elements. |
| Numeric range | All supplied values, reduced entries and final outputs must be finite binary64 with magnitude at most 1e100. |

An absent entry reads as zero. Signed zeros are both pruned. Duplicate
sums use input order, so reordering floating-point records can change a
result. Dot products follow ascending column order. Each product rounds
before accumulation. Intermediate totals can exceed 1e100 and are checked
only after summation. Input bounds keep ordinary accumulators below
binary64 overflow. Cancellation, rounding error and underflow remain
possible. Use round-to-nearest arithmetic without fast-math.

The native constructors sort the input. Python first sums by coordinate
in a dictionary and then sorts the distinct keys. After construction,
point lookup uses binary search. Dense conversion touches every output
element. Matrix–vector multiplication takes time proportional to the
number of nonzeros plus both vector lengths. This is an in-memory CPU
reference with no general sparse matrix product or automatic differentiation.
The limits bound counts, not resident bytes. Allow space for input copies,
sort buffers, Python objects and output. No API accepts arbitrary invalid
native pointers.

## Build and interchange

Use Make, Python and C/C++ compilers on a POSIX system. Run these commands
at the project root. The pipeline converts the Python example to a dense
DAR1 frame with the C driver.

~~~sh
make -j2
PYTHONPATH=python python3 -B -c 'import sys; from sparse import SparseTensor; sys.stdout.buffer.write(SparseTensor((2,3), [((1,0),2), ((0,2),-1), ((1,0),3)]).to_bytes())' |
  ./build/sparse-c dense > build/example.dar
make -j2 test
make bench
~~~

The three interfaces are `./build/sparse-c`, `./build/sparse-cpp` and
`python3 -B python/sparse_cli.py`. Each takes one operation, reads stdin
and writes stdout. Any additional bytes, bad checksums, impossible counts,
out-of-bounds coordinates or invalid numerical results fail the operation.
Exit 0 means success, 2 indicates an invalid request and 1 indicates
an I/O or allocation failure. Discard output on any failure.

| Operation | Input frames in order | Output |
| --- | --- | --- |
| canonical | SPT1 | Canonical SPT1 |
| dense | SPT1 | DAR1 with matching shape |
| matvec | SPT1 matrix, DAR1 vector | DAR1 vector |

### Wire specification

All multibyte fields are little-endian, without padding. Each frame starts
with four ASCII magic bytes, an unsigned one-byte rank and one unsigned
32-bit extent per axis. Each ends with an unsigned 32-bit CRC-32 over all
previous bytes of that frame, using the zlib convention. A checksum detects
accidental corruption and supplies no sender authentication. The native
drivers assume matching integer and floating-point byte order.

- **SPT1** follows the extents with an unsigned 32-bit record count.
  Each record contains one unsigned 32-bit index per axis followed by one
  IEEE binary64 value. Unordered records, duplicates and explicit zeros
  are legal inputs. Output always uses the canonical order and reduction
  rules above. The exact length in bytes is 13 + 4r + (8 + 4r)n for rank
  r and record count n.
- **DAR1** follows the extents with the dense binary64 values in row-major
  order. Their count is the product of extents, or one for a scalar. The
  exact length in bytes is 9 + 4r + 8n for rank r and element count n.
  This layout permits exchange with DenseArray 0.1.0. No external library
  or header is required.

## Tests and timing

The test target checks all three library APIs and runs 321 CLI
invocations. Seeded small arrays use independent dense accumulation and
exact binary comparisons. Additional cases include rank zero, rank eight,
duplicate ordering, signed zero, the raw record limit, products too large
to materialize, malformed lengths, checksum damage and nonfinite values.

Repeat the sanitizer checks with GCC and G++ on Linux. Leak detection is
disabled in this invocation.

~~~sh
make clean
flags='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie'
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  make -j2 test CFLAGS="$flags" CXXFLAGS="$flags"
make clean
~~~

The benchmark constructs an 8,192 by 8,192 matrix with eight entries
per row. Every output value is checked independently. Timings include
process startup, transport, canonicalization, multiplication and comparison.
These are medians from three runs on a shared Linux x86-64 host using
GCC/G++ 14.2 at -O2 and Python 3.12.16. Hardware and load affect timings.

| 65,536-record matrix–vector product | Median seconds |
| --- | ---: |
| C | 0.05052 |
| C++ | 0.06576 |
| Python | 0.41583 |

## Version history

0.1.0 · 2026-12-30 · Initial release with canonical coordinate storage,
lookup, dense conversion, matrix–vector multiplication and SPT1 interchange.

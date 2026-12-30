"""End-to-end throughput sample, including validation and process startup."""
from statistics import median
from time import perf_counter

from oracle import DRIVERS, coo, dense, execute


def main():
    n = 8192
    offsets = range(8)
    entries = [((i, (i + k) % n), k + 1) for i in reversed(range(n)) for k in offsets]
    x = [i % 31 - 15 for i in range(n)]
    y = [sum((k + 1) * x[(i + k) % n] for k in offsets) for i in range(n)]
    payload = coo((n, n), entries) + dense((n,), x)
    expected = dense((n,), y)
    print(f"matvec {n}x{n} with {len(entries)} records, median of 3 CLI runs")
    for name, driver in DRIVERS.items():
        timings = []
        for _ in range(3):
            start = perf_counter()
            execute(driver, "matvec", payload, expected)
            timings.append(perf_counter() - start)
        print(f"{name}: {median(timings):.5f} seconds")


if __name__ == "__main__":
    main()

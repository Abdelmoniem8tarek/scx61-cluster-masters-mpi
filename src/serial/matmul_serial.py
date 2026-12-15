import sys
import time

import numpy as np


def make_matrices(n, seed=42):
    rng = np.random.default_rng(seed)
    return rng.random((n, n)), rng.random((n, n))


def run(n, seed=42):
    A, B = make_matrices(n, seed)
    t0 = time.perf_counter()
    C = A @ B
    dt = time.perf_counter() - t0
    return C, dt


if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1:]] or [256, 512, 1024, 2048]

    # Warm-up BLAS/NumPy before timing any benchmarked size
    _w_a, _w_b = make_matrices(128, seed=0)
    _ = _w_a @ _w_b

    print("n,time_s,checksum")
    for n in sizes:
        C, dt = run(n)
        print(f"{n},{dt:.4f},{C.sum():.6f}")

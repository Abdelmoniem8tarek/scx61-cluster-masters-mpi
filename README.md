# Cluster Masters: Matrix Multiplication on an MPI Cluster

When does a cluster beat one machine running optimized NumPy? We compare a 1D row split (Scatter) and a 2D block split (sub-communicators) against single-machine NumPy. Result: up to 2.35x speedup on 4 workers, but MPI did not beat multi-threaded NumPy up to n=4096.

## Team

SCx61 Distributed Computing, BFCAI Benha University, Fall 2026.

| Name | GitHub |
|------|--------|
| Saif Nasser Abdrabbo Abdelnabi Eldeeb | @saifnassereldeep-ai |
| Abdelmoniem Tarek Abdelmoniem | @Abdelmoniem8tarek |
| Ammar Yasser Abdallah Ali | @ayabdalla11112005-bit |
| Obeida Magdy Elkotb Ibrahim | @obidaelsabaa |
| Abdelrahman Sabahy Ahmed Elsayed | @AbdoSabahi |

## Demo


Video link: TBD

![Containers running](docs/screenshots/containers.jpeg)
![make run output](docs/screenshots/run.jpeg)
![Correctness test passing](docs/screenshots/test.png)
![make bench output](docs/screenshots/bench.jpeg)
## The problem

Matrix multiplication is the core of ML and simulation. For large matrices, one machine may be too slow or run out of memory. We measure at which matrix size an MPI cluster starts to beat optimized NumPy on one machine, or show that it never does on this cluster.

## Architecture

![MPI data flow for the 1D row split and 2D SUMMA block split](docs/architecture.png)

- **MPI ranks.** Rank 0 creates matrices `A` and `B`. All ranks compute their assigned parts, and rank 0 assembles the result `C`.
- **1D distribution.** `Scatter` sends each rank a group of rows from `A`, and `Bcast` sends the full matrix `B` to every rank.
- **1D result.** Each rank multiplies its rows by `B`. `Gather` sends the resulting rows back to rank 0 in rank order.
- **2D distribution.** Ranks form a `q × q` grid. Each rank gets a block of `A` and a block of `B`. `Split` creates communicators for the grid rows and columns.
- **2D result (SUMMA).** At each step `k`, `Bcast` shares `A[i,k]` along row `i` and `B[k,j]` along column `j`. Each rank adds their product to its output block. Rank 0 gathers and reassembles the blocks.


## Our extension

Crossover analysis: we measure time vs matrix size for single-machine NumPy, the 1D row split and the 2D block split, and find the matrix size where MPI starts to beat NumPy (or show that it never does on this cluster).

## Quick start

```bash
git clone https://github.com/Abdelmoniem8tarek/scx61-cluster-masters-mpi.git
cd scx61-cluster-masters-mpi
docker compose up -d --build
make run
make test
make bench
docker compose down
```

## Results

| Mode | N | Workers | Median time (s) | Speedup | Efficiency | vs NumPy |
|---|---|---|---|---|---|---|
| 1d | 512 | 1 | 0.0073 | 1.00x | 100% | 0.63x |
| 1d | 1024 | 1 | 0.0479 | 1.00x | 100% | 0.34x |
| 1d | 2048 | 1 | 0.3362 | 1.00x | 100% | 0.35x |
| 1d | 4096 | 1 | 2.5800 | 1.00x | 100% | 0.34x |
| 1d | 512 | 2 | 0.0053 | 1.38x | 69% | 0.87x |
| 1d | 1024 | 2 | 0.0280 | 1.71x | 86% | 0.59x |
| 1d | 2048 | 2 | 0.1958 | 1.72x | 86% | 0.60x |
| 1d | 4096 | 2 | 1.4887 | 1.73x | 87% | 0.59x |
| 1d | 512 | 4 | 0.0066 | 1.11x | 28% | 0.70x |
| 1d | 1024 | 4 | 0.0209 | 2.29x | 57% | 0.79x |
| 1d | 2048 | 4 | 0.1521 | 2.21x | 55% | 0.77x |
| 1d | 4096 | 4 | 1.1002 | 2.35x | 59% | 0.80x |
| 2d | 512 | 1 | 0.0139 | 1.00x | 100% | 0.33x |
| 2d | 1024 | 1 | 0.0700 | 1.00x | 100% | 0.24x |
| 2d | 2048 | 1 | 0.4787 | 1.00x | 100% | 0.25x |
| 2d | 4096 | 1 | 3.4300 | 1.00x | 100% | 0.26x |
| 2d | 512 | 4 | 0.0142 | 0.98x | 24% | 0.32x |
| 2d | 1024 | 4 | 0.0599 | 1.17x | 29% | 0.28x |
| 2d | 2048 | 4 | 0.2797 | 1.71x | 43% | 0.42x |
| 2d | 4096 | 4 | 1.4885 | 2.30x | 58% | 0.59x |
| numpy | 512 | 1 | 0.0046 | 1.00x | 100% | 1.00x |
| numpy | 1024 | 1 | 0.0165 | 1.00x | 100% | 1.00x |
| numpy | 2048 | 1 | 0.1177 | 1.00x | 100% | 1.00x |
| numpy | 4096 | 1 | 0.8806 | 1.00x | 100% | 1.00x |

![Speedup Chart](docs/speedup.png)

MPI never beat NumPy up to n=4096; the best speedup on 4 workers was 2.35x (1D, n=4096).

- Scaling stops because of communication: 1D broadcasts all of B to every rank, and rank 0 alone scatters and gathers the data.
- Small matrices have too little computation to pay for that overhead (1D, n=512: 1.11x on 4 workers).
- The NumPy comparison is not thread-for-thread: each MPI rank is limited to 1 thread, while the serial NumPy run is not limited.

2D was not measured on 2 workers because it needs a square number of processes.

## Correctness

`tests/test_correctness.py` generates two random 256x256 matrices on rank 0, runs
both the 1D row-split and the 2D block-split multiplications, and compares each
result against NumPy's `A @ B` using `np.allclose` (default tolerances, so tiny
floating-point differences from the different summation order are accepted).
It prints `1D vs serial: PASS/FAIL` and `2D vs serial: PASS/FAIL`, and exits with
code 0 only if both pass. Run it with `make test`.

## What broke and how we fixed it

Windows CRLF line endings broke the benchmark script inside Docker; we stripped the `\r` characters.
The first NumPy timing included start-up cost, so we added a warm-up run.
Details: [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md)

## Limitations and next steps

- 1D: `n` must be divisible by the number of processes (rows = n // size).
  There is no check, so other sizes fail or give wrong results.
- 2D (SUMMA): the number of processes must be a perfect square (4, 9, 16, ...)
  and `n` must be divisible by its square root; otherwise an assertion fails.
- In 1D every process receives the full matrix B (broadcast), so memory per
  process is not reduced for B.
- Rank 0 creates the full A and B, scatters them and gathers C, so it is a
  communication and memory bottleneck.
- Benchmark times include the scatter/broadcast/gather communication, not only
  the multiplication.
- Correctness is tested only for n = 256 with one process count, and results are
  compared with `np.allclose`, not bit-exact.

## Tech stack

- Python 3.12
- NumPy 2.4.4
- mpi4py 4.0.1
- Docker, Open MPI

## Acknowledgements

SCx61 Distributed Computing course, instructor and TA. Reference: van de Geijn and Watts, SUMMA (1997).




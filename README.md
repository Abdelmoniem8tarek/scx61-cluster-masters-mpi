# Cluster Masters: Matrix Multiplication on an MPI Cluster

When does a cluster beat one machine running optimized NumPy? We compare a 1D row split (Scatter) and a 2D block split (sub-communicators) against single-machine NumPy. Results: TBD (to be measured).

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

| Mode | Matrix Size (N) | Workers | Median Time (s) | Speedup | Efficiency | vs NumPy |
|------|-----------------|---------|-----------------|---------|------------|----------|
| 1d   | 512x512         | 1       | 0.0081          | 1.00x   | 100%       | 1.30x    |
| 1d   | 1024x1024       | 1       | 0.0514          | 1.00x   | 100%       | 0.59x    |
| 1d   | 2048x2048       | 1       | 0.3650          | 1.00x   | 100%       | 0.46x    |
| 1d   | 4096x4096       | 1       | 2.8786          | 1.00x   | 100%       | 0.48x    |
| 1d   | 512x512         | 2       | 0.0060          | 1.35x   | 67%        | 1.75x    |
| 1d   | 1024x1024       | 2       | 0.0298          | 1.72x   | 86%        | 1.01x    |
| 1d   | 2048x2048       | 2       | 0.2210          | 1.65x   | 83%        | 0.75x    |
| 1d   | 4096x4096       | 2       | 1.6447          | 1.75x   | 88%        | 0.85x    |
| 1d   | 512x512         | 4       | 0.0093          | 0.87x   | 22%        | 1.13x    |
| 1d   | 1024x1024       | 4       | 0.0325          | 1.58x   | 40%        | 0.93x    |
| 1d   | 2048x2048       | 4       | 0.2115          | 1.73x   | 43%        | 0.79x    |
| 1d   | 4096x4096       | 4       | 1.5167          | 1.90x   | 47%        | 0.92x    |
| 2d   | 512x512         | 1       | 0.0163          | 1.00x   | 100%       | 0.64x    |
| 2d   | 1024x1024       | 1       | 0.0807          | 1.00x   | 100%       | 0.37x    |
| 2d   | 2048x2048       | 1       | 0.5889          | 1.00x   | 100%       | 0.28x    |
| 2d   | 4096x4096       | 1       | 4.1500          | 1.00x   | 100%       | 0.34x    |
| 2d   | 512x512         | 4       | 0.0149          | 1.09x   | 27%        | 0.70x    |
| 2d   | 1024x1024       | 4       | 0.0684          | 1.18x   | 29%        | 0.44x    |
| 2d   | 2048x2048       | 4       | 0.3100          | 1.90x   | 47%        | 0.54x    |
| 2d   | 4096x4096       | 4       | 2.0327          | 2.04x   | 51%        | 0.69x    |
| numpy| 512x512         | 1       | 0.0105          | 1.00x   | 100%       | 1.00x    |
| numpy| 1024x1024       | 1       | 0.0301          | 1.00x   | 100%       | 1.00x    |
| numpy| 2048x2048       | 1       | 0.1668          | 1.00x   | 100%       | 1.00x    |
| numpy| 4096x4096       | 1       | 1.3936          | 1.00x   | 100%       | 1.00x    |

![Speedup Chart](docs/speedup.png)
## Correctness

`tests/test_correctness.py` generates two random 256x256 matrices on rank 0, runs
both the 1D row-split and the 2D block-split multiplications, and compares each
result against NumPy's `A @ B` using `np.allclose` (default tolerances, so tiny
floating-point differences from the different summation order are accepted).
It prints `1D vs serial: PASS/FAIL` and `2D vs serial: PASS/FAIL`, and exits with
code 0 only if both pass. Run it with `make test`.

## What broke and how we fixed it

TBD. See docs/FAILURE_LOG.md.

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




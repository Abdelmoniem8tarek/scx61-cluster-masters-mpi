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
| Abdelrahman Mohamed Elsayed Abdellatif | @AbdoSabahi |

## Demo

Video link: TBD

## The problem

Matrix multiplication is the core of ML and simulation. For large matrices, one machine may be too slow or run out of memory. We measure at which matrix size an MPI cluster starts to beat optimized NumPy on one machine, or show that it never does on this cluster.

## Architecture

![architecture](docs/architecture.png)

TBD: processes, what each one does, and what data moves between them (1D: rows of A scattered, B broadcast; 2D: blocks on a process grid with row/column sub-communicators).

## Our extension

Crossover analysis: we measure time vs matrix size for single-machine NumPy, the 1D row split and the 2D block split, and find the matrix size where MPI starts to beat NumPy (or show that it never does on this cluster).

## Quick start

    git clone https://github.com/Abdelmoniem8tarek/scx61-cluster-masters-mpi.git
    cd scx61-cluster-masters-mpi
    docker compose up -d --build
    docker compose exec mpi python src/serial/matmul_serial.py
    docker compose down

## Results

TBD: benchmark table (matrix size, workers, time, speedup, efficiency) and docs/speedup.png.

## Correctness

TBD: tests/test_correctness.py compares serial and distributed results and prints PASS / FAIL.

## What broke and how we fixed it

TBD. See docs/FAILURE_LOG.md.

## Limitations and next steps

TBD.

## Tech stack

- Python 3.12
- NumPy 2.4.4
- mpi4py 4.0.1
- Docker, Open MPI

## Acknowledgements

SCx61 Distributed Computing course, instructor and TA. Reference: van de Geijn and Watts, SUMMA (1997).




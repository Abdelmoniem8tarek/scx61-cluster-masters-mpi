import os
import sys
import time

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serial"))
from matmul_serial import make_matrices


def matmul_1d(comm, A, B, n):
    """1D row split: scatter rows of A, broadcast B, gather rows of C."""
    rank, size = comm.Get_rank(), comm.Get_size()
    rows = n // size
    A_loc = np.empty((rows, n))
    comm.Scatter(A, A_loc, root=0)
    B_all = B if rank == 0 else np.empty((n, n))
    comm.Bcast(B_all, root=0)
    C_loc = A_loc @ B_all
    C = np.empty((n, n)) if rank == 0 else None
    comm.Gather(C_loc, C, root=0)
    return C


def matmul_2d(comm, A, B, n):
    """2D blocks on a q x q grid with row/column sub-communicators (SUMMA)."""
    rank, size = comm.Get_rank(), comm.Get_size()
    q = int(round(size ** 0.5))
    assert q * q == size and n % q == 0, "2D needs a square number of ranks and n divisible by q"
    b = n // q
    i, j = divmod(rank, q)
    row_comm = comm.Split(color=i, key=j)
    col_comm = comm.Split(color=j, key=i)

    blocks_A = blocks_B = None
    if rank == 0:
        def blk(M, r):
            ri, rj = divmod(r, q)
            return np.ascontiguousarray(M[ri * b:(ri + 1) * b, rj * b:(rj + 1) * b])
        blocks_A = [blk(A, r) for r in range(size)]
        blocks_B = [blk(B, r) for r in range(size)]
    A_loc = comm.scatter(blocks_A, root=0)
    B_loc = comm.scatter(blocks_B, root=0)

    C_loc = np.zeros((b, b))
    for k in range(q):
        A_k = A_loc.copy() if j == k else np.empty((b, b))
        row_comm.Bcast(A_k, root=k)
        B_k = B_loc.copy() if i == k else np.empty((b, b))
        col_comm.Bcast(B_k, root=k)
        C_loc += A_k @ B_k

    parts = comm.gather(C_loc, root=0)
    if rank != 0:
        return None
    C = np.empty((n, n))
    for r, part in enumerate(parts):
        ri, rj = divmod(r, q)
        C[ri * b:(ri + 1) * b, rj * b:(rj + 1) * b] = part
    return C


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    mode = sys.argv[1]
    sizes = [int(x) for x in sys.argv[2:]] or [256, 512, 1024, 2048]
    fn = matmul_1d if mode == "1d" else matmul_2d
    if rank == 0:
        print("mode,workers,n,time_s,checksum")
    for n in sizes:
        A = B = None
        if rank == 0:
            A, B = make_matrices(n)
        comm.Barrier()
        t0 = time.perf_counter()
        C = fn(comm, A, B, n)
        comm.Barrier()
        dt = time.perf_counter() - t0
        if rank == 0:
            print(f"{mode},{size},{n},{dt:.4f},{C.sum():.6f}")


if __name__ == "__main__":
    main()

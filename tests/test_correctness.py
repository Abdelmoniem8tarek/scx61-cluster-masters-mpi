import os
import sys

import numpy as np
from mpi4py import MPI

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "serial"))
sys.path.insert(0, os.path.join(ROOT, "src", "distributed"))
from matmul_serial import make_matrices
from matmul_mpi import matmul_1d, matmul_2d

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
n = 256

A = B = None
if rank == 0:
    A, B = make_matrices(n)

ok = True
for name, fn in (("1D", matmul_1d), ("2D", matmul_2d)):
    C = fn(comm, A, B, n)
    if rank == 0:
        good = bool(np.allclose(C, A @ B))
        print(f"{name} vs serial: {'PASS' if good else 'FAIL'}")
        ok = ok and good

if rank == 0:
    sys.exit(0 if ok else 1)

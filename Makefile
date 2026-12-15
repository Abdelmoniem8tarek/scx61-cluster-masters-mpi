run:
> docker compose exec mpi mpirun -n 4 python src/mpi/matmul_1d.py

test:
> docker compose exec mpi python tests/test_correctness.py

bench:
> docker compose exec mpi python benchmarks/run_benchmark.py

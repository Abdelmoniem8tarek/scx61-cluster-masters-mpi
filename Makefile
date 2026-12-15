.RECIPEPREFIX = >

up:
> docker compose up -d --build

serial:
> docker compose exec mpi python src/serial/matmul_serial.py

down:
> docker compose down

run:
> docker compose exec mpi mpirun -n 4 python src/distributed/matmul_mpi.py 1d 256 512

test:
> docker compose exec mpi mpirun -n 4 python tests/test_correctness.py

bench:
> docker compose exec mpi python benchmarks/run_benchmark.py

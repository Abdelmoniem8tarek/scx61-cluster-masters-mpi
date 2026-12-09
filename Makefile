.RECIPEPREFIX = >

up:
> docker compose up -d --build

serial:
> docker compose exec mpi python src/serial/matmul_serial.py

down:
> docker compose down

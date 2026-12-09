#!/bin/bash
# Run inside the container: bash benchmarks/run_benchmarks.sh
cd "$(dirname "$0")/.."
SIZES="512 1024 2048 4096"
RAW=benchmarks/raw.csv
echo "mode,workers,n,run,time_s" > $RAW

for run in 1 2 3; do
  for p in 1 2 4; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -n $p python src/distributed/matmul_mpi.py 1d $SIZES \
      | tail -n +2 | awk -F, -v r=$run '{print $1","$2","$3","r","$4}' >> $RAW
  done
  for p in 1 4; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -n $p python src/distributed/matmul_mpi.py 2d $SIZES \
      | tail -n +2 | awk -F, -v r=$run '{print $1","$2","$3","r","$4}' >> $RAW
  done
  python src/serial/matmul_serial.py $SIZES \
    | tail -n +2 | awk -F, -v r=$run '{print "numpy,1,"$1","r","$2}' >> $RAW
done

python benchmarks/summarize.py

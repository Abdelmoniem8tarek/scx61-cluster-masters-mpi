# Failure & Debugging Log

This document records the real issues, environment constraints, and performance findings encountered while running the Cluster Masters matrix multiplication benchmarks.

---

## 1. NumPy Cold-Start Latency at `n=512`
- **What happened:** Early benchmark runs showed an abnormal spike for single-node NumPy at `n=512` before stabilizing on larger sizes.
- **Root cause:** Initial BLAS/NumPy thread-pool and cache initialization happened on the first timed matrix multiplication instead of during a warm-up step.
- **Fix:** Added a warm-up multiplication (`128x128`) in `src/serial/matmul_serial.py` before printing and timing the benchmark sizes, then re-ran `benchmarks/run_benchmarks.sh` (3 runs per configuration with median aggregation in `benchmarks/summarize.py`). After the fix, `numpy` median times progressed smoothly: `0.0046s` (`n=512`), `0.0165s` (`n=1024`), `0.1177s` (`n=2048`), and `0.8806s` (`n=4096`).

---

## 2. Windows CRLF (`\r`) Line Endings Breaking Bash Inside Docker
- **What happened:** Running `bash benchmarks/run_benchmarks.sh` inside the `mpi` container failed immediately with `cd: $'benchmarks/..\r': No such file or directory` and `syntax error near unexpected token $'do\r'`.
- **Root cause:** The shell script had Windows `CRLF` (`\r\n`) line endings, and Linux `bash` treated trailing `\r` characters as part of commands and keywords.
- **Fix:** Stripped `\r` line endings (`sed -i 's/\r$//' benchmarks/run_benchmarks.sh`) before executing the script inside the container.

---

## 3. MPI (`1d` and `2d`) Not Outperforming NumPy Across `n=512..4096`
- **What happened:** In `benchmarks/results.csv`, both `1d` and `2d` MPI modes remained slower than `numpy` (`vs_numpy` below `1.00` across all tested sizes and worker counts: `1`, `2`, and `4` for `1d`; `1` and `4` for `2d`). For example, at `n=4096` with `4` workers, `1d` took `1.1002s` (`vs_numpy = 0.80`) and `2d` took `1.4885s` (`vs_numpy = 0.59`), compared to `0.8806s` for `numpy`.
- **Root cause:** Single-process `numpy` already uses optimized BLAS routines on the host/container without MPI communication or synchronization overhead, while `1d` and `2d` incur parallel coordination and data movement overhead that is not amortized up to `n=4096` here. Additionally, `2d` showed lower `vs_numpy` and efficiency than `1d` at `4` workers (`0.58` efficiency vs `0.59` in `1d`, and `0.59` vs `0.80` `vs_numpy` at `n=4096`) due to extra 2D grid communication/coordination overhead.
- **Impact on project:** Confirms there is no crossover point where MPI beats NumPy within `n <= 4096` on this setup, giving concrete data for the `Results` section and explaining why speedup flattens/stays below ideal linear scaling.

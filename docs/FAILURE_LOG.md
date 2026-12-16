# Failure & Debugging Log

## Failure: Windows CRLF line endings stop the benchmark script inside Docker

- **Symptom**: `bash benchmarks/run_benchmarks.sh` failed inside the `mpi` container. Reproduced on 16/12/2026 with a CRLF copy of the script:

```text
benchmarks/crlf_demo.sh: line 3: cd: $'benchmarks/..\r': No such file or directory
benchmarks/crlf_demo.sh: line 7: $'\r': command not found
benchmarks/crlf_demo.sh: line 8: syntax error near unexpected token `$'do\r''
```

- **Hypotheses**:
  1. The script is missing or the path is wrong.
  2. The script has Windows `CRLF` line endings, so bash reads `\r` as part of each command.
  3. The copy stored in Git itself has `CRLF` endings.
- **Tests** (re-run on 16/12/2026 to confirm the cause):
  1. `docker compose exec mpi ls -l benchmarks/run_benchmarks.sh` shows the file exists (796 bytes). Hypothesis 1 rejected.
  2. A copy made with `sed 's/$/\r/'` produces the errors above. Hypothesis 2 confirmed.
  3. `git ls-files --eol benchmarks/run_benchmarks.sh` prints `i/lf w/lf attr/text eol=lf`. The committed file is now `LF`.
- **Root cause**: Linux bash does not treat `\r` as part of a line ending, so a script saved with `CRLF` breaks.
- **Fix**: at the time we stripped the characters with `sed -i 's/\r$//' benchmarks/run_benchmarks.sh`. To stop it from coming back, `.gitattributes` forces `*.sh` to `LF` ([commit 5eceda2](https://github.com/Abdelmoniem8tarek/scx61-cluster-masters-mpi/commit/5eceda28467966788cf6d77b6df1e69117923554)).
- **Verification**: on a fresh clone on a Windows laptop, `docker compose exec mpi bash benchmarks/run_benchmarks.sh` finished with `wrote benchmarks/results.csv`.
- **AI use**: we asked Claude to help us confirm the cause and write this report. It proposed the three tests above; we ran them on our laptop and copied the real output.

---

## Other note: NumPy Cold-Start Latency at `n=512`
- **What happened:** Early benchmark runs showed an abnormal spike for single-node NumPy at `n=512` before stabilizing on larger sizes.
- **Root cause:** Initial BLAS/NumPy thread-pool and cache initialization happened on the first timed matrix multiplication instead of during a warm-up step.
- **Fix:** Added a warm-up multiplication (`128x128`) in `src/serial/matmul_serial.py` before printing and timing the benchmark sizes, then re-ran `benchmarks/run_benchmarks.sh` (3 runs per configuration with median aggregation in `benchmarks/summarize.py`). After the fix, `numpy` median times progressed smoothly: `0.0046s` (`n=512`), `0.0165s` (`n=1024`), `0.1177s` (`n=2048`), and `0.8806s` (`n=4096`).

---

## Finding: MPI (`1d` and `2d`) Not Outperforming NumPy Across `n=512..4096`
- **What happened:** In `benchmarks/results.csv`, both `1d` and `2d` MPI modes remained slower than `numpy` (`vs_numpy` below `1.00` across all tested sizes and worker counts: `1`, `2`, and `4` for `1d`; `1` and `4` for `2d`). For example, at `n=4096` with `4` workers, `1d` took `1.1002s` (`vs_numpy = 0.80`) and `2d` took `1.4885s` (`vs_numpy = 0.59`), compared to `0.8806s` for `numpy`.
- **Root cause:** Single-process `numpy` already uses optimized BLAS routines on the host/container without MPI communication or synchronization overhead, while `1d` and `2d` incur parallel coordination and data movement overhead that is not amortized up to `n=4096` here. Additionally, `2d` showed lower `vs_numpy` and efficiency than `1d` at `4` workers (`0.58` efficiency vs `0.59` in `1d`, and `0.59` vs `0.80` `vs_numpy` at `n=4096`) due to extra 2D grid communication/coordination overhead.
- **Impact on project:** Confirms there is no crossover point where MPI beats NumPy within `n <= 4096` on this setup, giving concrete data for the `Results` section and explaining why speedup flattens/stays below ideal linear scaling.

import csv
import statistics
from collections import defaultdict

runs = defaultdict(list)
with open("benchmarks/raw.csv") as f:
    for r in csv.DictReader(f):
        runs[(r["mode"], int(r["workers"]), int(r["n"]))].append(float(r["time_s"]))

med = {k: statistics.median(v) for k, v in runs.items()}

with open("benchmarks/results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "workers", "n", "median_time_s", "speedup", "efficiency", "vs_numpy"])
    for (mode, p, n), t in sorted(med.items()):
        t1 = med.get((mode, 1, n), t)
        sp = t1 / t
        np_t = med.get(("numpy", 1, n), t)
        w.writerow([mode, p, n, f"{t:.4f}", f"{sp:.2f}", f"{sp / p:.2f}", f"{np_t / t:.2f}"])
print("wrote benchmarks/results.csv")

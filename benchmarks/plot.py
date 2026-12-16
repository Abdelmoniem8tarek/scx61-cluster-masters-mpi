import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("benchmarks/results.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

for ax, mode in zip(axes, ["1d", "2d"]):
    for n, data in df[df["mode"] == mode].groupby("n"):
        data = data.sort_values("workers")
        ax.plot(data["workers"], data["speedup"], marker="o", label=f"n={n}")
    ax.plot([1, 4], [1, 4], "k--", label="ideal")
    ax.set_title(f"{mode.upper()} speedup")
    ax.set_xlabel("Workers")
    ax.set_xticks([1, 2, 4])
    ax.grid(True)
    ax.legend()

axes[0].set_ylabel("Speedup")
fig.savefig("docs/speedup.png", dpi=200, bbox_inches="tight")

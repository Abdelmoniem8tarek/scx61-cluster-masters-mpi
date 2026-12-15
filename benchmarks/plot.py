import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("benchmarks/results.csv")

plt.figure(figsize=(10, 6))

for mode in df["mode"].unique():
    for n in df["n"].unique():
        data = df[(df["mode"] == mode) & (df["n"] == n)]
        data = data.sort_values("workers")

        plt.plot(
            data["workers"],
            data["speedup"],
            marker="o",
            label=f"{mode}, n={n}"
        )

plt.xlabel("Number of Workers")
plt.ylabel("Speedup")
plt.title("Parallel Performance Speedup")
plt.legend()
plt.grid(True)

plt.savefig("docs/speedup.png", dpi=300, bbox_inches="tight")
plt.show()

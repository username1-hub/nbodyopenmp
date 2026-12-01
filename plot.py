import csv
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
sizes = [500, 1000, 2000, 4000, 8000]
threads = [1, 2, 4, 8]
results = {}
for n in sizes:
    with (folder / f"results_{n}.csv").open(encoding="utf-8-sig", newline="") as file:
        results[n] = list(csv.DictReader(file))

plt.figure(figsize=(8, 5))
for n in sizes:
    plt.plot(threads, [float(r["ускорение"]) for r in results[n]], "o-", label=f"N = {n}")
plt.plot(threads, threads, "--", label="Идеальное ускорение")
plt.xlabel("Количество потоков")
plt.ylabel("Ускорение")
plt.xticks(threads)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "speedup.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
for n in sizes:
    plt.plot(threads, [100 * float(r["ускорение"]) / p for r, p in zip(results[n], threads)], "o-", label=f"N = {n}")
plt.xlabel("Количество потоков")
plt.ylabel("Эффективность, %")
plt.xticks(threads)
plt.ylim(0, 105)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "efficiency.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
for i, p in enumerate(threads):
    plt.plot(sizes, [float(results[n][i]["время (с)"]) for n in sizes], "o-", label=f"Потоков: {p}")
plt.xlabel("Количество тел")
plt.ylabel("Время, с")
plt.xticks(sizes)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "time.png", dpi=200)
plt.close()

"""Chart the engine benchmark table in the README (Apple Silicon, Release build).

    python docs/plot_latency.py   # needs matplotlib; writes docs/latency.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ops = [("Order book cancel", 34), ("Order book add", 61), ("Limit order match", 118), ("Market sweep (5 levels)", 1029)]
fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
names, ns = zip(*ops)
bars = ax.barh(names, ns, color=["#2f6fdb", "#2f6fdb", "#2f6fdb", "#8a8f98"])
ax.bar_label(bars, labels=[f"{v} ns" for v in ns], padding=4, fontsize=9)
ax.axvline(1000, color="#d9534f", linestyle="--", linewidth=1)
ax.text(1000, 3.45, " 1 µs target", color="#d9534f", fontsize=8, va="center")
ax.set_xscale("log")
ax.set_xlim(20, 4000)
ax.set_xlabel("latency per operation (ns, log scale)")
ax.set_title("C++ matching engine latency")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("latency.png"))

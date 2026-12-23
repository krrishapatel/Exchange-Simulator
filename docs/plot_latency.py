"""Chart the replay table in the README: time per order event on a full day of
Nasdaq BX, July 30 2019 (Apple M4, Release build).

    python docs/plot_latency.py   # needs matplotlib; writes docs/latency.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (event, median, slowest 1%, slowest 0.1%) in ns, from replay_itch latency
rows = [
    ("replace", 125, 375, 958),
    ("cancel", 83, 458, 1101),
    ("partial cancel", 83, 333, 768),
    ("execute", 84, 500, 1083),
    ("add", 83, 334, 1250),
]
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
SHADES = ["#9ec5f4", "#2a78d6", "#104281"]

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED})
fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
for y, (_, *ns) in enumerate(rows):
    ax.plot([ns[0], ns[-1]], [y, y], color=GRID, lw=3, zorder=1)
for i, label in enumerate(["median", "99% are faster than", "99.9% are faster than"]):
    ax.scatter([r[i + 1] for r in rows], range(len(rows)), s=70, color=SHADES[i], label=label, zorder=2)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
ax.set_xlim(0, 1300)
ax.set_xlabel("nanoseconds per event")
ax.set_title("23.8 million real orders, one full trading day", loc="left", fontsize=12, pad=28)
ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(-0.01, 0.99), handletextpad=0.2, columnspacing=1.4)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("latency.png"), facecolor="white")

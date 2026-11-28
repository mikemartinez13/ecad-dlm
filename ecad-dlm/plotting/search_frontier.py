# How the evolutionary search pushes the speed–fidelity frontier outward, generation by generation.
# Axes are the search's own objectives: predicted (padded-FLOPs) speedup and EAR, the teacher-forced
# fidelity to dense. These are predictions, not measured speedups (see pareto_measured.py for those).
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/search_frontier.py

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# %% Style
plt.rcParams["font.family"] = "Lato"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#9a9a9a"
plt.rcParams["axes.labelcolor"] = "#222222"
plt.rcParams["xtick.color"] = "#555555"
plt.rcParams["ytick.color"] = "#555555"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "#ebebeb"
plt.rcParams["grid.linewidth"] = 0.8

TEAL = "#009e94"     # searched (ours)
CORAL = "#e4572e"    # dKV-Cache
TEXT = "#222222"

out = Path(__file__).resolve().parents[2] / "results/plots"
out.mkdir(parents=True, exist_ok=True)

# %% Load every generation: all evaluated candidates, and the feasible survivors of each generation.
dream_paths = sorted(Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_shared_96_v4/search").glob("generation_*/summary.json"))
diffu_paths = sorted(Path("/bigtemp/gqs7zr/ecad-dlm/results/dlm_kv_policy/constrained_kv_search_v4").glob("generation_*/summary.json"))

dream_all, dream_fronts = [], []
for path in dream_paths:
    summary = json.loads(path.read_text())
    dream_all += [(1 / e["constraints"]["padded_compute_fraction"], e["constraints"]["ear"]) for e in summary["evaluated"]]
    dream_fronts.append([(1 / e["constraints"]["padded_compute_fraction"], e["constraints"]["ear"]) for e in summary["population"] if e["violation"] == 0])

diffu_all, diffu_fronts = [], []
for path in diffu_paths:
    summary = json.loads(path.read_text())
    diffu_all += [(e["constraints"]["predicted_speedup"], e["constraints"]["ear"]) for e in summary["evaluated"]]
    diffu_fronts.append([(e["constraints"]["predicted_speedup"], e["constraints"]["ear"]) for e in summary["population"] if e["violation"] == 0])

print(f"Dream: {len(dream_paths)} generations, {len(dream_all)} candidates evaluated")
print(f"DiffuCoder: {len(diffu_paths)} generations, {len(diffu_all)} candidates evaluated")

# Dream's hand-tuned anchor (dKV-Cache-style refresh every 8 steps) and the fidelity floor the search had to clear.
dream_dir = Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_shared_96_v4")
dkv8 = json.loads((dream_dir / "calibration_panel.json").read_text())["dkv8"]
dream_floor = json.loads((dream_dir / "ear_calibration.json").read_text())["min_ear"]


# %% Pareto front of one generation (maximize both).
def front(points):
    points = sorted(points, key=lambda p: (-p[0], -p[1]))
    keep, best = [], -np.inf
    for x, y in points:
        if y > best:
            keep.append((x, y))
            best = y
    return sorted(keep)


from matplotlib.lines import Line2D

# %% Dream figure. Older generations fade out; the last one is drawn at full strength.
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.set_xlim(1.5, 10)
ax.set_ylim(0.93, 0.986)
ax.scatter(*zip(*dream_all), s=7, color="#c9c9c9", alpha=0.6, linewidth=0, zorder=1)
for g, points in enumerate(dream_fronts):
    if not points:
        continue
    alpha = 0.08 + 0.92 * (g / (len(dream_fronts) - 1)) ** 2
    ax.plot(*zip(*front(points)), color=TEAL, alpha=alpha, linewidth=1.3, marker="o", markersize=3.5, zorder=2)
ax.plot(*zip(*front(dream_fronts[-1])), color=TEAL, linewidth=2.6, marker="o", markersize=7, markeredgecolor="white", zorder=4)

ax.axhline(dream_floor, color="#9a9a9a", linewidth=1, linestyle="--", zorder=1)
ax.text(1.6, dream_floor - 0.0012, "EAR floor", color="#666666", ha="left", va="top", fontsize=10)
ax.plot(1 / dkv8["padded_compute_fraction"], dkv8["ear"], marker="D", markersize=8, color=CORAL, markeredgecolor="white", linestyle="none", zorder=4)
ax.annotate("dKV-Cache\n(refresh 8)", (1 / dkv8["padded_compute_fraction"], dkv8["ear"]), xytext=(10, 4),
            textcoords="offset points", color=TEXT, va="bottom")

first = max(front(dream_fronts[0]))
last = max(front(dream_fronts[-1]))
ax.annotate("generation 1", first, xytext=(6, 8), textcoords="offset points", color="#666666")
ax.annotate(f"generation {len(dream_fronts)}", last, xytext=(4, 12), textcoords="offset points", color=TEXT, ha="center", fontweight="bold")

ax.set_xlabel("Predicted speedup over dense (padded FLOPs, batch 8)")
ax.set_ylabel("Fidelity to dense (EAR)")
ax.set_title("Dream-v0-Instruct-7B · GSM8K search (96 questions)", loc="left", fontweight="bold", fontsize=12)

handles = [
    Line2D([], [], marker="o", color="#c9c9c9", linestyle="none", markersize=5, label="Every candidate evaluated"),
    Line2D([], [], color=TEAL, alpha=0.25, linewidth=1.3, marker="o", markersize=3.5, label="Frontier, earlier generations"),
    Line2D([], [], color=TEAL, linewidth=2.6, marker="o", markersize=7, markeredgecolor="white", label="Frontier, final generation"),
    Line2D([], [], marker="D", color=CORAL, markeredgecolor="white", linestyle="none", markersize=8, label="Hand-tuned dKV-Cache"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.12, 1, 1))
plt.savefig(out / "search_frontier_dream.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "search_frontier_dream.pdf", bbox_inches="tight")
print("saved", out / "search_frontier_dream.png")

# %% DiffuCoder figure (run 4, which started from the earlier search's population)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
ax.set_xlim(3, 8)
ax.set_ylim(0.975, 0.998)
ax.scatter(*zip(*diffu_all), s=7, color="#c9c9c9", alpha=0.6, linewidth=0, zorder=1)
for g, points in enumerate(diffu_fronts):
    if not points:
        continue
    alpha = 0.08 + 0.92 * (g / (len(diffu_fronts) - 1)) ** 2
    ax.plot(*zip(*front(points)), color=TEAL, alpha=alpha, linewidth=1.3, marker="o", markersize=3.5, zorder=2)
ax.plot(*zip(*front(diffu_fronts[-1])), color=TEAL, linewidth=2.6, marker="o", markersize=7, markeredgecolor="white", zorder=4)

first = max(front(diffu_fronts[0]))
last = max(front(diffu_fronts[-1]))
ax.annotate("generation 1", first, xytext=(-8, -16), textcoords="offset points", color="#666666", ha="right")
ax.annotate(f"generation {len(diffu_fronts)}", last, xytext=(8, 6), textcoords="offset points", color=TEXT, fontweight="bold")

ax.set_xlabel("Predicted speedup over dense (padded FLOPs, batch 8)")
ax.set_ylabel("Fidelity to dense (EAR)")
ax.set_title("DiffuCoder-7B-cpGRPO · code search (run 4)", loc="left", fontweight="bold", fontsize=12)

handles = [
    Line2D([], [], marker="o", color="#c9c9c9", linestyle="none", markersize=5, label="Every candidate evaluated"),
    Line2D([], [], color=TEAL, alpha=0.25, linewidth=1.3, marker="o", markersize=3.5, label="Frontier, earlier generations"),
    Line2D([], [], color=TEAL, linewidth=2.6, marker="o", markersize=7, markeredgecolor="white", label="Frontier, final generation"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.12, 1, 1))
plt.savefig(out / "search_frontier_diffucoder.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "search_frontier_diffucoder.pdf", bbox_inches="tight")
print("saved", out / "search_frontier_diffucoder.png")

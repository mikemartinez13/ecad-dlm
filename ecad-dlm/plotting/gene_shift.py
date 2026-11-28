# What the Dream search converged to: four genes, generation 1 against the final population.
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/gene_shift.py

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# %% Style
plt.rcParams["font.family"] = "Lato"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.left"] = False
plt.rcParams["axes.edgecolor"] = "#9a9a9a"
plt.rcParams["xtick.color"] = "#555555"
plt.rcParams["ytick.color"] = "#555555"

TEAL = "#009e94"     # searched (ours)
LIGHT = "#c9c9c9"    # generation 1
TEXT = "#222222"

out = Path(__file__).resolve().parents[2] / "results/plots"
out.mkdir(parents=True, exist_ok=True)

# %% Load the first and last generations of the Dream GSM8K search (16 policies each).
search = Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_shared_96_v4/search")
paths = sorted(search.glob("generation_*/summary.json"))
first = [e["genome"] for e in json.loads(paths[0].read_text())["evaluated"]]
final = [e["genome"] for e in json.loads(paths[-1].read_text())["population"]]
print(f"generation 1: {len(first)} policies, generation {len(paths)}: {len(final)} policies")


def counts(population, gene, values):
    tally = Counter(g[gene] for g in population)
    return [tally[v] for v in values]


# %% One panel per gene. x: every value the search could choose. Bars: how many of the 16 policies chose it.
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
width = 0.38

# Full refresh interval (steps between recomputing every row)
ax = axes[0]
values = [4, 8, 16, 32, 64]
x = np.arange(len(values))
ax.bar(x - width / 2, counts(first, "refresh_interval", values), width, color=LIGHT, zorder=2)
ax.bar(x + width / 2, counts(final, "refresh_interval", values), width, color=TEAL, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(values)
ax.set_title("Full refresh every … steps", loc="left", fontweight="bold", fontsize=12)
ax.set_ylabel("Policies in the population (of 16)")

# Masked-row window (steps a still-masked row reuses its cached state)
ax = axes[1]
values = [1, 2, 4, 8, 16]
x = np.arange(len(values))
ax.bar(x - width / 2, counts(first, "masked_window", values), width, color=LIGHT, zorder=2)
ax.bar(x + width / 2, counts(final, "masked_window", values), width, color=TEAL, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(values)
ax.set_title("Masked rows refresh every … steps", loc="left", fontweight="bold", fontsize=12)

# Protected size (masked rows kept fresh every step: the likeliest to be committed next)
ax = axes[2]
values = [8, 16, 24, 32, 48, 64]
x = np.arange(len(values))
ax.bar(x - width / 2, counts(first, "protected_size", values), width, color=LIGHT, zorder=2)
ax.bar(x + width / 2, counts(final, "protected_size", values), width, color=TEAL, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(values)
ax.set_title("Masked rows kept fresh every step", loc="left", fontweight="bold", fontsize=12)

# Padding window (masked rows predicted to be end-of-text refresh only this often; 0 = off)
ax = axes[3]
values = [0, 16, 32, 64, 128, 256]
x = np.arange(len(values))
ax.bar(x - width / 2, counts(first, "padding_window", values), width, color=LIGHT, zorder=2)
ax.bar(x + width / 2, counts(final, "padding_window", values), width, color=TEAL, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels(["off", 16, 32, 64, 128, 256])
ax.set_title("Padding rows refresh every … steps", loc="left", fontweight="bold", fontsize=12)

for ax in axes:
    ax.yaxis.grid(True, color="#ebebeb", zorder=0)
    ax.tick_params(length=0)
    ax.set_ylim(0, 16.5)
    ax.set_yticks([0, 4, 8, 12, 16])

# %% Legend and save
from matplotlib.patches import Patch
handles = [Patch(color=LIGHT, label="Generation 1"), Patch(color=TEAL, label=f"Generation {len(paths)} (final)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(out / "gene_shift_dream.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "gene_shift_dream.pdf", bbox_inches="tight")
print("saved", out / "gene_shift_dream.png")

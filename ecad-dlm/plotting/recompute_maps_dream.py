# Which rows each policy recomputes at every denoising step, on one GSM8K question (gsm8k/test/1200).
# One figure per policy: dense, dKV-Cache, and the searched policy.
# Data: record_recompute_maps_dream.py (one GPU run of Dream-v0-Instruct-7B, zero-shot audit settings).
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/recompute_maps_dream.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# %% Style
plt.rcParams["font.family"] = "Lato"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#9a9a9a"
plt.rcParams["xtick.color"] = "#555555"
plt.rcParams["ytick.color"] = "#555555"

TEAL = "#009e94"     # searched (ours)
CORAL = "#e4572e"    # dKV-Cache
CHARCOAL = "#3d3d3d" # dense
CACHED = "#efefef"   # row read from cache
TEXT = "#222222"

data = Path("/bigtemp/gqs7zr/ecad-dlm/results/recompute_maps/dream")
out = Path(__file__).resolve().parents[2] / "results/plots"
out.mkdir(parents=True, exist_ok=True)

# %% Load. active[step, position] is True when that row goes through the model at that step.
dense = np.load(data / "dense.npz")
dkv = np.load(data / "dkv_cache.npz")
searched = np.load(data / "searched.npz")

prompt = int(dense["prompt_length"])
steps = dkv["active"].shape[0]
dense_active = np.ones_like(dkv["active"])
print("prompt tokens:", prompt, "| steps:", steps, "| canvas:", dense_active.shape[1])
print("answer ends at generated token: dense", int(dense["answer_end"]), "dKV", int(dkv["answer_end"]),
      "searched", int(searched["answer_end"]))
print(f"rows computed vs dense: dKV {dkv['active'].mean():.1%}, searched {searched['active'].mean():.1%}")


def commits(run):
    """(position, step) of every generated token's commit."""
    position = np.where(run["commit_step"] >= 0)[0]
    return position, run["commit_step"][position]


# %% Dense: every row, every step.
fig, ax = plt.subplots(figsize=(7.5, 5.6))
ax.imshow(dense_active, cmap=ListedColormap([CACHED, CHARCOAL]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
position, step = commits(dense)
ax.scatter(position, step, s=4, color="white", linewidth=0, zorder=3)
ax.axvline(prompt - 0.5, color="white", linewidth=1.5)
ax.axvline(prompt + int(dense["answer_end"]) - 0.5, color="white", linewidth=1, linestyle="--")
ax.text(prompt / 2, -6, "prompt", ha="center", va="bottom", color="#666666")
ax.text(prompt + int(dense["answer_end"]) / 2, -6, "answer", ha="center", va="bottom", color="#666666")
ax.text(prompt + (int(dense["answer_end"]) + 256) / 2, -6, "end-of-text padding", ha="center", va="bottom", color="#666666")
ax.set_xlabel("Canvas position (token)")
ax.set_ylabel("Denoising step")
ax.set_title("Dream-v0-Instruct-7B evaluated on GSM8K\nDense: every row is recomputed at every step", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=CHARCOAL, label="Recomputed"),
           Line2D([], [], marker="o", color="#999999", linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_dream_dense.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_dream_dense.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_dream_dense.png")

# %% dKV-Cache (refresh every 4 steps): full refreshes every 4 steps; in between, masked rows and
# just-committed rows are recomputed and the rest come from cache.
fig, ax = plt.subplots(figsize=(7.5, 5.6))
ax.imshow(dkv["active"], cmap=ListedColormap([CACHED, CORAL]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
position, step = commits(dkv)
ax.scatter(position, step, s=4, color=TEXT, linewidth=0, zorder=3)
ax.axvline(prompt - 0.5, color="#9a9a9a", linewidth=1.5)
ax.axvline(prompt + int(dkv["answer_end"]) - 0.5, color="#9a9a9a", linewidth=1, linestyle="--")
ax.text(prompt / 2, -6, "prompt", ha="center", va="bottom", color="#666666")
ax.text(prompt + int(dkv["answer_end"]) / 2, -6, "answer", ha="center", va="bottom", color="#666666")
ax.text(prompt + (int(dkv["answer_end"]) + 256) / 2, -6, "end-of-text padding", ha="center", va="bottom", color="#666666")
ax.set_xlabel("Canvas position (token)")
ax.set_ylabel("Denoising step")
ax.annotate("masked rows recomputed\nat every step", (235, 60), ha="center", va="center", color="white", fontweight="bold")
ax.annotate("full refresh every 4 steps", (110, 205), ha="center", va="center", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.set_title(f"Dream-v0-Instruct-7B evaluated on GSM8K\ndKV-Cache: recomputes {dkv['active'].mean():.0%} of the rows dense does", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=CORAL, label="Recomputed"), Patch(color=CACHED, label="Read from cache"),
           Line2D([], [], marker="o", color=TEXT, linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_dream_dkv_cache.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_dream_dkv_cache.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_dream_dkv_cache.png")

# %% Searched policy (searched #3): full refresh only every 32 steps; most masked rows reuse their
# cache for 16 steps, except the 8 likeliest to commit next and the neighbours of recent commits.
fig, ax = plt.subplots(figsize=(7.5, 5.6))
ax.imshow(searched["active"], cmap=ListedColormap([CACHED, TEAL]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
position, step = commits(searched)
ax.scatter(position, step, s=4, color=TEXT, linewidth=0, zorder=3)
ax.axvline(prompt - 0.5, color="#9a9a9a", linewidth=1.5)
ax.axvline(prompt + int(searched["answer_end"]) - 0.5, color="#9a9a9a", linewidth=1, linestyle="--")
ax.text(prompt / 2, -6, "prompt", ha="center", va="bottom", color="#666666")
ax.text(prompt + int(searched["answer_end"]) / 2, -6, "answer", ha="center", va="bottom", color="#666666")
ax.text(prompt + (int(searched["answer_end"]) + 256) / 2, -6, "end-of-text padding", ha="center", va="bottom", color="#666666")
ax.set_xlabel("Canvas position (token)")
ax.set_ylabel("Denoising step")
ax.annotate("the 4 likeliest end-of-text\nrows stay fresh", (190, 45), xytext=(232, 30), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("the 8 likeliest next tokens\nand neighbours of new\ncommits stay fresh", (236, 176), xytext=(232, 110), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("full refresh every 32 steps", (100, 192), xytext=(70, 222), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.set_title(f"Dream-v0-Instruct-7B evaluated on GSM8K\nSearched policy: recomputes {searched['active'].mean():.0%} of the rows dense does", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=TEAL, label="Recomputed"), Patch(color=CACHED, label="Read from cache"),
           Line2D([], [], marker="o", color=TEXT, linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_dream_searched.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_dream_searched.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_dream_searched.png")

# %% dKV-Cache and the searched policy side by side, one title and one legend.
# Each panel is drawn exactly as in its own figure above; only the shared model line moves to the figure title.
# Every text element 15% larger than in the single figures.
SCALE = 1.15
plt.rcParams["font.size"] = 11 * SCALE
fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.8))

ax = left
ax.imshow(dkv["active"], cmap=ListedColormap([CACHED, CORAL]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
position, step = commits(dkv)
ax.scatter(position, step, s=4, color=TEXT, linewidth=0, zorder=3)
ax.axvline(prompt - 0.5, color="#9a9a9a", linewidth=1.5)
ax.axvline(prompt + int(dkv["answer_end"]) - 0.5, color="#9a9a9a", linewidth=1, linestyle="--")
ax.text(prompt / 2, -6, "prompt", ha="center", va="bottom", color="#666666")
ax.text(prompt + int(dkv["answer_end"]) / 2, -6, "answer", ha="center", va="bottom", color="#666666")
ax.text(prompt + (int(dkv["answer_end"]) + 256) / 2, -6, "end-of-text padding", ha="center", va="bottom", color="#666666")
ax.set_xlabel("Token Position")
ax.set_ylabel("Denoising step")
ax.annotate("masked rows recomputed\nat every step", (235, 60), ha="center", va="center", color="white", fontweight="bold")
ax.annotate("full refresh every 4 steps", (110, 205), ha="center", va="center", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))

ax = right
ax.imshow(searched["active"], cmap=ListedColormap([CACHED, TEAL]), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
position, step = commits(searched)
ax.scatter(position, step, s=4, color=TEXT, linewidth=0, zorder=3)
ax.axvline(prompt - 0.5, color="#9a9a9a", linewidth=1.5)
ax.axvline(prompt + int(searched["answer_end"]) - 0.5, color="#9a9a9a", linewidth=1, linestyle="--")
ax.text(prompt / 2, -6, "prompt", ha="center", va="bottom", color="#666666")
ax.text(prompt + int(searched["answer_end"]) / 2, -6, "answer", ha="center", va="bottom", color="#666666")
ax.text(prompt + (int(searched["answer_end"]) + 256) / 2, -6, "end-of-text padding", ha="center", va="bottom", color="#666666")
ax.set_xlabel("Token Position")
ax.set_ylabel("Denoising step")
ax.annotate("the 4 likeliest end-of-text\nrows stay fresh", (190, 45), xytext=(232, 30), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("the 8 likeliest next tokens\nand neighbours of new\ncommits stay fresh", (236, 176), xytext=(232, 110), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("full refresh every 32 steps", (100, 192), xytext=(70, 222), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))

handles = [Patch(color=CORAL, label="Recomputed (dKV-Cache)"), Patch(color=TEAL, label="Recomputed (NSGA-II optimized)"),
           Patch(color=CACHED, label="Read from cache"),
           Line2D([], [], marker="o", color=TEXT, linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_dream_dkv_vs_searched.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_dream_dkv_vs_searched.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_dream_dkv_vs_searched.png")
plt.rcParams["font.size"] = 11

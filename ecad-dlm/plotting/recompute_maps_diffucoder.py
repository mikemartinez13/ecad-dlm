# Which rows each policy recomputes at every denoising step, on one HumanEval task (HumanEval/17).
# One figure per policy: dense, dKV-Cache, and the searched policy.
# Data: record_recompute_maps_diffucoder.py (one GPU run of DiffuCoder-7B-cpGRPO, run-4 audit settings).
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/recompute_maps_diffucoder.py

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

data = Path("/bigtemp/gqs7zr/ecad-dlm/results/recompute_maps/diffucoder")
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
ax.set_title("DiffuCoder-7B-cpGRPO evaluated on HumanEval\nDense: every row is recomputed at every step", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=CHARCOAL, label="Recomputed"),
           Line2D([], [], marker="o", color="#999999", linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_diffucoder_dense.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_diffucoder_dense.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_diffucoder_dense.png")

# %% dKV-Cache (refresh every 8 steps): full refreshes every 8 steps; in between, masked rows and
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
ax.annotate("masked rows\nrecomputed\nat every step", (330, 100), ha="center", va="center", color="white", fontweight="bold")
ax.annotate("full refresh every 8 steps", (120, 120), ha="center", va="center", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.set_title(f"DiffuCoder-7B-cpGRPO evaluated on HumanEval\ndKV-Cache: recomputes {dkv['active'].mean():.0%} of the rows dense does", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=CORAL, label="Recomputed"), Patch(color=CACHED, label="Read from cache"),
           Line2D([], [], marker="o", color=TEXT, linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_diffucoder_dkv_cache.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_diffucoder_dkv_cache.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_diffucoder_dkv_cache.png")

# %% Searched policy (run 4, best pass@1): full refresh every 64 steps, the prompt only every 128;
# masked rows reuse their cache for 8 steps, except the 20 likeliest to commit next and the neighbours of
# recent commits; padding rows reuse theirs for 128 steps; every row is recomputed in the last 8 steps.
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
ax.annotate("the 20 likeliest next tokens\nstay fresh", (279, 100), xytext=(20, 70), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("full refresh every 64 steps;\nthe prompt only every 128", (150, 128), xytext=(20, 165), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("every row recomputed\nin the last 8 steps", (120, 250), xytext=(20, 218), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.annotate("neighbours of\nnew commits\nstay fresh", (418, 118), xytext=(380, 218), color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))
ax.set_title(f"DiffuCoder-7B-cpGRPO evaluated on HumanEval\nSearched policy: recomputes {searched['active'].mean():.0%} of the rows dense does", loc="left", fontweight="bold", fontsize=12, pad=24)
handles = [Patch(color=TEAL, label="Recomputed"), Patch(color=CACHED, label="Read from cache"),
           Line2D([], [], marker="o", color=TEXT, linestyle="none", markersize=4, label="Token committed")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(out / "recompute_map_diffucoder_searched.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "recompute_map_diffucoder_searched.pdf", bbox_inches="tight")
print("saved", out / "recompute_map_diffucoder_searched.png")

# Learned vs hand-tuned and heuristic policies: measured speedup, with each policy's accuracy change.
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/speedup_bars.py

import json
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
plt.rcParams["ytick.color"] = "#222222"

TEAL = "#009e94"     # searched (ours)
CORAL = "#e4572e"    # dKV-Cache
GOLD = "#e8a317"     # dLLM-Cache
PLUM = "#7a5195"     # heuristic policies (our manual dKV variants)
CHARCOAL = "#3d3d3d" # dense
TEXT = "#222222"

out = Path(__file__).resolve().parents[2] / "results/plots"
out.mkdir(parents=True, exist_ok=True)

# %% Dream: speedup from the timing stage (batch 8, mean of 3 repeats), accuracy change on all
# 1,319 GSM8K test questions (flexible-extract).
dream_dir = Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_audit_top3_cs_v1")
dream_audit = json.loads((dream_dir / "audit.json").read_text())["gsm8k_test"]
dream_timing = json.loads((dream_dir / "timing.json").read_text())["speedup_per_repeat"]


def dream(name):
    return np.mean(dream_timing[name]), 100 * dream_audit[name]["quality"]["flexible_extract"]["delta"]


# Learned policies: keep the most accurate one (ties broken by speed).
dream_learned = {name: dream(name) for name in dream_timing if name.startswith("ga_")}
dream_accurate = max(dream_learned.values(), key=lambda v: (v[1], v[0]))

dream_bars = [
    ("Dense", 1.0, 0.0, CHARCOAL),
    ("dLLM-Cache", *dream("dllm_cache"), GOLD),
    ("dKV-Cache, refresh 4", *dream("dkv_decode_r4_un"), CORAL),
    ("Searched (ours)", *dream_accurate, TEAL),
]

# %% DiffuCoder: one job at batch 8 on the 96 audit tasks, base-test pass@1 change.
diffu = json.loads(Path("/bigtemp/gqs7zr/ecad-dlm/results/dlm_kv_policy/v4_hand_tuned_comparison/audit/audit.json").read_text())
rows = {row["policy"]: row for row in diffu["policies"]}


def diffu_bar(row):
    return row["measured_speedup"], 100 * (row["fail_to_pass"] - row["pass_to_fail"]) / 96


# Learned policies (run 3 and run 4): keep the most accurate one (ties broken by speed).
diffu_learned = [diffu_bar(r) for r in diffu["policies"] if r["kind"].startswith("run")]
diffu_accurate = max(diffu_learned, key=lambda v: (v[1], v[0]))

diffu_bars = [
    ("Dense", 1.0, 0.0, CHARCOAL),
    ("dKV-Cache, refresh 8", *diffu_bar(rows["dkv_reference_un"]), CORAL),
    ("Heuristic, depth 22", *diffu_bar(rows["depth_22_r8"]), PLUM),
    ("Heuristic, padding 16", *diffu_bar(rows["gene_padding_16"]), PLUM),
    ("Heuristic, refresh 256", *diffu_bar(rows["refresh_256_r4"]), PLUM),
    ("Searched (ours)", *diffu_accurate, TEAL),
]

from matplotlib.patches import Patch

# %% Dream figure: one horizontal bar per policy, fastest on top, accuracy change printed at the tip.
fig, ax = plt.subplots(figsize=(7, 3.4))
bars = sorted(dream_bars, key=lambda b: b[1])
y = np.arange(len(bars))
ax.barh(y, [b[1] for b in bars], height=0.68, color=[b[3] for b in bars], zorder=2)
for i, (name, speedup, change, color) in enumerate(bars):
    ax.annotate(f"{speedup:.2f}×", (speedup, i), xytext=(5, 0), textcoords="offset points", va="center", color=TEXT, fontweight="bold")
    if name != "Dense":
        ax.annotate(f"{change:+.1f} pts accuracy".replace("-", "−"), (speedup, i), xytext=(48, 0), textcoords="offset points",
                    va="center", color="#666666")
ax.set_yticks(y)
ax.set_yticklabels([b[0] for b in bars])
ax.tick_params(axis="y", length=0)
ax.axvline(1, color="#bbbbbb", linewidth=1, zorder=1)
ax.xaxis.grid(True, color="#ebebeb", zorder=0)
ax.set_xlabel("Measured speedup over dense (batch 8, A100 80GB)")
ax.set_xlim(0, 4.2)
ax.set_title("Dream-v0-Instruct-7B · GSM8K (1,319 questions)", loc="left", fontweight="bold", fontsize=12)

handles = [Patch(color=CHARCOAL, label="Dense"), Patch(color=CORAL, label="dKV-Cache"), Patch(color=GOLD, label="dLLM-Cache"),
           Patch(color=TEAL, label="Evolutionary search (ours)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(out / "speedup_bars_dream.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "speedup_bars_dream.pdf", bbox_inches="tight")
print("saved", out / "speedup_bars_dream.png")

# %% DiffuCoder figure
fig, ax = plt.subplots(figsize=(7, 4.0))
bars = sorted(diffu_bars, key=lambda b: b[1])
y = np.arange(len(bars))
ax.barh(y, [b[1] for b in bars], height=0.68, color=[b[3] for b in bars], zorder=2)
for i, (name, speedup, change, color) in enumerate(bars):
    ax.annotate(f"{speedup:.2f}×", (speedup, i), xytext=(5, 0), textcoords="offset points", va="center", color=TEXT, fontweight="bold")
    if name != "Dense":
        ax.annotate(f"{change:+.1f} pts pass@1".replace("-", "−"), (speedup, i), xytext=(48, 0), textcoords="offset points",
                    va="center", color="#666666")
ax.set_yticks(y)
ax.set_yticklabels([b[0] for b in bars])
ax.tick_params(axis="y", length=0)
ax.axvline(1, color="#bbbbbb", linewidth=1, zorder=1)
ax.xaxis.grid(True, color="#ebebeb", zorder=0)
ax.set_xlabel("Measured speedup over dense (batch 8, A100 80GB)")
ax.set_xlim(0, 7.0)
ax.set_title("DiffuCoder-7B-cpGRPO · HumanEval + MBPP (96 tasks)", loc="left", fontweight="bold", fontsize=12)

handles = [Patch(color=CHARCOAL, label="Dense"), Patch(color=CORAL, label="dKV-Cache"), Patch(color=PLUM, label="Heuristic policies"),
           Patch(color=TEAL, label="Evolutionary search (ours)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(out / "speedup_bars_diffucoder.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "speedup_bars_diffucoder.pdf", bbox_inches="tight")
print("saved", out / "speedup_bars_diffucoder.png")

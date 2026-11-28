# Measured speed vs accuracy, Dream and DiffuCoder side by side.
# Notebook style: run top to bottom, edit anything in place.
# Run from the repository root:
#   /u/gqs7zr/.conda/envs/ecad-dlm/bin/python ecad-dlm/plotting/pareto_measured.py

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
GOLD = "#e8a317"     # dLLM-Cache
PLUM = "#7a5195"     # heuristic policies (our manual dKV variants)
CHARCOAL = "#3d3d3d" # dense
TEXT = "#222222"

out = Path(__file__).resolve().parents[2] / "results/plots"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261116)

# %% Dream: accuracy change from the audit (all 1,319 GSM8K test questions, paired 95% CI),
# speedup from the timing stage (batch 8, mean of 3 repeats, same job as dense).
dream_dir = Path("/bigtemp/gqs7zr/ecad-dlm/results/dream_reasoning/dream_gsm8k_audit_top3_cs_v1")
dream_audit = json.loads((dream_dir / "audit.json").read_text())["gsm8k_test"]
dream_timing = json.loads((dream_dir / "timing.json").read_text())["speedup_per_repeat"]


def dream_point(name):
    q = dream_audit[name]["quality"]["flexible_extract"]
    low, high = q["paired_95_ci"]
    return np.mean(dream_timing[name]), 100 * q["delta"], 100 * low, 100 * high


dream_dense_accuracy = 100 * dream_audit["dllm_cache"]["quality"]["flexible_extract"]["dense"]
print(f"Dream dense flexible-extract accuracy: {dream_dense_accuracy:.2f}%")

# %% DiffuCoder: one job at batch 8 on the 96 audit tasks, base-test pass@1.
# The paired CI comes from bootstrapping the per-task changes (-1 lost, +1 gained, 0 otherwise).
diffu = json.loads(Path("/bigtemp/gqs7zr/ecad-dlm/results/dlm_kv_policy/v4_hand_tuned_comparison/audit/audit.json").read_text())
diffu_rows = {row["policy"]: row for row in diffu["policies"]}


def diffu_point(row):
    n = 96
    changes = np.array([-1] * row["pass_to_fail"] + [1] * row["fail_to_pass"] + [0] * (n - row["pass_to_fail"] - row["fail_to_pass"]))
    means = changes[rng.integers(n, size=(2000, n))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return row["measured_speedup"], 100 * changes.mean(), 100 * low, 100 * high


# Run 4's 16 survivors are 4 distinct programs (the entropy gene had no effect): group by outcome.
run4 = {}
for row in diffu["policies"]:
    if row["kind"].startswith("run4"):
        run4.setdefault((row["pass_to_fail"], row["fail_to_pass"]), []).append(row)
run4_points = []
for rows in run4.values():
    x, y, low, high = diffu_point(rows[0])
    run4_points.append((np.mean([r["measured_speedup"] for r in rows]), y, low, high))
print("DiffuCoder run 4 distinct programs:", [(round(p[0], 2), round(p[1], 1)) for p in run4_points])


# %% Pareto frontier helpers: points no other point beats on both speed and accuracy,
# drawn as a staircase with the region they dominate shaded.
def frontier(points):
    points = sorted(points, key=lambda p: (-p[0], -p[1]))
    keep, best = [], -np.inf
    for x, y in points:
        if y > best:
            keep.append((x, y))
            best = y
    return sorted(keep)


def staircase(ax, points, x0, y0, color, alpha, linestyle):
    pts = frontier(points)
    xs, ys = [x0], [pts[0][1]]
    for i, (x, y) in enumerate(pts):
        xs += [x, x]
        ys += [y, pts[i + 1][1] if i + 1 < len(pts) else y0]
    ax.fill(xs + [x0], ys + [y0], color=color, alpha=alpha, linewidth=0, zorder=0)
    ax.plot(xs, ys, color=color, linewidth=1.8, linestyle=linestyle, zorder=1)


def draw(ax, x, y, low, high, color, marker="o", size=9, hollow=False, bars=True):
    if bars:
        ax.errorbar(x, y, yerr=[[y - low], [high - y]], fmt="none", ecolor=color, elinewidth=1.4, capsize=3, alpha=0.6, zorder=2)
    ax.plot(x, y, marker=marker, markersize=size, color=color, markerfacecolor="white" if hollow else color,
            markeredgecolor=color if hollow else "white", markeredgewidth=2 if hollow else 1.5, linestyle="none", zorder=3)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# %% Left panel: Dream
dense = (1.0, 0.0)
dkv_un = dream_point("dkv_decode_r4_un")
dkv_right = dream_point("dkv_decode_r4_right")
dllm = dream_point("dllm_cache")
s1 = dream_point("ga_d2_r32_l1_t0_n2_w16_m8_split+recent_pad32_h1local")   # #1 and #2 produced identical outputs
s3 = dream_point("ga_d3_r32_l1_t0_n2_w16_m8_split+recent_pad32_h1local")

ax1.set_xlim(0.8, 2.8)
ax1.set_ylim(-5, 2)
staircase(ax1, [dense, dkv_un[:2], dkv_right[:2], dllm[:2], s1[:2], s3[:2]], 0.8, -5, TEAL, 0.10, "-")
staircase(ax1, [dense, dkv_un[:2], dkv_right[:2], dllm[:2]], 0.8, -5, "#9a9a9a", 0.16, "--")

ax1.axhline(0, color="#cccccc", linewidth=1, zorder=0)
ax1.plot(1, 0, marker="s", markersize=9, color=CHARCOAL, markeredgecolor="white", linestyle="none", zorder=3)
draw(ax1, *dkv_un, CORAL)
draw(ax1, *dkv_right, CORAL, hollow=True)
draw(ax1, *dllm, GOLD)
draw(ax1, *s1, TEAL)
draw(ax1, *s3, TEAL, marker="D", size=8)

ax1.annotate("Dense", (1, 0), xytext=(0, -18), textcoords="offset points", color=TEXT, ha="center")
ax1.annotate("dLLM-Cache", dllm[:2], xytext=(-8, 10), textcoords="offset points", color=TEXT, ha="right")
ax1.annotate("dKV-Cache\n(refresh 4)", dkv_un[:2], xytext=(12, -4), textcoords="offset points", color=TEXT, va="top")
ax1.annotate("Searched #1, #2", s1[:2], xytext=(-10, -14), textcoords="offset points", color=TEXT, ha="right")
ax1.annotate("Searched #3", s3[:2], xytext=(-10, 10), textcoords="offset points", color=TEXT, ha="right")

ax1.set_xlabel("Measured speedup over dense (batch 8)")
ax1.set_ylabel("Accuracy change vs dense (points)")
ax1.set_title("Dream-v0-Instruct-7B · GSM8K (1,319 questions)", loc="left", fontweight="bold", fontsize=12)

# %% Right panel: DiffuCoder
d_dense = (1.0, 0.0)
d_dkv = diffu_point(diffu_rows["dkv_reference"])
d_dkv_un = diffu_point(diffu_rows["dkv_reference_un"])
d_depth = diffu_point(diffu_rows["depth_22_r8"])
d_pad = diffu_point(diffu_rows["gene_padding_16"])
d_refresh = diffu_point(diffu_rows["refresh_256_r4"])
d_run3 = diffu_point(diffu_rows["ga_d2_r16_l1_t0_p128_n4_w8_m16_split_pad64_h0.5full"])
best = max(run4_points, key=lambda p: p[1])

ax2.set_xlim(0.8, 5.0)
ax2.set_ylim(-14, 16)
hand = [d_dense, d_dkv[:2], d_dkv_un[:2], d_depth[:2], d_pad[:2], d_refresh[:2]]
staircase(ax2, hand + [d_run3[:2]] + [p[:2] for p in run4_points], 0.8, -14, TEAL, 0.10, "-")
staircase(ax2, hand, 0.8, -14, "#9a9a9a", 0.16, "--")

ax2.axhline(0, color="#cccccc", linewidth=1, zorder=0)
ax2.plot(1, 0, marker="s", markersize=9, color=CHARCOAL, markeredgecolor="white", linestyle="none", zorder=3)
draw(ax2, *d_dkv, CORAL, hollow=True)
draw(ax2, *d_dkv_un, CORAL)
draw(ax2, *d_depth, PLUM)
draw(ax2, *d_pad, PLUM, marker="^", bars=False)
draw(ax2, *d_run3, TEAL, marker="D", size=8, hollow=True)
for p in run4_points:
    draw(ax2, *p, TEAL, bars=p is best)
# Refresh 256 sits far below the axis (-22.9 points): mark it on the bottom edge.
ax2.plot(d_refresh[0], -13.2, marker="v", markersize=9, color=PLUM, markeredgecolor="white", linestyle="none", zorder=3, clip_on=False)
ax2.annotate(f"Heuristic (refresh 256)\n{d_refresh[1]:.0f} points, off scale", (d_refresh[0], -13.2), xytext=(-10, 4),
             textcoords="offset points", color=TEXT, ha="right", va="bottom")

ax2.annotate("Dense", (1, 0), xytext=(0, 10), textcoords="offset points", color=TEXT, ha="center")
ax2.annotate("dKV-Cache\n(refresh 8)", d_dkv_un[:2], xytext=(-10, 10), textcoords="offset points", color=TEXT, ha="right")
ax2.annotate("Heuristic\n(depth 22, padding 16)", d_depth[:2], xytext=(10, 10), textcoords="offset points", color=TEXT)
ax2.annotate("Earlier search", d_run3[:2], xytext=(-10, -16), textcoords="offset points", color=TEXT, ha="right")
ax2.annotate("Searched\n(4 programs)", best[:2], xytext=(-12, 2), textcoords="offset points", color=TEXT, ha="right")

ax2.set_xlabel("Measured speedup over dense (batch 8)")
ax2.set_ylabel("pass@1 change vs dense (points)")
ax2.set_title("DiffuCoder-7B-cpGRPO · HumanEval + MBPP (96 tasks)", loc="left", fontweight="bold", fontsize=12)

# %% Legend (shared) and save
from matplotlib.lines import Line2D
handles = [
    Line2D([], [], marker="s", color=CHARCOAL, markeredgecolor="white", linestyle="none", markersize=9, label="Dense"),
    Line2D([], [], marker="o", color=CORAL, markeredgecolor="white", linestyle="none", markersize=9, label="dKV-Cache (open: earlier alignment)"),
    Line2D([], [], marker="o", color=GOLD, markeredgecolor="white", linestyle="none", markersize=9, label="dLLM-Cache"),
    Line2D([], [], marker="o", color=PLUM, markeredgecolor="white", linestyle="none", markersize=9, label="Heuristic policies"),
    Line2D([], [], marker="o", color=TEAL, markeredgecolor="white", linestyle="none", markersize=9, label="Evolutionary search (ours)"),
    Line2D([], [], color="#9a9a9a", linestyle="--", linewidth=1.8, label="Baseline frontier"),
    Line2D([], [], color=TEAL, linewidth=1.8, label="Frontier with search"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Evolutionary search finds faster policies at matched accuracy", x=0.06, y=0.995, ha="left", fontsize=15, fontweight="bold")
fig.text(0.06, 0.93, "Error bars: paired 95% bootstrap intervals on the accuracy change. Speedups measured on one A100 80GB, same job as dense.",
         color="#555555", fontsize=10)
plt.tight_layout(rect=(0, 0.1, 1, 0.91))
plt.savefig(out / "pareto_measured.png", dpi=300, bbox_inches="tight")
plt.savefig(out / "pareto_measured.pdf", bbox_inches="tight")
print("saved", out / "pareto_measured.png")

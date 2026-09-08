import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Output path
# -----------------------------
OUT_DIR = Path("reviewer2_revision/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Data
# -----------------------------
# (a) Ablation analysis
labels_a = ["no_bidir", "no_attn", "no_recon", "no_obs"]
means_a  = [0.9067, 0.8746, 0.9326, 0.4566]
std_a    = [0.0484, 0.0435, 0.0277, 0.0209]

# (b) Aggregation analysis
labels_b = ["max", "mean", "p90", "p95", "top5mean"]
means_b  = [0.8816, 0.9305, 0.9211, 0.9181, 0.9434]

# -----------------------------
# Figure
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=200)

# -------- Panel (a) --------
ax = axes[0]
x = np.arange(len(labels_a))
colors_a = ["#4C78A8", "#4C78A8", "#4C78A8", "#E45756"]

bars = ax.bar(
    x, means_a,
    yerr=std_a,
    capsize=6,
    color=colors_a,
    edgecolor="black",
    linewidth=0.8,
    error_kw={"elinewidth": 1.5, "capthick": 1.5}
)

ax.set_title("(a) Ablation Analysis", fontsize=18, pad=12)
ax.set_ylabel("F1-score", fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(labels_a, rotation=20)
ax.set_ylim(0.0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.5)

# Put labels ABOVE error bars so they do not overlap
for i, (bar, v, e) in enumerate(zip(bars, means_a, std_a)):
    # extra lift for first two columns
    extra = 0.028 if i in [0, 1] else 0.018
    y_text = min(v + e + extra, 1.03)
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y_text,
        f"{v:.4f}",
        ha="center",
        va="bottom",
        fontsize=14
    )

# -------- Panel (b) --------
ax = axes[1]
x = np.arange(len(labels_b))
colors_b = ["#76B7B2", "#76B7B2", "#76B7B2", "#76B7B2", "#54A24B"]

bars = ax.bar(
    x, means_b,
    color=colors_b,
    edgecolor="black",
    linewidth=0.8
)

ax.set_title("(b) Aggregation Analysis", fontsize=18, pad=12)
ax.set_ylabel("F1-score", fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(labels_b, rotation=20)
ax.set_ylim(0.0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.5)

for bar, v in zip(bars, means_b):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        min(v + 0.02, 1.03),
        f"{v:.4f}",
        ha="center",
        va="bottom",
        fontsize=14
    )

plt.tight_layout()

png_path = OUT_DIR / "fig3_reviewer2_results.png"
pdf_path = OUT_DIR / "fig3_reviewer2_results.pdf"

plt.savefig(png_path, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.close()

print(f"SAVED: {png_path}")
print(f"SAVED: {pdf_path}")

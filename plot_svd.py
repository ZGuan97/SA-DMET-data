import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use("Agg")

# JCTC style settings
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial"],
    "font.size": 10,
    "axes.linewidth": 1.0,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "black",
})

# SVD singular values from SVD_analysis.md (sorted ascending)
labels = [
    "AE active orbital vs Fe LOs",
    "AE active orbital vs Fe AOs",
]
sv_data = [
    sorted([0.99131423, 0.98952603, 0.98668128, 0.98109814, 0.97668571, 0.32516565, 0.30043155]),
    sorted([0.99869602, 0.99857711, 0.99659512, 0.9853822,  0.97995486, 0.62894031, 0.6093865]),
]

indices = list(range(1, len(sv_data[0]) + 1))

fig, ax = plt.subplots(figsize=(3.37, 2.5))

colors = ["#1f77b4", "#d62728"]
markers = ["_", "_"]
rms_values = []

for vals, label, color, marker in zip(sv_data, labels, colors, markers):
    ax.plot(indices, vals, color=color, marker=marker, markersize=10,
            markeredgewidth=2.0, linestyle="none", label=label)
    rms = np.sqrt(np.mean(np.array(vals)**2))
    rms_values.append(rms)
    print(f"{label}: RMS = {rms:.6f}")

# Add RMS dashed lines
for rms, color, label in zip(rms_values, colors, labels):
    ax.axhline(y=rms, color=color, linestyle="--", linewidth=1.0, alpha=0.7)

ax.set_xlabel("Index")
ax.set_ylabel("Singular Value")
ax.set_xticks(indices)
ax.set_ylim(0, 1.05)
ax.legend(loc="lower right", fontsize=8)

fig.tight_layout()
import os

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svd_singular_values.png")
fig.savefig(out, dpi=600, bbox_inches="tight", format="png")
print(f"Saved to {out}")

#!/usr/bin/env python3
"""Plot field macro-F1 of every augmentation strategy in every training seed.

Reads results/field_results_by_seed.csv and writes figures/field_macro_f1_by_seed.png.
Usage: python scripts/plot_field_results.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["vit_base", "continued_no_aug", "uniform", "inverse_frequency",
        "class_only", "proposed_pair_aware", "random_pool_matched"]
LABELS = ["ViT-base", "Continued\nno-aug.", "Uniform", "Inverse-\nfrequency",
          "Class-only", "Proposed", "Random-pool\nmatched"]
SEEDS = {42: ("o", "#2a6fc4"), 123: ("s", "#e2731c"), 2026: ("^", "#6a3d9a")}

data = pd.read_csv(ROOT / "results" / "field_results_by_seed.csv")
fig, ax = plt.subplots(figsize=(11, 5))
for x, arm in enumerate(ARMS):
    values = data[data["arm"] == arm]["macro_f1"] * 100
    ax.plot([x, x], [values.min(), values.max()], color="#9aa69e", linewidth=2, zorder=1)
    ax.plot([x - 0.3, x + 0.3], [values.mean()] * 2, color="#17201a", linewidth=1.5, zorder=2)
for offset, (seed, (marker, color)) in zip((-0.2, 0.0, 0.2), SEEDS.items()):
    rows = data[data["seed"] == seed].set_index("arm").loc[ARMS]
    ax.scatter([x + offset for x in range(len(ARMS))], rows["macro_f1"] * 100,
               marker=marker, s=90, color=color, edgecolor="white", zorder=3, label=f"Seed {seed}")
ax.axvspan(4.5, 5.5, color="#e6f1e9", zorder=0)
ax.set_xticks(range(len(ARMS)), LABELS)
ax.set_ylabel("Field macro-F1 (%)")
ax.set_ylim(70, 100)
ax.grid(axis="y", color="#d9dfdb")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_title("Field macro-F1 by strategy and training seed (58,707 field images per model)\n"
             "vertical line = range across seeds, short bar = mean", fontsize=11)
ax.legend(frameon=False, ncols=3, loc="lower left")
fig.tight_layout()
out = ROOT / "figures" / "field_macro_f1_by_seed.png"
fig.savefig(out, dpi=200)
print("saved", out)

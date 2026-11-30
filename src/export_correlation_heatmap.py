"""Generate a clean Spearman rank correlation heatmap for numeric/ordinal/binary features."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(r"C:\Users\shopu\LeadSight")
DATA_PATH = REPO_DIR / "data" / "processed" / "LeadSight_Modeling_Dataset.csv"
OUT_PNG = REPO_DIR / "docs" / "figures" / "spearman_correlation_heatmap.png"

COLS = [
    ("Elevated_Lead", "Elevated Lead (>=5)"),
    ("child_age_months", "Child Age (mo)"),
    ("mother_education_ord", "Mother Education"),
    ("sleeping_rooms_capped", "Sleeping Rooms"),
    ("pica_freq_ord", "Pica (Soil/Paint)"),
    ("contact_surma_ord", "Surma (Kohl) Use"),
    ("nearby_battery_any", "Nearby Battery (Any)"),
    ("nearby_lead_count", "Nearby Workshops (Count)"),
    ("contact_battery_any", "Contact Battery Job"),
    ("contact_lead_count", "Contact Risk Jobs (Count)"),
    ("log_S_Lead", "Lab Soil Lead (log)"),
]

df = pd.read_csv(DATA_PATH, low_memory=False)
col_keys = [c[0] for c in COLS]
labels = [c[1] for c in COLS]

corr = df[col_keys].corr(method="spearman").values

fig, ax = plt.subplots(figsize=(10, 8.5), dpi=200)
im = ax.imshow(corr, cmap="RdBu_r", vmin=-0.5, vmax=0.5)

ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
ax.set_yticklabels(labels, fontsize=9)

for i in range(len(labels)):
    for j in range(len(labels)):
        val = corr[i, j]
        txt_color = "white" if abs(val) > 0.30 else "#0F172A"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Spearman Rank Correlation (ρ)", fontsize=10)
ax.set_title("LeadSight — Spearman Correlation Matrix (MICS 2025, n = 10,622)", fontsize=12, fontweight="bold", pad=14)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
print(f"Saved heatmap: {OUT_PNG}")

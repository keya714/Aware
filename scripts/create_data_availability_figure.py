from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "clarkson2_30day_model" / "outputs" / "final_clean_dataset" / "user_30day_report.csv"
OUT = ROOT / "clarkson2_30day_model" / "figures" / "data_availability_30day_cutoff.png"

df = pd.read_csv(DATA)
bins = [0, 30, 90, 180, 365, 730, float("inf")]
labels = ["<30", "30-90", "90-180", "180-365", "365-730", ">730"]
counts = pd.cut(df["available_days"], bins=bins, labels=labels, right=False).value_counts().reindex(labels)

fig, ax = plt.subplots(figsize=(10, 5.2))
colors = ["#d95f02"] + ["#386cb0"] * (len(labels) - 1)
bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.8)
for bar, value in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.7, str(int(value)), ha="center", va="bottom", fontsize=11)

ax.axvline(0.5, color="#d95f02", linestyle="--", linewidth=1.8)
ax.text(0.58, ax.get_ylim()[1] * 0.92, "30-day enrollment cutoff", color="#d95f02", fontsize=11, fontweight="bold")
ax.text(0.98, 0.94, f"{int((df.available_days >= 30).sum())}/100 users have ≥30 days",
        transform=ax.transAxes, ha="right", va="top", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f5f7fa", edgecolor="#b8c2cc"))
ax.set_title("Per-user data availability supports a 30-day enrollment period", fontsize=14, fontweight="bold")
ax.set_xlabel("Available observation span from each user's first recorded event (days)")
ax.set_ylabel("Number of users")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT, dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT}")

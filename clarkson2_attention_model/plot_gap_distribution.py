from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

def main():
    report = pd.read_csv(RESULTS / "session_boundary_by_user.csv", dtype={"user_id": str})
    eligible = set(pd.read_csv(ROOT / "clarkson2_preprocessing" / "outputs" / "final_clean_dataset" / "eligible_users.txt", header=None, names=["user_id"], dtype=str).user_id)
    report["modeling_subset"] = report.user_id.isin(eligible)
    # 30-day bins make the long-gap distribution readable while retaining the full 0-600 day range.
    upper = max(600, int(np.ceil(report.largest_gap_days.max() / 30.0) * 30))
    bins = np.arange(0, upper + 30, 30)
    labels = [f"{int(bins[i])}-{int(bins[i+1]-1)}" for i in range(len(bins)-1)]
    counts_all, _ = np.histogram(report.largest_gap_days, bins=bins)
    counts_model, _ = np.histogram(report.loc[report.modeling_subset, "largest_gap_days"], bins=bins)
    counts = pd.DataFrame({"gap_bin_days": labels, "all_100_users": counts_all, "modeling_94_users": counts_model})
    counts.to_csv(RESULTS / "maximum_gap_distribution.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    for ax, values, title, color in [
        (axes[0], report.largest_gap_days, "All 100 users", "#386cb0"),
        (axes[1], report.loc[report.modeling_subset, "largest_gap_days"], "94-user modeling subset", "#f0027f"),
    ]:
        n = len(values)
        over = int((values >= 180).sum())
        ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=0.8)
        ax.axvspan(180, upper, color="#555555", alpha=0.08, label="At least 180 days")
        ax.axvline(180, color="black", linestyle="--", linewidth=1.4)
        ax.text(0.99, 0.92, f"n = {n} users\n≥180 days: {over} ({over/n:.0%})",
                transform=ax.transAxes, ha="right", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb"))
        heights, edges = np.histogram(values, bins=bins)
        for count, left, right in zip(heights, edges[:-1], edges[1:]):
            if count:
                ax.text((left + right) / 2, count + 0.35, str(int(count)), ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Number of users")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left")
    axes[1].set_xlabel("Largest gap between consecutive recorded timestamps (days)")
    axes[1].set_xlim(0, upper)
    axes[1].set_xticks(np.arange(0, upper + 1, 60))
    fig.suptitle("How much inactivity separates users' recorded sessions?", fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.5, 0.955, "Each bar counts users by their largest timestamp gap; the shaded region marks gaps of 180 days or more.",
             ha="center", va="top", fontsize=10, color="#444444")
    fig.subplots_adjust(top=0.86, bottom=0.10, hspace=0.24, left=0.07, right=0.98)
    fig.savefig(FIGURES / "maximum_gap_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(counts.to_string(index=False))
    print(f"Saved {FIGURES / 'maximum_gap_distribution.png'}")

if __name__ == "__main__":
    main()

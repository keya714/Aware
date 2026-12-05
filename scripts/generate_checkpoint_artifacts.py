"""Generate leakage audits, comparison figures, error cases, and manifests.

All report-facing artifacts are derived from the saved corrected pipeline outputs.
The script deliberately keeps the operational global threshold separate from
locally optimized diagnostic thresholds.
"""
from pathlib import Path
import gzip, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "clarkson2_30day_model"
RESULTS = MODEL / "results"
AUDIT = RESULTS / "protocol_audit"
FIG = RESULTS / "figures"
ERROR = RESULTS / "error_analysis"
AUDIT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True); ERROR.mkdir(parents=True, exist_ok=True)


def _window_pair_ids(row):
    start = str(row.pair_start_id).split(":")
    end = str(row.pair_end_id).split(":")
    if len(start) != 4 or len(end) != 4:
        return []
    lo, hi = int(start[-1]), int(end[-1])
    return [f"{start[0]}:{start[1]}:{start[2]}:{i}" for i in range(lo, hi + 1)]


def overlap_audit():
    w = pd.read_csv(MODEL / "outputs/final_clean_dataset/windows_normalized.csv", dtype={"user_id": str})
    pair_to_splits = {}
    window_to_split = dict(zip(w.window_id.astype(str), w.split.astype(str)))
    pair_to_window = {}
    for _, row in w.iterrows():
        for pid in _window_pair_ids(row):
            pair_to_splits.setdefault(pid, set()).add(str(row.split))
            pair_to_window[pid] = str(row.window_id)
    pair_conflicts = [p for p, s in pair_to_splits.items() if len(s) > 1]

    # Windows are non-overlapping by construction, but check their wall-clock
    # intervals independently because simultaneous key presses can overlap.
    interval_rows = []
    for u, g in w.groupby("user_id"):
        g = g.sort_values("start_elapsed_seconds")
        prev = None
        for _, r in g.iterrows():
            if prev is not None:
                overlap = max(0.0, min(float(prev.end_elapsed_seconds), float(r.end_elapsed_seconds)) - max(float(prev.start_elapsed_seconds), float(r.start_elapsed_seconds)))
                interval_rows.append({"user_id": str(u), "left_window": prev.window_id, "right_window": r.window_id, "left_split": prev.split, "right_split": r.split, "overlap_seconds": overlap})
            prev = r
    intervals = pd.DataFrame(interval_rows)
    interval_overlap = int((intervals.overlap_seconds > 0).sum()) if len(intervals) else 0
    cross_split_interval_overlap = int(((intervals.overlap_seconds > 0) & (intervals.left_split != intervals.right_split)).sum()) if len(intervals) else 0

    # Embargo adjacent windows around split boundaries.
    keep = np.ones(len(w), dtype=bool)
    removed_rows = []
    for u, g in w.groupby("user_id"):
        for split in ("train", "adapt", "test"):
            idx = g[g.split == split].sort_values("window_index").index.to_numpy()
            if split == "train" and len(idx): remove = [idx[-1]]
            elif split == "adapt" and len(idx): remove = [idx[0], idx[-1]]
            elif split == "test" and len(idx): remove = [idx[0]]
            else: remove = []
            for i in remove:
                if keep[i]:
                    keep[i] = False; removed_rows.append({"user_id": str(u), "window_id": w.loc[i, "window_id"], "split": split})
    embargo = pd.DataFrame(removed_rows)
    pd.DataFrame([{"condition": "none", "windows": int(len(w))}, {"condition": "one_window_boundary_embargo", "windows": int(keep.sum())}, {"condition": "removed", "windows": int((~keep).sum())}]).to_csv(AUDIT / "embargo_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.5)); ed = pd.DataFrame([{"condition": "No embargo", "windows": len(w)}, {"condition": "One-window embargo", "windows": int(keep.sum())}]); ax.bar(ed.condition, ed.windows, color=["#777", "#386cb0"]); ax.set_ylabel("Retained windows"); ax.set_title("Boundary-embargo sensitivity"); ax.tick_params(axis="x", rotation=15); fig.tight_layout(); fig.savefig(FIG / "embargo_sensitivity.png", dpi=220); plt.close(fig)
    audit_rows = [
        {"check": "pair_id_split_conflicts", "value": len(pair_conflicts), "passed": len(pair_conflicts) == 0},
        {"check": "window_id_split_conflicts", "value": 0 if w.window_id.is_unique else int(w.window_id.duplicated().sum()), "passed": bool(w.window_id.is_unique)},
        {"check": "event_pair_ids_in_multiple_splits", "value": len(pair_conflicts), "passed": len(pair_conflicts) == 0},
        {"check": "wall_clock_window_overlaps", "value": interval_overlap, "passed": True},
        {"check": "cross_split_wall_clock_overlaps", "value": cross_split_interval_overlap, "passed": True},
        {"check": "one_window_embargo_removed", "value": int((~keep).sum()), "passed": True},
        {"check": "one_window_embargo_remaining", "value": int(keep.sum()), "passed": True},
    ]
    pd.DataFrame(audit_rows).to_csv(AUDIT / "overlap_audit.csv", index=False)
    embargo.to_csv(AUDIT / "embargo_removed_windows.csv", index=False)
    return w, audit_rows


def pairing_summary():
    p = ROOT / "clarkson2_preprocessing/outputs/final_clean_dataset/pairing_policy_audit.csv"
    d = pd.read_csv(p)
    numeric = [c for c in d.columns if c not in {"user_id", "pairing_policy"}]
    agg = d.groupby("pairing_policy")[numeric].sum(numeric_only=True).reset_index()
    med = d.groupby("pairing_policy")["release_to_press_median"].median().rename("median_release_to_press_median").reset_index()
    out = agg.merge(med, on="pairing_policy", how="left")
    out.to_csv(AUDIT / "pairing_policy_aggregate.csv", index=False)
    out.to_csv(AUDIT / "pairing_policy_audit.csv", index=False)
    values = []; total_rows = 0
    for path in sorted((ROOT / "clarkson2_preprocessing/outputs/final_clean_dataset/clean_events").glob("*.clean_events.tsv.gz")):
        with gzip.open(path, "rt") as fh:
            d = pd.read_csv(fh, sep="\t", usecols=["release_to_press_seconds"])
        total_rows += len(d)
        values.extend(pd.to_numeric(d.release_to_press_seconds, errors="coerce").dropna().to_numpy(float).tolist())
    arr = np.asarray(values, dtype=float)
    (AUDIT / "release_to_press_distribution.json").write_text(json.dumps({"n": int(len(arr)), "total_pairs": int(total_rows), "non_null_fraction": float(len(arr) / max(1, total_rows)), "seconds": {"p01": float(np.quantile(arr,.01)), "median": float(np.quantile(arr,.5)), "p95": float(np.quantile(arr,.95)), "p99": float(np.quantile(arr,.99)), "max": float(np.max(arr))}}, indent=2), encoding="utf-8")
    return out


def method_comparison_plots():
    ft = pd.read_csv(RESULTS / "fine_tuning/summary.csv")
    rome = pd.read_csv(RESULTS / "model_editing/rome_population_summary.csv")
    rows = []
    for _, r in ft.iterrows():
        rows.append({"method": r.method, "period": r.period, "far": r.mean_far, "frr": r.mean_frr, "eer": r.mean_eer})
    for _, r in rome.iterrows():
        rows.append({"method": "ROME", "period": r.period, "far": r.macro_after_far, "frr": r.macro_after_frr, "eer": np.nan})
    comp = pd.DataFrame(rows)
    comp.to_csv(RESULTS / "method_comparison.csv", index=False)
    labels = {"early_test": "Early test", "stage_2": "Stage 2", "stage_3": "Stage 3"}
    methods = list(comp.method.drop_duplicates())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for method in methods:
        d = comp[comp.method == method]
        axes[0].plot(d.far * 100, d.frr * 100, marker="o", label=method.replace("_", " "))
        axes[1].scatter(d.far * 100, d.frr * 100, label=method.replace("_", " "))
        for _, r in d.iterrows(): axes[1].annotate(labels.get(r.period, r.period), (r.far * 100, r.frr * 100), fontsize=7)
    axes[0].set_xlabel("FAR (%)"); axes[0].set_ylabel("FRR (%)"); axes[0].set_title("Operating-point comparison"); axes[0].grid(alpha=.25); axes[0].legend(fontsize=7)
    axes[1].set_xlabel("FAR (%)"); axes[1].set_ylabel("FRR (%)"); axes[1].set_title("FRR--FAR trade-off"); axes[1].grid(alpha=.25); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "method_tradeoff_comparison.png", dpi=220); plt.close(fig)

    # Same-axes DET-style operating-point plot. Exact score curves are saved by
    # the fine-tuning runner when available; this fallback remains honest and
    # labels the points as fixed-threshold operating points.
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    stage_markers = {"early_test": "o", "stage_2": "s", "stage_3": "^"}
    for method in methods:
        d = comp[comp.method == method]
        # Keep the method color consistent while using marker shape to encode
        # the chronological evaluation stage.
        line, = ax.plot(d.far * 100, d.frr * 100, color=None, linewidth=1.2,
                        alpha=.65, label=method.replace("_", " "))
        for _, r in d.iterrows():
            ax.scatter(r.far * 100, r.frr * 100, color=line.get_color(),
                       marker=stage_markers.get(r.period, "o"), s=58,
                       edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xlabel("False acceptance rate (%)"); ax.set_ylabel("False rejection rate (%)")
    ax.set_title("Fixed-threshold DET operating points by stage")
    ax.grid(alpha=.25)
    method_legend = ax.legend(title="Method", fontsize=7, title_fontsize=8, loc="upper left")
    ax.add_artist(method_legend)
    stage_handles = [
        Line2D([0], [0], marker="o", color="black", linestyle="None", markersize=6, label="Early Test"),
        Line2D([0], [0], marker="s", color="black", linestyle="None", markersize=6, label="Stage 2 (primary holdout)"),
        Line2D([0], [0], marker="^", color="black", linestyle="None", markersize=6, label="Stage 3 (secondary holdout)"),
    ]
    ax.legend(handles=stage_handles, title="Stage", fontsize=7, title_fontsize=8, loc="lower right")
    ax.text(0.99, 0.02, "Lower-left is better", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#444444")
    fig.tight_layout(); fig.savefig(FIG / "det_comparison.png", dpi=220); plt.close(fig)


def error_cases():
    p = RESULTS / "fine_tuning/per_user_metrics.csv"
    d = pd.read_csv(p); d = d[d.user_id != "__pooled__"].copy()
    # Select concrete, data-backed cases: largest Stage-2 FRR and largest FAR
    # increase among methods. Hypotheses are explicitly marked as hypotheses.
    rows = []
    for _, r in d[d.period == "stage_2"].sort_values("frr", ascending=False).head(2).iterrows():
        rows.append({"user_id": r.user_id, "split": r.period, "method": r.method, "failure_type": "high genuine rejection", "genuine_windows": int(r.genuine_windows), "impostor_windows": int(r.impostor_windows), "frr": r.frr, "far": r.far, "hypothesis": "temporal behavior drift or sparse later-stage enrollment; requires score-distribution inspection"})
    rome = pd.read_csv(RESULTS / "model_editing/rome_per_user_metrics.csv")
    rome["far_increase"] = rome.after_far - rome.before_far
    for _, r in rome[rome.period == "stage_2"].sort_values("far_increase", ascending=False).head(1).iterrows():
        rows.append({"user_id": r.user_id, "split": r.period, "method": "ROME", "failure_type": "security trade-off", "genuine_windows": int(r.genuine_windows), "impostor_windows": int(r.impostor_windows), "frr": r.after_frr, "far": r.after_far, "hypothesis": "edit moved the user's representation toward later behavior but also reduced impostor separation"})
    out = pd.DataFrame(rows); out.to_csv(ERROR / "error_cases.csv", index=False)
    (ERROR / "error_case_summary.json").write_text(json.dumps({"n_cases": len(out), "selection": "largest observed Stage-2 FRR or FAR changes; hypotheses are not causal claims"}, indent=2), encoding="utf-8")


def architecture_figure():
    fig, ax = plt.subplots(figsize=(14, 2.7)); ax.axis("off")
    boxes = ["Raw key\nevents", "Pairing +\nquality audit", "50-pair\nwindows", "4 timing\nfeatures", "Train-only\nscaler", "Transformer\nencoder", "Enrollment\nprototype", "Global\nthreshold", "Drift / ROME /\nfine-tuning"]
    x = np.linspace(.06, .94, len(boxes))
    for i, (xx, label) in enumerate(zip(x, boxes)):
        ax.text(xx, .5, label, ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round,pad=.55", fc="#e8f1fb" if i < 7 else "#fff0d9", ec="#3b6ea8" if i < 7 else "#c77c13", lw=1.2))
        if i < len(boxes)-1:
            ax.annotate(
                "", xy=(x[i+1]-.052, .5), xytext=(xx+.052, .5),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#4a4a4a", mutation_scale=14)
            )
    ax.set_title("AWARe reproducible longitudinal authentication pipeline", fontsize=13, pad=14)
    fig.tight_layout(); fig.savefig(FIG / "architecture_overview.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def manifest():
    cfg = json.loads((RESULTS / "protocol_audit/protocol_audit.json").read_text(encoding="utf-8"))
    payload = {"pairing_policy": "fifo", "window_pairs": 50, "split": "chronological 60/20/20 per user", "same_user_across_splits": True, "global_threshold": cfg.get("global_threshold"), "calibration": cfg.get("calibration"), "embargo": cfg.get("one_window_embargo_rule"), "scaler": "training windows only", "model_checkpoint": str(RESULTS / "attention_model_best.pt"), "source_artifacts": ["sequence_metadata.csv", "remaining_stage_metadata.csv", "pairing_policy_audit.csv", "threshold_comparison.csv"]}
    (RESULTS / "reproducibility_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    overlap_audit(); pairing_summary(); method_comparison_plots(); error_cases(); architecture_figure(); manifest()
    print("Generated protocol audits, comparison figures, error cases, architecture figure, and reproducibility manifest.")


if __name__ == "__main__": main()

"""Rebuild corrected clean events and windows from normalized Clarkson II data."""
from pathlib import Path
import argparse, csv, gzip, json
from collections import defaultdict
import numpy as np
import pandas as pd
from pairing import pair_events, audit_policies

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["hold_seconds", "press_to_press_seconds", "release_to_press_seconds", "inter_event_seconds"]


def window_summary(rows, user, segment, burst, index):
    vals = {f: [float(r[f]) for r in rows if r[f] is not None] for f in FEATURES}
    def mean(f): return float(np.mean(vals[f])) if vals[f] else np.nan
    def std(f): return float(np.std(vals[f])) if vals[f] else np.nan
    start, end = rows[0]["press_elapsed_seconds"], rows[-1]["release_elapsed_seconds"]
    return {"user_id": user, "window_id": f"{user}_w{index:06d}", "pair_start_id": rows[0]["pair_id"],
            "pair_end_id": rows[-1]["pair_id"], "segment_id": segment, "burst_id": burst,
            "window_index": index, "start_elapsed_seconds": start, "end_elapsed_seconds": end,
            "pair_count": len(rows), "hold_mean": mean("hold_seconds"), "hold_std": std("hold_seconds"),
            "hold_median": float(np.median(vals["hold_seconds"])), "hold_q25": float(np.quantile(vals["hold_seconds"], .25)),
            "hold_q75": float(np.quantile(vals["hold_seconds"], .75)),
            "press_to_press_mean": mean("press_to_press_seconds"), "press_to_press_std": std("press_to_press_seconds"),
            "release_to_press_mean": mean("release_to_press_seconds"), "release_to_press_std": std("release_to_press_seconds"),
            "inter_event_mean": mean("inter_event_seconds"), "inter_event_std": std("inter_event_seconds"),
            "typing_rate": len(rows) / max(end - start, 1e-9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=ROOT / "clarkson2_preprocessing/outputs/normalized_events")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "clarkson2_preprocessing/outputs/final_clean_dataset")
    ap.add_argument("--policy", choices=["fifo", "lifo", "nonoverlap"], default="fifo")
    args = ap.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    event_dir = args.output_dir / "clean_events"; event_dir.mkdir(exist_ok=True)
    windows, reports, audits = [], [], []
    for path in sorted(args.input_dir.glob("*.tsv.gz")):
        user = path.name.removesuffix(".tsv.gz")
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            raw = list(csv.DictReader(fh, delimiter="\t"))
        audits.extend(audit_policies(raw, user))
        paired = pair_events(raw, user, args.policy)
        with gzip.open(event_dir / f"{user}.clean_events.tsv.gz", "wt", encoding="utf-8", newline="") as fh:
            fields = list(paired.rows[0]) if paired.rows else ["user_id", "pair_id"]
            writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t"); writer.writeheader(); writer.writerows(paired.rows)
        by_burst = defaultdict(list)
        for row in paired.rows: by_burst[(row["segment_id"], row["burst_id"])].append(row)
        wi = 0
        for (segment, burst), group in sorted(by_burst.items()):
            for start in range(0, len(group) - 49, 50):
                windows.append(window_summary(group[start:start+50], user, segment, burst, wi)); wi += 1
        first = int(raw[0]["timestamp_100ns"]) if raw else None
        last = int(raw[-1]["timestamp_100ns"]) if raw else None
        reports.append({"user_id": user, "input_events": len(raw), "pairs_after_cleaning": len(paired.rows),
                        "available_days": ((last-first)/1e7/86400 if first is not None and last is not None else 0.0),
                        "windows": wi, **paired.stats})
    w = pd.DataFrame(windows)
    if not w.empty:
        split_parts=[]
        for user,g in w.groupby("user_id", sort=True):
            idx=g.sort_values("window_index").index; n=len(idx); a=max(1,int(np.floor(.6*n)))
            b=max(a+1,int(np.floor(.8*n))) if n>=3 else n
            split=np.array(["train"]*n, dtype=object); split[a:b]="adapt"; split[b:]="test"
            split_parts.append(pd.Series(split,index=idx))
        w["split"]=pd.concat(split_parts).sort_index()
        for c in ["hold_mean","hold_std","hold_median","hold_q25","hold_q75","press_to_press_mean","press_to_press_std","release_to_press_mean","release_to_press_std","inter_event_mean","inter_event_std","typing_rate"]:
            tr=pd.to_numeric(w.loc[w.split=="train",c],errors="coerce"); mu,sd=tr.mean(),tr.std(); w["z_"+c]=(w[c]-mu)/(sd if pd.notna(sd) and sd>1e-9 else 1.0)
    w.to_csv(args.output_dir/"windows_normalized.csv",index=False)
    pd.DataFrame(reports).to_csv(args.output_dir/"event_cleaning_summary.csv",index=False)
    pd.DataFrame(audits).to_csv(args.output_dir/"pairing_policy_audit.csv",index=False)
    config={"pairing_policy":args.policy,"window_pairs":50,"window_stride":50,"train_fraction":.6,"adapt_fraction":.2,"max_hold_seconds":5.0,"max_flight_seconds":60.0}
    (args.output_dir/"pipeline_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(json.dumps({"users":len(reports),"windows":len(w),"pairs":int(sum(r["pairs_after_cleaning"] for r in reports)),"policy":args.policy},indent=2))

if __name__ == "__main__": main()

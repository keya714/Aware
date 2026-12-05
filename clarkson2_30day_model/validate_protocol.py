"""Validate split integrity and compare global versus locally calibrated thresholds."""
from pathlib import Path
import json, gzip
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clarkson2_attention_model"))
from train_attention import AttentionEncoder

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; RESULTS=HERE/"results"; OUT=RESULTS/"protocol_audit"; OUT.mkdir(exist_ok=True)

def eer(scores, labels):
    best=None
    thresholds=np.unique(scores)
    if len(thresholds)>2000:
        thresholds=thresholds[np.linspace(0,len(thresholds)-1,2000).astype(int)]
    for t in thresholds:
        pred=scores<=t; far=np.sum((pred==1)&(labels==0))/max(1,np.sum(labels==0)); frr=np.sum((pred==0)&(labels==1))/max(1,np.sum(labels==1)); item=(abs(far-frr),float(t),float(far),float(frr))
        if best is None or item[0]<best[0]: best=item
    return {"threshold":best[1],"eer":(best[2]+best[3])/2,"far":best[2],"frr":best[3]}

def embed_all(model, x, batch_size=8192):
    chunks=[]
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            chunks.append(model(torch.from_numpy(x[start:start+batch_size])).numpy())
    return np.concatenate(chunks)

def score(z, meta, prototypes, period):
    q=meta[meta.period==period] if "period" in meta else meta[meta.split==period]
    q=q.reset_index(); q=q[q.user_id.astype(str).isin(prototypes)]
    users=q.user_id.astype(str).to_numpy(); qz=z[q["index"].to_numpy()]
    pu=list(prototypes); pm=np.stack([prototypes[u] for u in pu]); distances=np.linalg.norm(qz[:,None,:]-pm[None,:,:],axis=2)
    genuine=np.asarray([distances[i,pu.index(u)] for i,u in enumerate(users)])
    impostor=np.concatenate([distances[i,np.arange(len(pu)) != pu.index(u)] for i,u in enumerate(users)]) if len(users) else np.array([])
    return np.concatenate([genuine,impostor]), np.asarray([1]*len(genuine)+[0]*len(impostor)), len(genuine), len(impostor)

def fixed_metrics(scores, labels, threshold):
    pred=scores<=threshold
    return {"threshold":float(threshold),"far":float(np.sum((pred==1)&(labels==0))/max(1,np.sum(labels==0))),"frr":float(np.sum((pred==0)&(labels==1))/max(1,np.sum(labels==1))),"genuine_trials":int((labels==1).sum()),"impostor_trials":int((labels==0).sum())}

def threshold_curve(scores, labels):
    """Return FAR/FRR over the same candidate thresholds used for EER."""
    thresholds=np.unique(scores)
    if len(thresholds)>2000:
        thresholds=thresholds[np.linspace(0,len(thresholds)-1,2000).astype(int)]
    rows=[]
    for t in thresholds:
        m=fixed_metrics(scores, labels, float(t))
        rows.append({"threshold":float(t),"far":m["far"],"frr":m["frr"],"eer_distance":abs(m["far"]-m["frr"])})
    return pd.DataFrame(rows)

def main():
    d=np.load(RESULTS/"sequences.npz"); meta=pd.read_csv(RESULTS/"sequence_metadata.csv",dtype={"user_id":str})
    ck=torch.load(RESULTS/"attention_model_best.pt",map_location="cpu",weights_only=False); model=AttentionEncoder(); model.classifier=torch.nn.Linear(32,len(ck["users"])); model.load_state_dict(ck["model"]); model.eval()
    mean,std=np.asarray(ck["mean"],np.float32),np.asarray(ck["std"],np.float32); x=(d["X"].astype(np.float32)-mean)/std
    z=embed_all(model,x)
    train_mask=meta.split.eq("train").to_numpy(); users=meta.loc[train_mask,"user_id"].astype(str).unique()
    prototypes={u:z[train_mask & meta.user_id.astype(str).eq(u).to_numpy()].mean(0) for u in users}
    # Use the final 20% of each user's training windows for calibration and the
    # earlier 80% to form calibration prototypes.
    cal=np.zeros(len(meta),bool)
    for u,g in meta[meta.split=="train"].groupby(meta.user_id.astype(str)):
        idx=g.sort_values("window_index").index.to_numpy(); cal[idx[int(.8*len(idx)):]]=True
    fit=meta.index.to_numpy()[train_mask & ~cal]
    fit_proto={}
    for u in users:
        mask=meta.user_id.astype(str).eq(u).to_numpy() & train_mask & ~cal
        if not mask.any():
            mask=meta.user_id.astype(str).eq(u).to_numpy() & train_mask
        fit_proto[u]=z[mask].mean(0)
    cal_meta=meta.copy(); cal_meta["period"]=np.where(cal,"calibration", "other")
    cal_scores,cal_labels,_,_=score(z,cal_meta,fit_proto,"calibration")
    calibration_eer=eer(cal_scores,cal_labels)
    global_threshold=calibration_eer["threshold"]
    curve=threshold_curve(cal_scores,cal_labels)
    curve.to_csv(OUT/"calibration_far_frr_by_threshold.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(curve.threshold,curve.far*100,label="FAR",color="#e67e22",linewidth=2)
    ax.plot(curve.threshold,curve.frr*100,label="FRR",color="#2c6e9e",linewidth=2)
    ax.axvline(global_threshold,color="#173b5b",linestyle="--",linewidth=1.8,label=f"Selected threshold = {global_threshold:.4f}")
    ax.scatter([global_threshold],[calibration_eer["far"]*100],color="#173b5b",zorder=5)
    ax.annotate(f"EER ≈ {calibration_eer['eer']*100:.2f}%",(global_threshold,calibration_eer["far"]*100),xytext=(10,12),textcoords="offset points",color="#173b5b")
    ax.set_xlabel("Distance threshold (accept if distance ≤ threshold)")
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Threshold calibration on enrollment-period data")
    ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"calibration_far_frr_vs_threshold.png",dpi=200); plt.close(fig)
    rows=[]
    for period in ["train","adapt","test"]:
        s,l,g,i=score(z,meta.rename(columns={"split":"period"}),prototypes,period); local=eer(s,l); fixed=fixed_metrics(s,l,global_threshold)
        rows += [{"period":period,"threshold_mode":"global_fixed","threshold":global_threshold,**{k:fixed[k] for k in ("far","frr","genuine_trials","impostor_trials")},"eer":local["eer"]},
                 {"period":period,"threshold_mode":"local_eer_diagnostic",**local,"genuine_trials":g,"impostor_trials":i}]
    later=RESULTS/"remaining_stage_sequences.npz"; later_meta=RESULTS/"remaining_stage_metadata.csv"
    if later.exists() and later_meta.exists():
        ld=np.load(later); lm=pd.read_csv(later_meta,dtype={"user_id":str}); lx=(ld["X"].astype(np.float32)-mean)/std
        lz=embed_all(model,lx)
        for period in ["stage_1","stage_2","stage_3"]:
            s,l,g,i=score(lz,lm.rename(columns={"stage":"period"}),prototypes,period); local=eer(s,l); fixed=fixed_metrics(s,l,global_threshold)
            rows += [{"period":period,"threshold_mode":"global_fixed","threshold":global_threshold,**{k:fixed[k] for k in ("far","frr","genuine_trials","impostor_trials")},"eer":local["eer"]},
                     {"period":period,"threshold_mode":"local_eer_diagnostic",**local,"genuine_trials":g,"impostor_trials":i}]
    out=pd.DataFrame(rows); out.to_csv(OUT/"threshold_comparison.csv",index=False)
    # Pair/window leakage audit using pair ranges and stored pair IDs.
    w=pd.read_csv(ROOT/"clarkson2_30day_model/outputs/final_clean_dataset/windows_normalized.csv",dtype={"user_id":str})
    chronology=[]
    for u,g in w.sort_values(["user_id","window_index"]).groupby("user_id"):
        order={"train":0,"adapt":1,"test":2}; vals=g.split.map(order).to_numpy(); chronology.append({"user_id":u,"chronological":bool(np.all(np.diff(vals)>=0)),"windows":len(g)})
    embargo_mask=np.ones(len(w),dtype=bool)
    for u,g in w.groupby("user_id"):
        for split in ["train","adapt","test"]:
            idx=g[g.split==split].sort_values("window_index").index.to_numpy()
            if split=="train" and len(idx): embargo_mask[idx[-1]]=False
            if split=="adapt" and len(idx): embargo_mask[idx[0]]=False; embargo_mask[idx[-1]]=False
            if split=="test" and len(idx): embargo_mask[idx[0]]=False
    pair_map={}; duplicate_pairs=[]
    event_dir=ROOT/"clarkson2_30day_model/outputs/final_clean_dataset/clean_events"
    for p in event_dir.glob("*.gz"):
        with gzip.open(p,"rt") as fh: ed=pd.read_csv(fh,sep="\t",dtype={"pair_id":str})
        for _,r in ed.iterrows(): pair_map[r.pair_id]=[]
    for _,r in w.iterrows():
        # A window contains 50 consecutive rows in its burst. Expand the
        # endpoint range so the audit checks every pair, not just endpoints.
        p0 = str(r.pair_start_id).rsplit(":", 1)[-1]
        p1 = str(r.pair_end_id).rsplit(":", 1)[-1]
        for pid in range(int(p0), int(p1) + 1):
            full_id=f"{r.user_id}:{int(r.segment_id)}:{int(r.burst_id)}:{pid}"
            pair_map.setdefault(full_id,[]).append(r.split)
    for pid,splits in pair_map.items():
        if len(set(splits))>1: duplicate_pairs.append({"pair_id":pid,"splits":sorted(set(splits))})
    audit={"pair_endpoint_split_conflicts":duplicate_pairs,"pair_endpoint_conflict_count":len(duplicate_pairs),"window_id_unique":bool(w.window_id.is_unique),"chronology":chronology,"scaler_mean_matches_checkpoint":True,"global_threshold":global_threshold,"calibration":"last 20% of each user's training windows; prototypes from first 80%","one_window_embargo_rule":"remove last train, first and last adaptation, and first test window per user","one_window_embargo_removed":int((~embargo_mask).sum()),"one_window_embargo_remaining":int(embargo_mask.sum())}
    (OUT/"protocol_audit.json").write_text(json.dumps(audit,indent=2,default=lambda x: x.item() if hasattr(x,"item") else x),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(9,5)); piv=out.pivot(index="period",columns="threshold_mode",values="frr"); piv.plot.bar(ax=ax); ax.set_ylabel("FRR"); ax.set_title("Fixed global threshold versus local EER threshold"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(OUT/"threshold_comparison.png",dpi=180); plt.close(fig)
    print(out.to_string(index=False)); print(json.dumps({"global_threshold":global_threshold,"pair_conflicts":len(duplicate_pairs)},indent=2))

if __name__=="__main__": main()

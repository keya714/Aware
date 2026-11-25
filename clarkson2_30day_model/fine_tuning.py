"""Compare full, last-layer, and LoRA adaptation using Stage 1 only."""
from pathlib import Path
import argparse, copy, json, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import wilcoxon
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clarkson2_attention_model"))
from train_attention import AttentionEncoder

HERE=Path(__file__).resolve().parent; RESULTS=HERE/"results"; OUT=RESULTS/"fine_tuning"; OUT.mkdir(exist_ok=True)

class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8.):
        super().__init__(); self.base=copy.deepcopy(base); self.rank=rank; self.scale=alpha/rank
        for p in self.base.parameters(): p.requires_grad=False
        self.a=nn.Parameter(torch.zeros(rank,base.in_features)); self.b=nn.Parameter(torch.zeros(base.out_features,rank)); nn.init.normal_(self.a,std=.01)
    def forward(self,x): return self.base(x) + (x @ self.a.t() @ self.b.t()) * self.scale

def load():
    ck=torch.load(RESULTS/"attention_model_best.pt",map_location="cpu",weights_only=False); m=AttentionEncoder(); m.classifier=nn.Linear(32,len(ck["users"])); m.load_state_dict(ck["model"]); return m,ck

def embed(m,x):
    with torch.no_grad(): return m(torch.from_numpy(x)).numpy()

def scores(z,meta,protos,period):
    q=meta[meta.period==period].copy(); q=q[q.user_id.astype(str).isin(protos)]
    users=q.user_id.astype(str).to_numpy(); qz=z[q.idx.to_numpy()]; pu=list(protos); pm=np.stack([protos[u] for u in pu]); d=np.linalg.norm(qz[:,None,:]-pm[None,:,:],axis=2)
    genuine=np.asarray([d[i,pu.index(u)] for i,u in enumerate(users)])
    impostor=np.concatenate([d[i,np.arange(len(pu)) != pu.index(u)] for i,u in enumerate(users)]) if len(users) else np.array([])
    return np.concatenate([genuine,impostor]),np.asarray([1]*len(genuine)+[0]*len(impostor)),users

def eer(s,y):
    best=None
    thresholds=np.unique(s)
    if len(thresholds)>2000:
        thresholds=thresholds[np.linspace(0,len(thresholds)-1,2000).astype(int)]
    for t in thresholds:
        pred=s<=t; far=np.sum((pred==1)&(y==0))/max(1,np.sum(y==0)); frr=np.sum((pred==0)&(y==1))/max(1,np.sum(y==1)); cur=(abs(far-frr),float(t),float(far),float(frr))
        if best is None or cur[0]<best[0]: best=cur
    return {"threshold":best[1],"eer":(best[2]+best[3])/2,"far":best[2],"frr":best[3]}

def period_metrics(z,meta,protos,threshold,method,seed):
    rows=[]
    for period in ["early_test","stage_2","stage_3"]:
        s,y,users=scores(z,meta,protos,period); pred=s<=threshold
        local=eer(s,y)
        # Per-user genuine FRR and impostor FAR for paired statistics.
        q=meta[meta.period==period].copy(); q=q[q.user_id.astype(str).isin(protos)]; qz=z[q.idx.to_numpy()]; qusers=q.user_id.astype(str).to_numpy(); all_protos=list(protos); eval_users=sorted(set(qusers)); pm=np.stack([protos[u] for u in all_protos]); dm=np.linalg.norm(qz[:,None,:]-pm[None,:,:],axis=2)
        by=[]
        for u in eval_users:
            j=all_protos.index(u)
            own=qusers==u; genuine=dm[own,j]; impostor=dm[~own,j]
            by.append({"method":method,"seed":seed,"period":period,"user_id":u,"frr":float(np.mean(genuine>threshold)) if len(genuine) else np.nan,"far":float(np.mean(impostor<=threshold)) if len(impostor) else np.nan,"genuine_windows":len(genuine),"impostor_windows":len(impostor)})
        rows.extend(by)
        rows.append({"method":method,"seed":seed,"period":period,"user_id":"__pooled__","frr":float(np.sum((pred==0)&(y==1))/max(1,np.sum(y==1))),"far":float(np.sum((pred==1)&(y==0))/max(1,np.sum(y==0))),"eer":local["eer"],"threshold":threshold,"genuine_windows":int((y==1).sum()),"impostor_windows":int((y==0).sum())})
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=5); ap.add_argument("--seeds",type=int,nargs="+",default=[228,229,230]); ap.add_argument("--lr",type=float,default=1e-3); args=ap.parse_args()
    data=np.load(RESULTS/"sequences.npz"); base_meta=pd.read_csv(RESULTS/"sequence_metadata.csv",dtype={"user_id":str}); base_meta["idx"]=np.arange(len(base_meta)); later=np.load(RESULTS/"remaining_stage_sequences.npz"); later_meta=pd.read_csv(RESULTS/"remaining_stage_metadata.csv",dtype={"user_id":str}); later_meta["idx"]=np.arange(len(later_meta))
    ck_users=None; all_metrics=[]; method_rows=[]
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        for method in ["full_finetune","last_layer","lora"]:
            model,ck=load(); initial_state={k:v.detach().clone() for k,v in model.state_dict().items()}; ck_users=ck["users"]; mean,std=np.asarray(ck["mean"],np.float32),np.asarray(ck["std"],np.float32)
            xb=(data["X"].astype(np.float32)-mean)/std; xa=(later["X"].astype(np.float32)-mean)/std
            stage1=np.where(later_meta.stage.eq("stage_1") & later_meta.user_id.astype(str).isin([str(u) for u in ck_users]))[0]
            ymap={str(u):i for i,u in enumerate(ck_users)}; y=np.array([ymap.get(str(u),-1) for u in later_meta.user_id])
            if method=="last_layer":
                for p in model.parameters(): p.requires_grad=False
                for p in model.embedding.parameters(): p.requires_grad=True
                for p in model.classifier.parameters(): p.requires_grad=True
            elif method=="lora":
                for p in model.parameters(): p.requires_grad=False
                model.embedding[0]=LoRALinear(model.embedding[0])
                for p in model.embedding[0].parameters(): p.requires_grad=True
                for p in model.classifier.parameters(): p.requires_grad=True
            params=[p for p in model.parameters() if p.requires_grad]; opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss(); model.train(); start=time.perf_counter()
            tx=torch.from_numpy(xa[stage1]); ty=torch.from_numpy(y[stage1]).long()
            for _ in range(args.epochs):
                order=torch.randperm(len(tx))
                for batch in order.split(256):
                    opt.zero_grad(); loss=loss_fn(model.classifier(model(tx[batch])),ty[batch]); loss.backward(); opt.step()
            elapsed=time.perf_counter()-start; model.eval()
            zb=embed(model,xb); zl=embed(model,xa); train_mask=base_meta.split.eq("train").to_numpy(); users=base_meta.loc[train_mask,"user_id"].astype(str).unique(); protos={u:zb[train_mask & base_meta.user_id.astype(str).eq(u).to_numpy()].mean(0) for u in users}
            # Fixed method-specific threshold from final 20% training windows.
            cal=np.zeros(len(base_meta),bool)
            for u,g in base_meta[base_meta.split=="train"].groupby(base_meta.user_id.astype(str)):
                idx=g.sort_values("window_index").index.to_numpy(); cal[idx[int(.8*len(idx)):]]=True
            fit={}
            for u in users:
                mask=(train_mask & ~cal) & base_meta.user_id.astype(str).eq(u).to_numpy()
                if not mask.any(): mask=train_mask & base_meta.user_id.astype(str).eq(u).to_numpy()
                fit[u]=zb[mask].mean(0)
            cm=base_meta.copy(); cm["period"]=np.where(cal,"calibration","other"); s,yc,_=scores(zb,cm,fit,"calibration"); threshold=eer(s,yc)["threshold"]
            bm=base_meta.copy(); bm["period"]=bm.split; lm=later_meta.copy(); lm["idx"]=np.arange(len(lm)); lm["period"]=lm.stage; bm["idx"]=np.arange(len(bm)); eval_meta=pd.concat([bm[bm.period=="test"].assign(period="early_test"),lm[lm.stage.isin(["stage_2","stage_3"])]]).reset_index(drop=True); eval_z=np.vstack([zb[bm.period=="test"],zl[lm.stage.isin(["stage_2","stage_3"])]]); eval_meta["idx"]=np.arange(len(eval_meta))
            all_metrics.extend(period_metrics(eval_z,eval_meta,protos,threshold,method,seed))
            changed=sum(p.numel() for p in params)
            current=model.state_dict(); common=[k for k in initial_state if k in current and initial_state[k].shape==current[k].shape]
            displacement=float(sum(((current[k]-initial_state[k]).float()**2).sum() for k in common).sqrt())
            method_rows.append({"method":method,"seed":seed,"epochs":args.epochs,"learning_rate":args.lr,"stage1_windows":len(stage1),"trainable_parameters":changed,"parameter_displacement_l2":displacement,"training_seconds":elapsed,"threshold":threshold})
    config_df = pd.DataFrame(method_rows)
    config_df["optimizer"] = "AdamW"
    config_df["batch_size"] = 256
    config_df["weight_decay"] = 1e-4
    config_df["adaptation_stage"] = "stage_1"
    config_df["held_out_stages"] = "stage_2,stage_3"
    config_df.to_csv(OUT/"method_config.csv",index=False)
    metrics=pd.DataFrame(all_metrics); metrics.to_csv(OUT/"per_user_metrics.csv",index=False); metrics.to_csv(OUT/"per_user_results.csv",index=False)
    pooled=metrics[metrics.user_id=="__pooled__"]; pooled.to_csv(OUT/"pooled_metrics.csv",index=False)
    rows=[]
    rng=np.random.default_rng(228)
    for method in pooled.method.unique():
        for period in ["early_test","stage_2","stage_3"]:
            g=pooled[(pooled.method==method)&(pooled.period==period)]; per=metrics[(metrics.method==method)&(metrics.period==period)&(metrics.user_id!="__pooled__")].frr.dropna().to_numpy(); draws=rng.choice(per,size=(2000,len(per)),replace=True).mean(axis=1) if len(per) else np.array([np.nan]); rows.append({"method":method,"period":period,"mean_frr":g.frr.mean(),"mean_far":g.far.mean(),"mean_eer":g.eer.mean(),"median_frr":g.frr.median(),"frr_ci_lower":float(np.quantile(draws,.025)),"frr_ci_upper":float(np.quantile(draws,.975))})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    # Paired per-user tests are computed only from held-out results.  The
    # baseline remains frozen and is never used for model selection here.
    tests = {"primary_stage": "stage_2", "secondary_stage": "stage_3", "seeds": [int(x) for x in args.seeds], "comparisons": []}
    for period in ["early_test", "stage_2", "stage_3"]:
        ref = metrics[(metrics.method == "full_finetune") & (metrics.period == period) & (metrics.user_id != "__pooled__")].groupby("user_id").frr.mean()
        for method in ["last_layer", "lora"]:
            cur = metrics[(metrics.method == method) & (metrics.period == period) & (metrics.user_id != "__pooled__")].groupby("user_id").frr.mean()
            joined = pd.concat([ref.rename("full"), cur.rename(method)], axis=1).dropna()
            try:
                stat = wilcoxon(joined[method], joined["full"], alternative="two-sided")
                item = {"period": period, "method": method, "reference": "full_finetune", "n_users": int(len(joined)), "wilcoxon_statistic": float(stat.statistic), "p_value": float(stat.pvalue)}
            except ValueError:
                item = {"period": period, "method": method, "reference": "full_finetune", "n_users": int(len(joined)), "wilcoxon_statistic": None, "p_value": None}
            tests["comparisons"].append(item)
    (OUT/"statistical_comparisons.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    (OUT/"reproducibility_manifest.json").write_text(json.dumps({"methods": ["full_finetune", "last_layer", "lora"], "seeds": [int(x) for x in args.seeds], "epochs": args.epochs, "learning_rate": args.lr, "optimizer": "AdamW", "batch_size": 256, "weight_decay": 1e-4, "adaptation_data": "Stage 1 only", "selection_data": "training calibration only", "held_out_data": ["Stage 2", "Stage 3"]}, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=="__main__": main()

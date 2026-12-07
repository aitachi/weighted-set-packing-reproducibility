import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from networks import GoalRank, Typed, tensors

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
DEVICE="cuda"
ROOT=Path("neural")
ROOT.mkdir(exist_ok=True)


def reset(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def atomic(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,allow_nan=False))
    temp.replace(path)


def source(name, dataset):
    path=ROOT/(name+".pt")
    if path.exists():
        return
    start=time.perf_counter()
    reset(914)
    goal=name.startswith("controlled_goal")
    model=(GoalRank() if goal else Typed()).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=0.0005)
    families=["MILP","SETCOVER","MIS","MVC"]
    if goal:
        families.remove("MIS")
    if name=="controlled_goal_loto_noMVC":
        families.remove("MVC")
    pools={f:[r for r in dataset if r["split"]=="source" and r["family"]==f and
              (name!="typed_sparse" or r["id"].endswith("_0.2"))] for f in families}
    losses=[]
    for step in range(300):
        f=families[step%len(families)]
        rows=random.sample(pools[f],8)
        a,p,v,y=tensors(rows,DEVICE)
        if goal or name=="typed_naive":
            loss=F.binary_cross_entropy_with_logits(model(a,p,v),y)
        else:
            mask=torch.rand_like(y)<.25
            mask[:,0]=True
            noisy=v.masked_fill(mask.unsqueeze(-1),0)
            z=model.encode(a,p,noisy)
            z2=model.encode(a,p,v.masked_fill((torch.rand_like(y)<.25).unsqueeze(-1),0))
            similarity=F.normalize(z,dim=-1) @ F.normalize(z2,dim=-1).transpose(1,2) / .15
            ids=torch.arange(y.shape[1],device=DEVICE).expand(y.shape[0],-1)
            loss=F.mse_loss(model.recon(z)[mask],v[mask]) + .1*F.cross_entropy(similarity.transpose(1,2),ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    temp=path.with_suffix(".tmp")
    torch.save(model.state_dict(),temp)
    temp.replace(path)
    atomic(ROOT/(name+".json"),dict(steps=300,seed=914,source_ids={f:[r["id"] for r in rows] for f,rows in pools.items()},losses=losses,wall_s=time.perf_counter()-start))


def relation(p,arm):
    if arm=="srr_off":
        return torch.zeros_like(p)
    if arm=="wrong_relation":
        return p.roll((1,1),(1,2))
    return p


def decode(r,scores,begin):
    a=np.asarray(r["a"],dtype=bool)
    w=np.asarray(r["w"])
    order=np.argsort(-scores,kind="stable")
    if r["family"]=="OR_SCP":
        def cover(order):
            covered=np.zeros(a.shape[1],bool)
            selected=[]
            for i in order:
                if (a[i] & ~covered).any():
                    selected.append(int(i))
                    covered |= a[i]
                if covered.all():
                    break
            assert covered.all()
            return selected
        def result(mode,selected):
            assert a[selected].any(0).all()
            return dict(decoder=mode,selected=selected,objective=int(w[selected].sum()),e2e_s=time.perf_counter()-begin)
        best=cover(order)
        rows=[result("greedy",best)]
        for i in sorted(best,key=lambda j:-w[j]):
            smaller=[j for j in best if j!=i]
            if smaller and a[smaller].any(0).all():
                best=smaller
        rows.append(result("repair",best))
        cost=int(w[best].sum())
        rng=np.random.default_rng(int(r["sha256"][:8],16))
        while time.perf_counter()-begin < .015:
            trial=cover(np.argsort(-(scores+rng.gumbel(size=len(w))),kind="stable"))
            if w[trial].sum()<cost:
                best,cost=trial,int(w[trial].sum())
        rows.append(result("search15ms",best))
        return rows
    if r["family"] in ("MIS","MCLP"):
        if r["family"]=="MCLP":
            chosen=order[:3].tolist()
            obj=int(a[chosen].any(0).sum())
        else:
            pair=np.asarray(r["pair"])
            chosen=[]
            for i in order:
                if not pair[i,chosen].any():
                    chosen.append(int(i))
            obj=int(w[chosen].sum())
        return [dict(decoder="greedy",selected=chosen,objective=obj,e2e_s=time.perf_counter()-begin)]
    conflicts=(a.astype(np.int16)@a.T)>0
    def fill(sequence,initial=()):
        taken=list(initial)
        blocked=conflicts[taken].any(0) if taken else np.zeros(len(w),bool)
        for i in sequence:
            if not blocked[i]:
                taken.append(int(i))
                blocked |= conflicts[i]
        return taken
    def record(mode,chosen):
        assert not (a[chosen].sum(0)>1).any()
        return dict(decoder=mode,selected=chosen,objective=int(w[chosen].sum()),e2e_s=time.perf_counter()-begin)
    chosen=fill(order)
    records=[record("greedy",chosen)]
    best=chosen
    best_obj=int(w[best].sum())
    for i in chosen:
        keep=[j for j in chosen if j!=i]
        trial=fill([j for j in order if j!=i],keep)
        val=int(w[trial].sum())
        if val>best_obj:
            best,best_obj=trial,val
    records.append(record("repair",best))
    # The total anytime deadline includes feature construction, inference and validation.
    # A greedy incumbent is always available; expose any deadline overrun explicitly.
    rng=np.random.default_rng(int(r["sha256"][:8],16))
    while time.perf_counter()-begin < .015:
        trial=fill(np.argsort(-(scores+rng.gumbel(size=len(w))),kind="stable"))
        val=int(w[trial].sum())
        if val>best_obj:
            best,best_obj=trial,val
    records.append(record("search15ms",best))
    return records


def evaluate(model,records,arm):
    model.eval()
    raw=[]
    with torch.no_grad():
        for r in records:
            torch.cuda.synchronize()
            start=time.perf_counter()
            a,p,v,_=tensors([r],DEVICE)
            scores=model(a,relation(p,arm),v)[0].cpu().numpy()
            decoded=decode(r,scores,start)
            raw.append(dict(id=r["id"],sha256=r.get("sha256"),scores=scores.tolist(),solutions=decoded))
    return raw


def fit(family,arm,k,seed,pool,test):
    key=f"{family}_{arm}_k{k}_s{seed}"
    path=ROOT/(key+".json")
    if path.exists():
        return
    start=time.perf_counter()
    ids=np.random.default_rng(seed+2400).permutation(len(pool))[:k]
    rows=[pool[i] for i in ids]
    reset(seed+812)
    is_goal=arm.startswith("goal") or arm.startswith("controlled")
    model=(GoalRank(arm=="goal_full") if is_goal else Typed()).cuda()
    src={"tofr_full":"typed_full","srr_off":"typed_full","wrong_relation":"typed_full",
         "cda_off":"typed_sparse","naive_multitask":"typed_naive","controlled_full":"controlled_goal_loto_full",
         "controlled_removed":"controlled_goal_loto_noMVC"}.get(arm)
    if src:
        model.load_state_dict(torch.load(ROOT/(src+".pt"),weights_only=True))
    reset(seed+388)
    model.head.reset_parameters()
    if not is_goal:
        for param in model.parameters():
            param.requires_grad_(False)
        model.row.requires_grad_(True)
        model.head.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0005)
    a,p,v,y=tensors(rows,DEVICE)
    p=relation(p,arm)
    losses=[]
    # Every shot is presented equally often. Identical minibatch schedules across arms.
    for epoch in range(6):
        for idx in torch.randperm(k,device=DEVICE).split(8):
            pred=model(a[idx],p[idx],v[idx])
            loss=F.binary_cross_entropy_with_logits(pred,y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    adapt_s=time.perf_counter()-start
    raw=evaluate(model,test,arm)
    torch.save(model.state_dict(),ROOT/(key+".pt"))
    atomic(path,dict(family=family,arm=arm,k=k,seed=seed,support=[r["id"] for r in rows],steps=len(losses),
                     losses=losses,adapt_s=adapt_s,wall_s=time.perf_counter()-start,raw=raw))
    print(key,round(time.perf_counter()-start,2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["sources","main","ablation","removal","cover"])
    args=parser.parse_args()
    aux=json.loads(Path("source_training.json").read_text())
    if args.stage=="sources":
        for name in ("typed_full","typed_sparse","typed_naive"):
            source(name,aux)
        return
    if args.stage=="removal":
        for name in ("controlled_goal_loto_full","controlled_goal_loto_noMVC"):
            source(name,aux)
    if args.stage=="cover":
        records=json.loads(Path("cover.json").read_text())
        pool=[r for r in records if r["split"]=="support"]
        test=[r for r in records if r["split"]=="test"]
        for seed in range(8):
            for arm in ("goal_full","goal_scratch","tofr_full","tofr_scratch"):
                fit("OR_SCP",arm,16,seed,pool,test)
        return
    for family in (("MIS","MCLP") if args.stage=="removal" else ("CA","RAP")):
        records=([r for r in aux if r["family"]==family] if args.stage=="removal" else
                 [json.loads(p.read_text()) for p in sorted(Path("packing_data").glob(family+"_*.json"))])
        pool=[r for r in records if r["split"]=="support"]
        test=[r for r in records if r["split"]=="test"]
        assert len(pool)==128 and all(r["label"] is not None for r in pool)
        arms={"main":["tofr_full","tofr_scratch","goal_full","goal_scratch"],
              "ablation":["srr_off","cda_off","naive_multitask","wrong_relation"],
              "removal":["controlled_full","controlled_removed","goal_scratch"]}[args.stage]
        for k in ((16,8,64) if args.stage=="main" else (16,)):
            for seed in range(8):
                for arm in arms:
                    fit(family,arm,k,seed,pool,test)

if __name__=="__main__":
    main()


"""Validation-selected adaptation and deterministic, independently checked decoding."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from networks import GoalRank, Typed, tensors
from train_eval import atomic, reset, relation

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
OUT=Path("validation_runs")
OUT.mkdir(exist_ok=True)


def decode(data, score=None):
    a=np.array(data["a"],dtype=np.int16)
    conflicts=(a@a.T)>0
    w=np.asarray(data["w"])
    if score is None:
        score=w / np.sqrt(np.maximum(1,conflicts.sum(1)))
    order=np.argsort(-score,kind="stable")
    def fill(seq,initial=()):
        selected=list(initial)
        blocked=conflicts[selected].any(0) if selected else np.zeros(len(w),bool)
        for i in seq:
            if not blocked[i]:
                selected.append(int(i))
                blocked |= conflicts[i]
        return selected
    start=time.perf_counter()
    greedy=fill(order)
    best=greedy
    for i in greedy:
        trial=fill(order[order!=i],[j for j in greedy if j!=i])
        if w[trial].sum()>w[best].sum():
            best=trial
    repair=best
    rng=np.random.default_rng(int(data["sha256"][:8],16))
    # Equal proposal count across rankers. Standardize scale before noise.
    score=(score-score.mean())/max(float(score.std()),1e-7)
    for _ in range(32):
        trial=fill(np.argsort(-(score+rng.gumbel(size=len(w))),kind="stable"))
        if w[trial].sum()>w[best].sum():
            best=trial
    for s in (greedy,repair,best):
        assert (a[s].sum(0)<=1).all()
    return dict(selected=[greedy,repair,best],value=[int(w[s].sum()) for s in (greedy,repair,best)],
                decode_s=time.perf_counter()-start)


@torch.no_grad()
def evaluate(model, records, arm=""):
    if model is not None:
        model.eval()
    output=[]
    for r in records:
        torch.cuda.synchronize()
        start=time.perf_counter()
        if model is None:
            scores=None
        else:
            # The feature constructor sees no labels or solver outcomes.
            blind=dict(a=r["a"],w=r.get("feature_values",r["w"]),label=None)
            a,p,v,_=tensors([blind],"cuda")
            scores=model(a,relation(p,arm),v)[0].cpu().numpy()
            assert np.isfinite(scores).all()
        scored=time.perf_counter()
        d=decode(r,scores)
        output.append(dict(id=r["id"],sha256=r["sha256"],feature_inference_s=scored-start,
                           end_to_end_s=time.perf_counter()-start,**d))
    return output


def source(seed, sparse=False):
    name="typed_sparse_source" if sparse else "typed_source"
    path=OUT/f"{name}_s{seed}.pt"
    if path.exists():
        return path
    t=time.perf_counter()
    reset(seed+914)
    model=Typed().cuda()
    records=json.loads(Path("source_training.json").read_text())
    family=["MIS","MVC","SETCOVER","MILP"]
    pools={f:tensors([r for r in records if r["split"]=="source" and r["family"]==f
                      and (not sparse or r["id"].endswith("_0.2"))],"cuda") for f in family}
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    loss_log=[]
    for step in range(3000):
        pool=pools[family[step%4]]
        idx=torch.randint(len(pool[0]),(16,),device="cuda")
        a,p,v,y=[x[idx] for x in pool]
        mask=torch.rand_like(y)<.25
        mask[:,0]=True
        z=model.encode(a,p,v.masked_fill(mask.unsqueeze(-1),0))
        z2=model.encode(a,p,v.masked_fill((torch.rand_like(y)<.25).unsqueeze(-1),0))
        sim=F.normalize(z,dim=-1)@F.normalize(z2,dim=-1).transpose(1,2)/.15
        target=torch.arange(y.shape[1],device="cuda").expand(len(y),-1)
        loss=F.mse_loss(model.recon(z)[mask],v[mask])+.1*F.cross_entropy(sim.transpose(1,2),target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%100==99:
            loss_log.append(float(loss.detach()))
    torch.save(model.state_dict(),path)
    atomic(path.with_suffix(".json"),dict(steps=3000,loss=loss_log,wall_s=time.perf_counter()-t))
    return path


def run(family,arm,seed,support,validation,test):
    path=OUT/f"{family}_{arm}_s{seed}.json"
    if path.exists():
        return
    reset(seed+1250)
    start=time.perf_counter()
    model=GoalRank(arm!="goal_scratch") if arm.startswith("goal") else Typed()
    if arm in {"tofr_full","srr_off","wrong_relation","cda_off"}:
        model.load_state_dict(torch.load(source(seed%3, sparse=arm=="cda_off"),weights_only=True))
    model.cuda()
    if not arm.startswith("goal") or arm=="goal_frozen":
        parts=model.layers if arm=="goal_frozen" else [model.object,model.factor,model.layers,model.recon]
        for module in parts:
            module.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0005)
    indices=np.random.default_rng(seed+719).permutation(len(support))[:16]
    rows=[support[i] for i in indices]
    a,p,v,y=tensors(rows,"cuda")
    p=relation(p,arm)
    learning=[]
    best_state=None
    best_value=-float("inf")
    selected=0
    schedule=torch.Generator(device="cuda").manual_seed(seed+721)
    for step in range(1,181):
        model.train()
        ids=torch.randint(len(rows),(2,),generator=schedule,device="cuda")
        loss=F.binary_cross_entropy_with_logits(model(a[ids],p[ids],v[ids]),y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (12,60,180):
            result=evaluate(model,validation,arm)
            ref=[sum(r["w"][i] for i in r["label"]) for r in validation]
            quality=float(np.mean([d["value"][0]/o for d,o in zip(result,ref)]))
            learning.append(dict(steps=step,loss=float(loss.detach()),validation_greedy_ratio=quality))
            if quality>best_value:
                selected,best_value=step,quality
                best_state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
    adapt=time.perf_counter()-start
    model.load_state_dict(best_state)
    torch.save(best_state,path.with_suffix(".pt"))
    atomic(path,dict(family=family,arm=arm,seed=seed,selected_steps=selected,support=[r["id"] for r in rows],
                     trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),learning=learning,
                     adaptation_s=adapt,results=evaluate(model,test,arm),wall_s=time.perf_counter()-start))
    print(path.name,selected,round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("family")
    parser.add_argument("--mechanism",action="store_true")
    args=parser.parse_args()
    records=json.loads(Path(f"stress_{args.family}.json").read_text())
    train,validation,test=([r for r in records if r["split"]==s] for s in ("train","validation","test"))
    if args.mechanism:
        for seed in range(3):
            source(seed,sparse=True)
        for seed in range(8):
            for arm in ("srr_off","wrong_relation","cda_off"):
                run(args.family,arm,seed,train,validation,test)
        raise SystemExit(0)
    for seed in range(3):
        source(seed)
    atomic(OUT/f"{args.family}_heuristic.json",dict(results=evaluate(None,test)))
    for seed in range(8):
        for arm in ("tofr_full","tofr_scratch","goal_full","goal_frozen","goal_scratch"):
            run(args.family,arm,seed,train,validation,test)


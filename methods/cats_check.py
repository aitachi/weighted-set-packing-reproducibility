"""Evaluate public winner-determination instances with original XOR constraints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import numpy as np
from packing import reference


def prepare(path):
    raw=path.read_bytes()
    lines=[line.split() for line in raw.decode("ascii").splitlines() if line and not line.startswith("%")]
    header={x[0]:int(x[1]) for x in lines if x[0] in ("bids","dummy","goods")}
    bids=[x for x in lines if x[0].isdigit()]
    assert len(bids)==header["bids"] and all(b[-1]=="#" for b in bids)
    a=np.zeros((len(bids),header["goods"]+header["dummy"]),dtype=int)
    for i,b in enumerate(bids):
        goods=list(map(int,b[2:-1]))
        assert len(goods)==len(set(goods)) and all(0<=j<a.shape[1] for j in goods)
        a[i,goods]=1
    price=[Decimal(b[1]) for b in bids]
    multiplier=10**max(0,max(-p.as_tuple().exponent for p in price))
    w=[int(p*multiplier) for p in price]
    assert min(w)>0
    d=dict(id=path.stem,a=a.tolist(),w=w,sha256=hashlib.sha256(raw).hexdigest(),price_multiplier=multiplier)
    d["runs"]=[reference(d,m,t) for t in (1,30) for m in ("CP-SAT","CBC")]
    return d


def evaluate():
    import torch
    from networks import GoalRank, Typed
    from validate import evaluate
    records=[]
    for path in Path(".").glob("cats_ref_*.json"):
        records.extend(json.loads(path.read_text()))
    assert len(records)==12
    # Preserve exact bid coefficients for scoring and solver witnesses.
    # Normalize only the values passed to learned feature construction.
    normalized=[]
    for r in records:
        feature_values=(np.asarray(r["w"])*65/np.median(r["w"])).tolist()
        normalized.append(dict(r,feature_values=feature_values))
    out={"heuristic":evaluate(None,normalized)}
    for arm in ("tofr_full","tofr_scratch","goal_full","goal_frozen","goal_scratch"):
        for seed in range(8):
            key=f"{arm}_s{seed}"
            model=(GoalRank() if arm.startswith("goal") else Typed()).cuda()
            model.load_state_dict(torch.load(Path("validation_runs",f"CA_{key}.pt"),weights_only=True))
            out[key]=evaluate(model,normalized)
    Path("cats_predictions.json").write_text(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    a=p.parse_args()
    if a.stage=="eval":
        evaluate()
    else:
        paths=sorted(Path("cats").glob("*.txt"))
        with ProcessPoolExecutor(4 if a.stage=="0" else 2) as pool:
            out=list(pool.map(prepare,paths[int(a.stage)::2]))
        Path(f"cats_ref_{a.stage}.json").write_text(json.dumps(out))


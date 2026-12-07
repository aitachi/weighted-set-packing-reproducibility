"""Larger stress-only split. Adaptation stays frozen on the earlier support set."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from packing import reference


def build(job):
    family,i=job
    n=240
    m=155 if family=="CA" else 175
    rng=np.random.default_rng([120912,int(family=="RAP"),i])
    a=np.zeros((n,m),dtype=int)
    for row in a:
        row[rng.choice(m,rng.integers(3,7) if family=="CA" else rng.integers(2,6),replace=False)]=1
    w=(np.rint((a@rng.integers(4,25,m))*rng.uniform(.7,1.5,n)).astype(int)
       if family=="CA" else rng.integers(10,110,n))
    d=dict(id=f"{family}_large_{i:03}",family=family,split="large",a=a.tolist(),w=w.tolist())
    d["sha256"]=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
    d["runs"]=[reference(d,method,limit) for limit in (1,30) for method in ("CP-SAT","CBC")]
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as ex:
        d=list(ex.map(build,[(args.family,i) for i in range(16)]))
    Path(f"large_{args.family}.json").write_text(json.dumps(d))


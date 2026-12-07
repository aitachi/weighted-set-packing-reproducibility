import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from packing import reference


def build(job):
    family, split, i = job
    n = 96 if split != "test" or i < 24 else 128
    m = int(n * (0.85 if family == "CA" else 1.1))
    rng = np.random.default_rng([8168, int(family == "RAP"), ["train","validation","test"].index(split),i])
    a = np.zeros((n,m),dtype=int)
    for row in a:
        row[rng.choice(m, rng.integers(3,7) if family=="CA" else rng.integers(2,6),replace=False)] = 1
    prices = rng.integers(4,25,m)
    w = (np.rint((a@prices)*rng.uniform(.7,1.5,n)).astype(int) if family=="CA" else rng.integers(10,110,n))
    d = dict(id=f"{family}_{split}_{i:03}",family=family,split=split,a=a.tolist(),w=w.tolist())
    d["sha256"]=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
    grid=[("CP-SAT",30),("CBC",30)] if split=="test" else [("CP-SAT",30)]
    d["runs"]=[reference(d,method,limit) for method,limit in grid]
    feasible=[r for r in d["runs"] if r["objective"] is not None]
    assert feasible
    d["label"]=max(feasible,key=lambda r:r["objective"])["selected"]
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    jobs=[(args.family,s,i) for s,n in (("train",64),("validation",16),("test",48)) for i in range(n)]
    with ProcessPoolExecutor(args.workers) as pool:
        records=list(pool.map(build,jobs))
    Path(f"stress_{args.family}.json").write_text(json.dumps(records))


"""Frozen auxiliary source and transfer data for the independently rebuilt models."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from ortools.sat.python import cp_model


def generate(key):
    family, index, split, density = key
    seed = [1709, ["MIS","MVC","SETCOVER","MILP","MCLP"].index(family),
            index, ["source","support","test"].index(split)]
    rng = np.random.default_rng(seed)
    n, m = 20, 10
    w = rng.integers(1, 51, n)
    a = (rng.random((n,m)) < .28).astype(int)
    a[rng.integers(n,size=m),np.arange(m)] = 1
    edges = np.triu(rng.random((n,n)) < density, 1)
    edges = edges | edges.T
    model = cp_model.CpModel()
    x = [model.NewBoolVar(str(i)) for i in range(n)]
    if family in ("MVC","MIS"):
        for i,j in zip(*np.where(np.triu(edges,1))):
            if family=="MVC":
                model.Add(x[i]+x[j]>=1)
            else:
                model.Add(x[i]+x[j]<=1)
        a[:] = 0
    else:
        edges[:] = False
    if family=="SETCOVER":
        for row in a.T:
            model.Add(sum(x[i] for i in np.flatnonzero(row))>=1)
    if family=="MILP":
        for row in a.T:
            model.Add(sum(x[i] for i in np.flatnonzero(row))<=2)
    if family=="MCLP":
        model.Add(sum(x)<=3)
        z = [model.NewBoolVar(f"z{j}") for j in range(m)]
        for j,row in enumerate(a.T):
            model.Add(z[j]<=sum(x[i] for i in np.flatnonzero(row)))
        model.Maximize(sum(z))
        w[:] = 1
    elif family in ("SETCOVER","MVC"):
        model.Minimize(sum(c*v for c,v in zip(w,x)))
    else:
        model.Maximize(sum(c*v for c,v in zip(w,x)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    assert solver.Solve(model)==cp_model.OPTIMAL
    return dict(id=f"{family}_{split}_{index}_{density}", family=family, split=split,
                a=a.tolist(), w=w.tolist(), pair=edges.astype(int).tolist(),
                label=[i for i,v in enumerate(x) if solver.Value(v)], opt=solver.ObjectiveValue())


if __name__=="__main__":
    source = [(f,i,"source",density) for f in ("MIS","MVC","SETCOVER","MILP")
              for density in ((.2,.46) if f in ("MIS","MVC") else (.2,)) for i in range(160)]
    target = [(f,i,s,.2) for f in ("MIS","MCLP") for s,k in (("support",128),("test",100)) for i in range(k)]
    with ProcessPoolExecutor(6) as pool:
        Path("source_training.json").write_text(json.dumps(list(pool.map(generate, source+target, chunksize=8))))


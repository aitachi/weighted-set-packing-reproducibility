"""Single-threaded reference solvers; paper generators are stress_data.py and hard.py."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from socket import gethostname

import numpy as np
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model


def instance(family, split, index):
    scale = 1 if split == "support" or index < 100 else (2 if index < 150 else 4)
    n, m = 20 * scale, (10 if family == "CA" else 8) * scale
    rng = np.random.default_rng(np.random.SeedSequence([20261206, int(family=="RAP"), int(split=="test"), index]))
    incidence = np.zeros((n, m), dtype=np.int8)
    prices = rng.integers(4, 25, m)
    for row in incidence:
        size = rng.integers(3, 7) if family == "CA" else rng.integers(2, 6)
        row[rng.choice(m, size, replace=False)] = 1
    if family == "CA":
        values = np.rint((incidence @ prices) * rng.uniform(.7, 1.5, n)).astype(int)
    else:
        values = rng.integers(10, 110, n)
    record = dict(id=f"{family}_{split}_{index:03}", family=family, split=split,
                  scale=scale, a=incidence.tolist(), w=values.tolist())
    record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def reference(data, method, seconds):
    start, cpu = time.perf_counter(), time.process_time()
    a, w = np.asarray(data["a"]), data["w"]
    if method == "CBC":
        solver = pywraplp.Solver.CreateSolver("CBC")
        x = [solver.BoolVar(str(i)) for i in range(len(w))]
        for column in a.T:
            solver.Add(solver.Sum(x[i] for i in np.flatnonzero(column)) <= 1)
        solver.Maximize(solver.Sum(c*v for c,v in zip(w,x)))
        solver.SetTimeLimit(int(round(seconds*1000)))
        code = solver.Solve()
        status = {0:"OPTIMAL",1:"FEASIBLE"}.get(code,str(code))
        chosen = [i for i,v in enumerate(x) if v.solution_value()>.5] if code in (0,1) else None
        bound = solver.Objective().BestBound()
    else:
        model = cp_model.CpModel()
        x = [model.NewBoolVar(str(i)) for i in range(len(w))]
        for column in a.T:
            model.AddAtMostOne(x[i] for i in np.flatnonzero(column))
        model.Maximize(sum(c*v for c,v in zip(w,x)))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        solver.parameters.max_time_in_seconds = seconds
        status = solver.StatusName(solver.Solve(model))
        chosen = [i for i,v in enumerate(x) if solver.Value(v)] if status in {"FEASIBLE","OPTIMAL"} else None
        bound = solver.BestObjectiveBound()
    obj = None
    if chosen is not None:
        assert np.all(a[chosen].sum(axis=0)<=1)
        obj = sum(w[i] for i in chosen)
        assert obj <= bound + 1e-5
    return dict(method=method, limit_s=seconds, status=status, selected=chosen, objective=obj,
                bound=bound, wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu)


def run(job):
    family, split, i = job
    d = instance(family, split, i)
    out = Path("packing_data", d["id"]+".json")
    if out.exists():
        return
    # Test jobs have a maximum of 740 single-thread solver seconds per instance.
    grid = [(m,t) for t in (10,60,300) for m in ("CP-SAT","CBC")] if split=="test" else [("CP-SAT",10)]
    d["runs"] = [reference(d,m,t) for m,t in grid]
    optimal = [r for r in d["runs"] if r["status"]=="OPTIMAL"]
    if optimal:
        assert len({r["objective"] for r in optimal})==1
    d["label"] = optimal[0]["selected"] if optimal else None
    d["host"] = gethostname()
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(d))
    temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family")
    args = parser.parse_args()
    Path("packing_data").mkdir(exist_ok=True)
    jobs = [(args.family,s,i) for s,count in (("support",128),("test",200)) for i in range(count)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(run, jobs))


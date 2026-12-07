"""Replay final decoders for all selected checkpoints without changing training."""
import argparse
import json
from pathlib import Path
import time
import torch
from networks import GoalRank,Typed
from train_eval import atomic
from validate import evaluate,OUT

parser=argparse.ArgumentParser()
parser.add_argument("family")
args=parser.parse_args()
family=args.family
test=[d for d in json.loads(Path(f"stress_{family}.json").read_text()) if d["split"]=="test"]
large=json.loads(Path(f"large_{family}.json").read_text())
start=time.perf_counter()
for scale,rows in (("",test),("_large",large)):
    tag="large_" if scale else ""
    atomic(OUT/f"{family}_{tag}heuristic.json",dict(results=evaluate(None,rows)))
    for file in sorted(OUT.glob(f"{family}_*_s?.pt")):
        arm=file.stem[len(family)+1:].rsplit("_s",1)[0]
        if scale and arm in {"cda_off","srr_off","wrong_relation"}:
            continue
        model=(GoalRank() if arm.startswith("goal") else Typed()).cuda()
        model.load_state_dict(torch.load(file,weights_only=True))
        result=evaluate(model,rows,arm)
        output=file.with_name(file.stem+scale+".json")
        record={} if scale else json.loads(output.read_text())
        record["results"]=result
        atomic(output,record)
atomic(OUT/f"{family}_replay_cost.json",dict(wall_s=time.perf_counter()-start))


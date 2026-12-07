import argparse
import json
from pathlib import Path
import torch
from networks import GoalRank,Typed
from train_eval import atomic
from validate import evaluate,OUT

parser=argparse.ArgumentParser()
parser.add_argument("family")
args=parser.parse_args()
family=args.family
records=json.loads(Path(f"large_{family}.json").read_text())
atomic(OUT/f"{family}_large_heuristic.json",dict(results=evaluate(None,records)))
for path in sorted(OUT.glob(f"{family}_*_s*.pt")):
    arm=path.stem[len(family)+1:].rsplit("_s",1)[0]
    model=(GoalRank() if arm.startswith("goal") else Typed()).cuda()
    model.load_state_dict(torch.load(path,weights_only=True))
    atomic(OUT/f"{path.stem}_large.json",dict(results=evaluate(model,records)))


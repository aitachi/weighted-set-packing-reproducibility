import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from packing import reference


def run(row):
    outputs=[]
    for method in ("CP-SAT","CBC"):
        for seconds in (.05,1):
            r=reference(row,method,seconds)
            outputs.append(r)
    return dict(id=row["id"],sha256=row["sha256"],runs=outputs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    rows=[r for r in json.loads(Path(f"stress_{a.family}.json").read_text()) if r["split"]=="test"]
    with ProcessPoolExecutor(a.workers) as ex:
        out=list(ex.map(run,rows))
    Path(f"short_{a.family}.json").write_text(json.dumps(out))


"""Recover the 12 third-party inputs from the distributor and verify each file."""
import hashlib
import io
import json
import sys
import tarfile
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parent / "records"
url = "https://www.loco.ic.unicamp.br/files/instances/wdp_cats.tar.bz2"

def restore(archive=None):
    shards = sorted(root.glob("cats_witness_*.json"))
    if not shards:
        return
    rows = [row for shard in shards for row in json.loads(shard.read_bytes())]
    folder = root / "cats"
    folder.mkdir(exist_ok=True)
    def valid(row):
        p = folder / (row["id"] + ".txt")
        return p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
    if not all(map(valid, rows)):
        payload = Path(archive).read_bytes() if archive else urlopen(url, timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:bz2") as tar:
            for row in rows:
                name = row["id"] + ".txt"
                data = tar.extractfile("cats/" + name).read()
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError(name + " differs from the archived instance")
                (folder / name).write_bytes(data)
    for shard in shards:
        entries = json.loads(shard.read_bytes())
        for row in entries:
            tokens = [line.split() for line in (folder / (row["id"]+".txt")).read_text("ascii").splitlines() if line.strip()]
            size = sum(int(t[1]) for t in tokens if t[0] in ("dummy","goods"))
            bids = [t for t in tokens if t[0].isdigit()]
            row["a"] = []
            row["w"] = []
            for bid in bids:
                a = [0]*size
                for j in bid[2:-1]:
                    a[int(j)] = 1
                row["a"].append(a)
                row["w"].append(int(Decimal(bid[1])*row["price_multiplier"]))
        shard.with_name(shard.name.replace("witness","ref")).write_text(json.dumps(entries))
if __name__ == "__main__":
    restore(sys.argv[1] if len(sys.argv)>1 else None)

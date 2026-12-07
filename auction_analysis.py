"""Describe the twelve archived auctions. Run after records/audit_cats.py."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import json

base = Path(__file__).resolve().parent
records = base / "records"
output = base / "tables"
output.mkdir(exist_ok=True)
pred = json.loads((records / "cats_predictions.json").read_bytes())
groups = defaultdict(list)
for i in (0, 1):
    for item in json.loads((records / f"cats_ref_{i}.json").read_bytes()):
        name = item["id"]
        opt = max(r["objective"] for r in item["runs"] if r["objective"] is not None)
        assert any(r["status"] == "OPTIMAL" and r["objective"] == opt for r in item["runs"])
        row = []
        for arm in ("tofr_full", "goal_full", "heuristic"):
            runs = [r for k, rs in pred.items() if k == arm or k.startswith(arm + "_s") for r in rs if r["id"] == name]
            assert len(runs) == (1 if arm == "heuristic" else 8)
            row.append(mean(100 * (opt - r["value"][2]) / opt for r in runs))
        groups[name.split("_")[0]].append((name, *row))
with (output / "auction_instances.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "typed_gap_pct", "tuned_goal_gap_pct", "value_degree_gap_pct"])
    writer.writerows(r for group in sorted(groups) for r in sorted(groups[group]))
lines = []
for group in sorted(groups):
    rows = groups[group]
    assert len(rows) == 3
    means = [mean(r[i] for r in rows) for i in (1, 2, 3)]
    lines.append(group.capitalize() + " & " + " & ".join(f"{x:.2f}" for x in means) + r" \\")
    print(group, means)
(output / "auction_breakdown.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

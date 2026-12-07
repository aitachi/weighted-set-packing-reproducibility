"""Rebuild the reported numbers from the archived per-run records on CPU."""
from pathlib import Path
import subprocess
import sys

from restore_cats import restore
restore()

root = Path(__file__).resolve().parent
(root/"tables").mkdir(exist_ok=True)
for name in ("records/audit.py","records/audit_cats.py","auction_analysis.py","compose.py","plot_protocol.py","plot_results.py","plot_cats_pairs.py","plot_followup.py"):
    subprocess.run([sys.executable,str(root/name)],cwd=root,check=True)

# Supplementary material S1. Weighted set packing experiments

The paper evaluates generated CA and RAP instances and twelve public CATS auctions. This archive supports numerical reproduction from stored decisions. Training requires the separately distributed upstream software and pretrained weights. The CPU audit does not import PyTorch or deserialize external model weights.

## Rebuild the results

In an extracted copy of this directory, with Python 3.13 and dependencies from requirements-audit.txt installed, run:

```sh
python reproduce.py
```

The program checks instance identity, integral objective values, feasibility of stored selections and bounds, saved selection records, and paired support IDs. It regenerates the generated-instance and public-auction inputs to the manuscript, per-instance auction gaps, the trade-off plot, and the paired auction plot in `tables/`. The diagnostic JSON and CSV files in `records/` are regenerated in place. Whole-file hashes of newly generated figures can depend on PDF timestamps, fonts and Matplotlib version. Median latency is recomputed from saved elapsed times; fresh timings depend on hardware and load.

The 128 generated test instances comprise 24, 24 and 16 instances at each size per family. The eight adaptation seeds share instances. In `tables/auction_instances.csv` each learned gap averages eight runs on one auction. The printed subgroup values use three distinct auctions each. The grouped comparison was added after the pooled results were known.

The two explanatory schematics are supplied as generated PNG artwork in the manuscript source archive.

## Files and provenance

- `records/raw/` contains selected-step records, instance identifiers, returned selections and times. The two host directory names identify archived run batches.
- `records/stress_*.json` and `large_*.json` contain generated instances and solver results. `short_*.json` contains additional solver operating points.
- The ZIP contains CATS witness records and per-instance SHA-256 hashes. On first use, reproduce.py retrieves the LOCo archive and restores the twelve text files and reference matrices locally. For an offline replay run python restore_cats.py /path/to/wdp_cats.tar.bz2 before python reproduce.py. The original distributor is https://loco.ic.unicamp.br/files/instances/wdp/ . `cats_ref_*.json` records file hashes, integerized prices, constraints, and solver witnesses. `cats_predictions.json` stores model and heuristic selections. These public benchmark files are synthetic.
- `methods/` contains the experimental implementation and the compressed source-training instances. Upstream GOAL code and pretrained weights are available from https://github.com/naver/goal-co . Use commit f9bd6ae5cc540d664f6da908d375a4d45ab82805 and the upstream license. The expected SHA-256 of pretrained/multi.best is 14ab26bbd763d78a2bf8a51085de5d2818357d999a05c6cc9c8b32293a2bed67.
- `plot_results.py` plots the archived search gaps and elapsed times. `plot_cats_pairs.py` plots the twelve auction-level paired differences. `compose.py` formats the audited results into the two LaTeX inputs used by the submitted source. For an updated manuscript build, copy those two inputs and the empirical PDF figures from `tables/` to the manuscript directory.
- `methods/stress_data.py` and `methods/hard.py` define the generated instances used in the paper. The small standalone generator retained in `methods/packing.py` is not an entry point for reconstructing the archived test sets; that module primarily supplies the shared reference-solver interface.
- `requirements-audit.txt` pins the CPU reconstruction environment; `requirements-training.txt` records the archived training and solver package versions. `THIRD_PARTY_NOTICES.md` identifies CATS redistribution conditions, upstream GOAL provenance, and the release conditions for external materials.

## Replaying training

Use a fresh working copy of `methods/`. The archived Linux runs used Python 3.10, PyTorch 2.7.0+cu128, NumPy 1.26.4, RTX 3090 GPUs and Intel Core i7-14700KF CPUs. Reference solving used OR-Tools 9.10.4067. Place the upstream model/ modules and pretrained/multi.best under goal_upstream/ at the paths used by networks.py. Decompress source_training.json.gz to source_training.json. Copy the archived stress_CA.json, stress_RAP.json, large_CA.json, large_RAP.json and cats_ref_*.json from records/ into the working directory. To regenerate instead of reuse the generated test files, run stress_data.py, hard.py and short_reference.py with CA and RAP as their respective positional arguments. cats_check.py 0 and 1 solve alternate public files in a local cats/ directory. The CBC millisecond conversion is explicitly integer-valued in this distribution.

For each family, the archived workflow is `python validate.py CA`, `python validate.py CA --mechanism`, then `python replay.py CA`; substitute RAP for the second family. A single directory may cache source checkpoints across families; to replicate the original host layout, use separate family directories. For public auctions, run `python cats_check.py eval` in the CA workspace after training. All paths above are relative to the fresh workspace. Preserve recorded outputs when timing new runs. Rebuilding the manuscript from archived records and repeating training are distinct procedures.

plot_protocol.py renders the two vector protocol diagrams from the documented training and decoder steps. plot_followup.py reconstructs the validation, proof-rate, paired-control and selected-bid panels from the archived records after CATS restoration.

See LICENSE.md for the licenses covering original code and experimental records.

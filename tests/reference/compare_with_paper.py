"""
Compare a benchmark run of this repository with the paper's evaluation output.

    python compare_with_paper.py <new per_dataset_results.json> <paper per_dataset_results.json>

Prints every depth metric present in both files and its absolute difference.
"""

import json
import sys

new, ref = (json.load(open(p)) for p in sys.argv[1:3])
worst = 0.0
for ds in ref:
    if ds == "Average" or ds not in new:
        continue
    print(ds)
    for k in sorted(ref[ds]):
        if ("depth" in k or "coverage" in k) and k in new[ds]:
            d = abs(new[ds][k] - ref[ds][k])
            worst = max(worst, d)
            print(f"  {k:40s} paper {ref[ds][k]:.6f}  release {new[ds][k]:.6f}  |diff| {d:.2e}")
print(f"max |diff| = {worst:.3e}")

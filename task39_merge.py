"""Task 39: join the outputs of two runs of task39_pad.py (--family WiFo-2 and --family WiFo) into one folder, in the cell order of a single run
(task34_vp_rate.cells(): the WiFo-2 cells first). The CSV files are concatenated (one header), the arrays are put into one npz file.

Usage: python task39_merge.py --first OUT_WIFO2 --second OUT_WIFO --out OUT
"""
import argparse
import os

import numpy as np

FILES = ["task39_grid.csv", "task39_nmse.csv", "task39_nmse_diffs.csv", "task39_steps.csv", "task39_rate.csv", "task39_rate_diffs.csv", "task39_sgcs.csv",
         "task39_checks.csv"]

ap = argparse.ArgumentParser()
for a in ("--first", "--second", "--out"):
    ap.add_argument(a, required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
for f in FILES:
    a = open(os.path.join(args.first, f), encoding="utf-8").read().split("\n")
    b = open(os.path.join(args.second, f), encoding="utf-8").read().split("\n")
    if a[0] != b[0] or a[-1] != "" or b[-1] != "":
        raise SystemExit("STOP: %s: headers differ or a file does not end with a newline" % f)
    with open(os.path.join(args.out, f), "w", newline="", encoding="utf-8") as fh:
        fh.write("\n".join(a[:-1] + b[1:-1]) + "\n")
    print("%-24s %6d + %6d rows" % (f, len(a) - 2, len(b) - 2))
x, y = (np.load(os.path.join(d, "task39_arrays.npz"), allow_pickle=False) for d in (args.first, args.second))
if set(x.keys()) & set(y.keys()):
    raise SystemExit("STOP: the two array files share keys")
store = {k: x[k] for k in x.keys()}
store.update({k: y[k] for k in y.keys()})
np.savez(os.path.join(args.out, "task39_arrays.npz"), **store)
print("task39_arrays.npz        %6d + %6d arrays" % (len(x.keys()), len(y.keys())))

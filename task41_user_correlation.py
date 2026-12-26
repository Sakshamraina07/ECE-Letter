"""Task 41: how collinear are the users' channels inside the multi-user groups of the five multi-antenna WiFo-2 test sets?

For the cell u1_<set>_s20_r50 of D17, D18, D19, O1drone and SionnaRT15 the script reads the clean test file, takes the first future step of every test sample
(the step-1 channel that the rate of Task 25 uses) and, for every pair of users of every group of four (the groups stored in the unit file), the
correlation |h_i^H h_j| / (|h_i| |h_j|) over the antennas, averaged over the subcarriers. CPU only, no model, no noise.

Output (in --out): task41_user_correlation.csv with, per set: antennas, user pairs, median correlation, share of pairs above 0.9, and the perfect-CSI rate at
step 1 (gamma 10 dB, four users) from the unit file.
Usage: python task41_user_correlation.py --data DATA --units UNITS --out OUT
"""
import argparse
import csv
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task15b_core as t15          # noqa: E402
import task34_vp_rate as t34        # noqa: E402

SETS = ["D17", "D18", "D19", "O1drone", "SionnaRT15"]


def main():
    ap = argparse.ArgumentParser()
    for a in ("--data", "--units", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pin = t34.pins()
    rows = []
    for d in SETS:
        a, meta = t15.load_unit(os.path.join(args.units, "u1_%s_s20_r50.npz" % d))
        n_sel, L = int(meta["n_sel"]), int(meta["L"])
        x, _ = t34.load_clean(args.data, "WiFo-2", d, pin[("WiFo-2", d)], False)
        h = (x[n_sel:, 0, L] + 1j * x[n_sel:, 1, L]).astype(np.complex128)          # [test samples, antennas, subcarriers]
        g = np.asarray(a["mu.u4.groups"])
        cs = []
        for i, j in itertools.combinations(range(g.shape[1]), 2):
            hi, hj = h[g[:, i]], h[g[:, j]]
            cs.append((np.abs((hi.conj() * hj).sum(axis=1)) / (np.linalg.norm(hi, axis=1) * np.linalg.norm(hj, axis=1))).mean(axis=1))
        c = np.concatenate(cs)
        rate = float(np.asarray(a["mu.u4.g10.perfect"], np.float64)[:, 0].mean())
        rows.append((d, h.shape[1], len(c), "%.4f" % np.median(c), "%.4f" % (c > 0.9).mean(), "%.4f" % rate))
        t34.log("%-11s antennas %2d, %d pairs: median correlation %s, share above 0.9 %s, perfect-CSI rate %s bit/s/Hz" % rows[-1])
    with open(os.path.join(args.out, "task41_user_correlation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "antennas", "user_pairs", "median_correlation", "share_of_pairs_above_0.9", "perfect_csi_rate_step1_g10_u4"])
        w.writerows(rows)


if __name__ == "__main__":
    main()

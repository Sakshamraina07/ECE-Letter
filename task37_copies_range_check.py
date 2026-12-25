"""Task 37, laptop-side check: are the antennas of the two measured WiFo-2 test sets copies of one another?

Reads a few blocks of samples of RM_070703/X_test.pt and RM_070704/X_test.pt (and, as a control, of D17/X_test.pt) from the pinned
Hugging Face revision with HTTP range requests (task15b_core.HttpFetcher). Nothing is saved to disk. Transfer: about 6.1 MB per measured
file and about 1 MB for the control, under a hard budget of 10 MB per file.

For each block it reports in how many samples all antennas are bit-identical to antenna 0. Expected: every sample of the two measured
files, no sample of the control file. Task 36 (run in the planning chat's cloud workspace) checked all 2,000 samples of both files.

Output: results/task37_copies_range_check.csv (refuses to overwrite).   Usage: python task37_copies_range_check.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task15b_core as t15          # noqa: E402

REPO, REV = "pku-pcni-lab/WiFo-2", "d624bd7211a3c12c5599f3d0fdde16b0c452a414"
OUT = os.path.join(HERE, "results", "task37_copies_range_check.csv")
BUDGET = 10 << 20
PLAN = [("RM_070703", "measured", 64), ("RM_070704", "measured", 64), ("D17", "control", 5)]

if os.path.exists(OUT):
    print("STOP:", OUT, "exists; move it away first")
    sys.exit(1)
rows, ok = [], True
for name, kind, block in PLAN:
    f = t15.HttpFetcher("https://huggingface.co/datasets/%s/resolve/%s/%s/X_test.pt" % (REPO, REV, name), budget=BUDGET)
    hdr = t15.read_pt_header(f)
    shape = tuple(hdr["shape"])                                   # [samples, 2, T, antennas, subcarriers]
    n = shape[0]
    for i0 in (0, n // 2 - block // 2, n - block):
        x = t15.read_pt_samples(f, hdr, i0, i0 + block)
        same = int(np.all(x == x[:, :, :, :1, :], axis=(1, 2, 3, 4)).sum())
        nonzero = bool(np.any(x != 0))
        rows.append((name, kind, "x".join(map(str, shape)), i0, i0 + block - 1, block, same, nonzero, f.bytes_read))
        good = nonzero and (same == block if kind == "measured" else same == 0)
        ok = ok and good
        print("%-10s %-8s shape %s samples %4d..%4d: antennas identical in %d of %d %s" % (
            name, kind, shape, i0, i0 + block - 1, same, block, "" if good else "  <-- NOT AS EXPECTED"), flush=True)
    print("%-10s %.2f MB transferred of %.1f MB" % (name, f.bytes_read / 2 ** 20, f.size / 2 ** 20), flush=True)
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["set", "kind", "tensor_shape", "first_sample", "last_sample", "samples_read", "samples_with_identical_antennas", "data_nonzero",
                "bytes_transferred_so_far_for_this_file"])
    w.writerows(rows)
print("wrote", OUT)
print("RESULT:", "as expected" if ok else "NOT as expected")
sys.exit(0 if ok else 1)

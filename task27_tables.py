"""Task 27, item F: Table I and Table II of the letter (this file: version 7.0 of the text, Task 37).

    python task27_tables.py            # writes the two .tex files and the two value files
    python task27_tables.py --dry      # computes and checks, prints the tables, writes nothing

Reads (never modifies): results/task27_distribution.csv (pooled_db = 10 log10 of the mean per-sample ratio over the test half, 6 decimals, written by
task27_numbers.py from the per-sample arrays of kaggle/task25_outputs.zip), results/kaggle_task25_cells.csv (cross-check of those values), results/kaggle_task25_rate.csv,
results/task34_vp_rate.csv (the rate loss of ar_vp, Task 34; same columns).
Writes: paper/table_wifo_v6.tex    (label tab:wifo,  single column, 18 WiFo sets, 20 dB, step-1 NMSE)
        paper/table_wifo2_v6.tex   (label tab:wifo2, table*, 7 WiFo-2 sets, history = horizon = 8)
        results/task27_table_wifo_v6_values.csv, results/task27_table_wifo2_v6_values.csv   (every printed cell with its source)
A results/ file that already exists is left alone: the script stops unless the new content is byte-identical.

Method names in the tables = names in the files: Hold = hold, VP = ar_vp, AR-N = ar_dds_nz, WiFo / WiFo-2 = model (units u3 / u3b and u1), Ctrl = blend_holddd_nz_fit,
Blend-N = blend_dds_nz_fit. NMSE in dB (two decimals, rounded half up on the stored 6-decimal value; a value on a rounding boundary stops the script), rate loss in bit/s/Hz
per user (three decimals) from kaggle_task25_rate.csv, gamma 10 dB, step 1, the largest user count stored for the set.
Table I: WiFo from the u3 cells, everything else from the u3b cells; Hold, VP and AR-N must be identical in the two. Bold = lowest of VP, AR-N, WiFo, WiFo-2 in the row.
Table II: bold = lowest of the single predictors shown in the block (VP, AR-N, WiFo-2); no bold in the rate block.
Version 7.0: the rate block is VP, AR-N, WiFo-2, Ctrl, Blend-N (AR-N from the ar_dds rows: the unit files hold no rate for ar_dds_nz, and ar_dds is the same predictor
in every cell); RM_070703 and RM_070704 get "--" there, because they are single-antenna links stored as four identical antennas (Task 36); the 10 dB block has no Ctrl
column and the table no Source column; the captions are shorter.
"""
import csv
import io
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

R, P = "results", "paper"
DRY = "--dry" in sys.argv
OUT_I, OUT_II = os.path.join(P, "table_wifo_v6.tex"), os.path.join(P, "table_wifo2_v6.tex")
VAL_I, VAL_II = os.path.join(R, "task27_table_wifo_v6_values.csv"), os.path.join(R, "task27_table_wifo2_v6_values.csv")


def stop(msg):
    sys.exit("STOP: " + msg)


dist = pd.read_csv(os.path.join(R, "task27_distribution.csv"), dtype={"pooled_db": str})
cells = pd.read_csv(os.path.join(R, "kaggle_task25_cells.csv"))
rate = pd.read_csv(os.path.join(R, "kaggle_task25_rate.csv"), dtype=str)
rate_vp = pd.read_csv(os.path.join(R, "task34_vp_rate.csv"), dtype=str)          # the rate loss of ar_vp (Task 34), same columns
rate = pd.concat([rate, rate_vp], ignore_index=True)
POOL = {(r.group, r.set, r.method, r.statistic): r.pooled_db for r in dist.itertuples()}

# cross-check of the 6-decimal values against the 4-decimal cell file (every row of the distribution file)
cc = {(r.group, r.set, r.method): (r.step1_db, r.overall_db) for r in cells.itertuples()}
worst = 0.0
for (g, s, m, st), v in POOL.items():
    worst = max(worst, abs(float(v) - cc[(g, s, m)][0 if st == "step1" else 1]))
if worst > 5.1e-5:
    stop(f"task27_distribution.csv pooled_db differs from kaggle_task25_cells.csv by up to {worst}")
print(f"cross-check: pooled_db of {len(POOL)} rows against kaggle_task25_cells.csv, largest difference {worst:.6f} dB")


def val(group, d, method, stat):
    k = (group, d, method, stat)
    if k not in POOL:
        stop(f"no value for {k}")
    return POOL[k]


def rnd(txt, nd, where):
    """Round the stored decimal text half up to nd decimals; stop when it lies on the boundary at the stored resolution."""
    d = Decimal(txt)
    q = Decimal(1).scaleb(-nd)
    if (abs(d) / q) % 1 == Decimal("0.5"):
        stop(f"{where}: stored value {txt} is on a rounding boundary")
    out = d.quantize(q, rounding=ROUND_HALF_UP) if d >= 0 else -((-d).quantize(q, rounding=ROUND_HALF_UP))
    return ("-" if out < 0 else "") + f"{abs(out):.{nd}f}"


def tex_num(s, bold):
    body = ("$-$" + s[1:]) if s.startswith("-") else s
    return r"\textbf{" + body + "}" if bold else body


def bold_among(raw, idx, step):
    """Index (into raw) of the lowest value among the positions idx; and whether the two lowest are within step / 2 of each other."""
    order = sorted(idx, key=lambda i: float(raw[i]))
    return order[0], (float(raw[order[1]]) - float(raw[order[0]]) < step / 2 if len(order) > 1 else False), order[:2]


# ----------------------------------------------------------------------------- Table I
SETS18 = [f"D{i}" for i in range(1, 19)]
G3, G3B = "u3_s20_r50", "u3b_s20_r50"
COLS_I = (("hold", G3B, "Hold"), ("ar_vp", G3B, "VP"), ("ar_dds_nz", G3B, "AR-N"), ("model", G3, "WiFo"), ("model", G3B, "WiFo-2"), ("blend_dds_nz_fit", G3B, "Blend-N"))
BOLD_I = (1, 2, 3, 4)
for d in SETS18:
    for m in ("hold", "ar_vp", "ar_dds_nz"):
        if val(G3, d, m, "step1") != val(G3B, d, m, "step1"):
            stop(f"{m} of {d} differs between u3 ({val(G3, d, m, 'step1')}) and u3b ({val(G3B, d, m, 'step1')})")
print(f"check: hold, ar_vp and ar_dds_nz step-1 NMSE identical in u3 and u3b on all {len(SETS18)} sets")
rows_I, vals_I, near_I = [], [], []
for d in SETS18:
    raw = [val(g, d, m, "step1") for m, g, _ in COLS_I]
    best, near, two = bold_among(raw, BOLD_I, 0.01)
    printed = [rnd(x, 2, f"Table I {d} {COLS_I[i][2]}") for i, x in enumerate(raw)]
    rows_I.append((d, printed, best))
    if near:
        near_I.append((d, [COLS_I[i][2] for i in two], [printed[i] for i in two]))
    for i, (m, g, lab) in enumerate(COLS_I):
        vals_I.append([d, lab, m, g, raw[i], printed[i], int(i == best), int(near and i in two)])

# ----------------------------------------------------------------------------- Table II
W2 = [("RMC8", "RM_070703", "meas."), ("RMC9", "RM_070704", "meas."), ("RTC3", "SionnaRT15", "ray tr."), ("DEC3", "O1drone", "ray tr."),
      ("QC17", "D17", "sim."), ("QC18", "D18", "sim."), ("QC19", "D19", "sim.")]
G20, G10 = "u1_s20_r50", "u1_s10_r50"
LAB = {"hold": "Hold", "ar_vp": "VP", "ar_dds_nz": "AR-N", "ar_dds": "AR-N", "model": "WiFo-2", "blend_holddd_nz_fit": "Ctrl", "blend_dds_nz_fit": "Blend-N"}
SINGLE = ("ar_vp", "ar_dds_nz", "model")
BLOCKS_II = (("s20_step1", G20, "step1", ("hold", "ar_vp", "ar_dds_nz", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")),
             ("s20_horizon", G20, "overall", ("ar_vp", "model", "blend_dds_nz_fit")),
             ("s10_step1", G10, "step1", ("ar_dds_nz", "model", "blend_dds_nz_fit")))
# version 7: VP and AR-N join the rate block (the unit files hold no rate for ar_dds_nz; ar_dds is the same predictor in every cell), and the two
# measured sets get no rate: they are single-antenna links stored as four identical antennas (Task 36), so users cannot be separated in space
RATE_M = ("ar_vp", "ar_dds", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")
NO_RATE = ("RM_070703", "RM_070704")
GAMMA = 10
rows_II, vals_II, near_II = [], [], []
for name, d, src in W2:
    printed = []                                     # (key, method, printed, bold)
    for key, grp, stat, meths in BLOCKS_II:
        raw = [val(grp, d, m, stat) for m in meths]
        idx = [i for i, m in enumerate(meths) if m in SINGLE]
        best, near, two = bold_among(raw, idx, 0.01)
        if near:
            near_II.append((name, key, [meths[i] for i in two], [rnd(raw[i], 2, "") for i in two]))
        for i, m in enumerate(meths):
            s = rnd(raw[i], 2, f"Table II {name} {key} {m}")
            printed.append((key, m, s, i == best))
            vals_II.append([name, d, src, key, LAB[m], m, grp, stat, raw[i], s, int(i == best), int(near and i in two)])
    users = sorted({int(u) for u in rate[(rate.group == G20) & (rate.set == d)].users}, reverse=True)
    if not users:
        stop(f"no rate rows for {G20} {d}")
    U = users[0]
    for m in RATE_M:
        if d in NO_RATE:
            printed.append(("rate", m, None, False))
            continue
        x = rate[(rate.group == G20) & (rate.set == d) & (rate.users == str(U)) & (rate.gamma_db.astype(float) == GAMMA) & (rate.method == m)]
        if len(x) != 1:
            stop(f"rate row count {len(x)} for {G20} {d} U={U} {m}")
        txt = x.iloc[0].rate_loss_step1
        s = rnd(txt, 3, f"Table II {name} rate {m}")
        printed.append(("rate", m, s, False))
        vals_II.append([name, d, src, "rate_loss_step1_g10_U%d" % U, LAB[m], m, G20, "rate_loss_step1", txt, s, 0, 0])
    rows_II.append((name, src, printed))

# ----------------------------------------------------------------------------- tex
CAP_I = (r"WiFo and WiFo-2 on the 18 WiFo test sets: step-1 NMSE (dB) on the test half, 20~dB observation noise, history and horizon of equal length. "
         r"Blend-N combines AR-N with WiFo-2. "
         r"Lowest value among VP, AR-N, WiFo and WiFo-2 in bold.")
CAP_II = (r"WiFo-2 on its seven zero-shot time-domain test sets, 8 observed and 8 predicted samples: NMSE (dB) on the test half and multi-user rate loss one step ahead "
          r"(bit/s/Hz per user, $\gamma=10$~dB, 20~dB observation noise). "
          r"Lowest value among the single predictors (VP, AR-N, WiFo-2) of each NMSE group in bold. RMC8 and RMC9 are single-antenna measurements stored as four "
          r"identical antennas, so no multi-user rate is given for them.")


def table_I():
    L = ["% Written by task27_tables.py from results/task27_distribution.csv (groups u3_s20_r50 for WiFo, u3b_s20_r50 for the rest). Do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\caption{" + CAP_I + "}", r"\label{tab:wifo}", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         "Set & " + " & ".join(c[2] for c in COLS_I) + r"\\", r"\midrule"]
    for d, printed, best in rows_I:
        L.append(d + " & " + " & ".join(tex_num(s, i == best) for i, s in enumerate(printed)) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def table_II():
    L = ["% Written by task27_tables.py from results/task27_distribution.csv (groups u1_s20_r50, u1_s10_r50) and results/kaggle_task25_rate.csv "
         "and results/task34_vp_rate.csv (u1_s20_r50, gamma 10 dB, step 1, largest user count). Do not edit by hand.",
         r"\begin{table*}[t]", r"\centering", r"\caption{" + CAP_II + "}", r"\label{tab:wifo2}", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
         # shrink only: scaled down to \textwidth when wider (single-column review version), never scaled up
         r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
         r"\begin{tabular}{@{}l" + "r" * 17 + r"@{}}", r"\toprule",
         r" & \multicolumn{6}{c}{20 dB, step 1} & \multicolumn{3}{c}{20 dB, full horizon} & \multicolumn{3}{c}{10 dB, step 1} & \multicolumn{5}{c}{Rate loss, 20 dB, step 1}\\",
         r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(l){14-18}"]
    heads = [LAB[m] for _, _, _, meths in BLOCKS_II for m in meths] + [LAB[m] for m in RATE_M]
    L.append("Set & " + " & ".join(heads) + r"\\")          # version 7: no Source column (Section II gives the sources)
    L.append(r"\midrule")
    for name, src, printed in rows_II:
        L.append(f"{name} & " + " & ".join("--" if s is None else tex_num(s, b) for _, _, s, b in printed) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return "\n".join(L) + "\n"


tI, tII = table_I(), table_II()
# structural check: every data row has one cell per column
for txt, ncol, name in ((tI, 7, "Table I"), (tII, 18, "Table II")):
    rows = [l for l in txt.splitlines() if l.endswith(r"\\") and not l.startswith(r"\caption")]
    bad = [l for l in rows if l.count("&") != ncol - 1 and r"\multicolumn" not in l]
    if bad:
        stop(f"{name}: a row does not have {ncol} cells: {bad[0][:80]}")
    if txt.count("{") != txt.count("}"):
        stop(f"{name}: unbalanced braces")
print(f"check: Table I rows have 7 cells, Table II rows 18 cells, braces balanced (no LaTeX on this machine, the files are not compiled)")


def csv_text(head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


written = []
print("\nFILES" + (" (dry run, nothing written)" if DRY else ""))
for path, text in ((OUT_I, tI), (OUT_II, tII)):
    if not DRY:
        os.makedirs(os.path.dirname(path), exist_ok=True)      # release: paper/ is created when it is missing
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(f"  {path}: {len(text.splitlines())} lines, {len(text.encode()):,} bytes")
for path, head, rows in ((VAL_I, ["set", "column", "method", "group", "nmse_db_stored", "printed", "bold", "two_lowest_within_half_unit"], vals_I),
                         (VAL_II, ["set", "repository_set", "source", "block", "column", "method", "group", "statistic", "value_stored", "printed", "bold",
                                   "two_lowest_within_half_unit"], vals_II)):
    t = csv_text(head, rows)
    if DRY:
        print(f"  {path}: {len(rows)} rows, {len(t.encode()):,} bytes (would be written)")
        continue
    if os.path.exists(path):
        if open(path, newline="").read() != t:
            stop(f"{path} exists with different content; nothing is overwritten")
        print(f"  {path}: exists, identical, left as it is")
    else:
        with open(path, "x", newline="") as f:
            f.write(t)
        print(f"  {path}: written, {len(rows)} rows, {os.path.getsize(path):,} bytes")

print("\nTABLE I (printed values; * = bold)")
print("  " + "Set".ljust(4) + "".join(c[2].rjust(9) for c in COLS_I))
for d, printed, best in rows_I:
    print("  " + d.ljust(4) + "".join((s + ("*" if i == best else " ")).rjust(9) for i, s in enumerate(printed)))
print("TABLE II (printed values; * = bold; groups: 20 dB step 1 | 20 dB full horizon | 10 dB step 1 | rate loss)")
for name, src, printed in rows_II:
    print("  " + name.ljust(5) + " ".join((("--" if s is None else s) + ("*" if b else " ")).rjust(7) for _, _, s, b in printed))
print("\nNEAR-TIES for bold (two lowest of the bolded set within half a unit of the last printed digit):")
for r in near_I:
    print("  Table I", r)
for r in near_II:
    print("  Table II", r)
if not near_I and not near_II:
    print("  none")

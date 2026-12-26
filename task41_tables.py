"""Task 41: Table I and Table II of version 8.0 of the letter. task27_tables.py (version 7) is left as it is.

    python task41_tables.py            # writes the two .tex files and the two value files
    python task41_tables.py --dry      # computes and checks, prints the tables, writes nothing

Reads (never modifies): results/task27_distribution.csv (pooled_db of the stored methods, 6 decimals), results/task41_pooled.csv (pooled_db of pad_ps in every
unit, and of every method of the two measured sets with the four noisy antenna copies averaged, set name "<set>|averaged"; written by task41_numbers.py),
results/kaggle_task25_rate.csv, results/task34_vp_rate.csv (rate loss of ar_vp, Task 34), results/task39_rate.csv (rate loss of pad_ps, Task 39).
Writes: paper/table_wifo_v8.tex    (label tab:wifo,  single column, 18 WiFo sets, 20 dB, step-1 NMSE)
        paper/table_wifo2_v8.tex   (label tab:wifo2, table*, 7 WiFo-2 sets, history = horizon = 8)
        results/task41_table_wifo_v8_values.csv, results/task41_table_wifo2_v8_values.csv   (every printed cell with its source)
A results/ file that already exists is left alone: the script stops unless the new content is byte-identical.

Method names in the tables = names in the files: Hold = hold, VP = ar_vp, PAD-N = pad_ps (Task 39: PAD with its settings chosen per future step on noisy data), AR-N = ar_dds_nz, WiFo / WiFo-2 = model (units u3 / u3b and
u1), Ctrl = blend_holddd_nz_fit, Blend-N = blend_dds_nz_fit. NMSE in dB (two decimals, rounded half up on the stored 6-decimal value; a value on a rounding
boundary stops the script), rate loss in bit/s/Hz per user (three decimals), gamma 10 dB, step 1, the largest user count stored for the set.
Table I: WiFo from the u3 cells, everything else from the u3b cells; Hold, VP and AR-N must be identical in the two. Bold = lowest of VP, PAD-N, AR-N, WiFo,
WiFo-2 in the row. A dagger marks the seven sets that have the configuration of a WiFo-2 pretraining set (WiFo Table 1, WiFo-2 preprint Table 7).
Table II: the five multi-antenna sets first, then the two measured sets, whose NMSE is given with the four noisy copies averaged (Task 36 and Task 40) and
which have no rate. Bold = lowest of the single predictors shown in the block (VP, PAD-N, AR-N, WiFo-2); no bold in the rate block.
"""
import csv
import io
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

R, P = "results", "paper"
DRY = "--dry" in sys.argv
OUT_I, OUT_II = os.path.join(P, "table_wifo_v8.tex"), os.path.join(P, "table_wifo2_v8.tex")
VAL_I, VAL_II = os.path.join(R, "task41_table_wifo_v8_values.csv"), os.path.join(R, "task41_table_wifo2_v8_values.csv")


def stop(msg):
    sys.exit("STOP: " + msg)


dist = pd.read_csv(os.path.join(R, "task27_distribution.csv"), dtype={"pooled_db": str})
new = pd.read_csv(os.path.join(R, "task41_pooled.csv"), dtype={"pooled_db": str})
rate = pd.concat([pd.read_csv(os.path.join(R, f), dtype=str) for f in ("kaggle_task25_rate.csv", "task34_vp_rate.csv", "task39_rate.csv")], ignore_index=True)
POOL = {(r.group, r.set, r.method, r.statistic): r.pooled_db for r in dist.itertuples()}
for r in new.itertuples():
    k = (r.group, r.set, r.method, r.statistic)
    if k in POOL:
        stop(f"{k} is in both pooled files")
    POOL[k] = r.pooled_db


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
    order = sorted(idx, key=lambda i: float(raw[i]))
    return order[0], (float(raw[order[1]]) - float(raw[order[0]]) < step / 2 if len(order) > 1 else False), order[:2]


# ----------------------------------------------------------------------------- Table I
SETS18 = [f"D{i}" for i in range(1, 19)]
MATCHED = ("D3", "D4", "D7", "D8", "D12", "D15", "D16")
G3, G3B = "u3_s20_r50", "u3b_s20_r50"
COLS_I = (("hold", G3B, "Hold"), ("ar_vp", G3B, "VP"), ("pad_ps", G3B, "PAD-N"), ("ar_dds_nz", G3B, "AR-N"), ("model", G3, "WiFo"), ("model", G3B, "WiFo-2"),
          ("blend_dds_nz_fit", G3B, "Blend-N"))
BOLD_I = (1, 2, 3, 4, 5)
for d in SETS18:
    for m in ("hold", "ar_vp", "ar_dds_nz", "pad_ps"):
        if val(G3, d, m, "step1") != val(G3B, d, m, "step1"):
            stop(f"{m} of {d} differs between u3 and u3b")
print(f"check: hold, ar_vp, ar_dds_nz and pad_ps step-1 NMSE identical in u3 and u3b on all {len(SETS18)} sets")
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
W2 = [("RTC3", "SionnaRT15", "released"), ("DEC3", "O1drone", "released"), ("QC17", "D17", "released"), ("QC18", "D18", "released"), ("QC19", "D19", "released"),
      ("RMC8", "RM_070703", "averaged"), ("RMC9", "RM_070704", "averaged")]
G20, G10 = "u1_s20_r50", "u1_s10_r50"
LAB = {"hold": "Hold", "ar_vp": "VP", "pad_ps": "PAD-N", "ar_dds_nz": "AR-N", "ar_dds": "AR-N", "model": "WiFo-2", "blend_holddd_nz_fit": "Ctrl",
       "blend_dds_nz_fit": "Blend-N"}
SINGLE = ("ar_vp", "pad_ps", "ar_dds_nz", "model")
BLOCKS_II = (("s20_step1", G20, "step1", ("ar_vp", "pad_ps", "ar_dds_nz", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")),
             ("s20_horizon", G20, "overall", ("ar_vp", "model", "blend_dds_nz_fit")),
             ("s10_step1", G10, "step1", ("pad_ps", "ar_dds_nz", "model", "blend_dds_nz_fit")))
RATE_M = ("ar_vp", "pad_ps", "ar_dds", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")
GAMMA = 10
rows_II, vals_II, near_II = [], [], []
for name, d, form in W2:
    dd = d + "|averaged" if form == "averaged" else d
    printed = []
    for key, grp, stat, meths in BLOCKS_II:
        raw = [val(grp, dd, m, stat) for m in meths]
        idx = [i for i, m in enumerate(meths) if m in SINGLE]
        best, near, two = bold_among(raw, idx, 0.01)
        if near:
            near_II.append((name, key, [meths[i] for i in two], [rnd(raw[i], 2, "") for i in two]))
        for i, m in enumerate(meths):
            s = rnd(raw[i], 2, f"Table II {name} {key} {m}")
            printed.append((key, m, s, i == best))
            vals_II.append([name, d, form, key, LAB[m], m, grp, stat, raw[i], s, int(i == best), int(near and i in two)])
    for m in RATE_M:
        if form == "averaged":
            printed.append(("rate", m, None, False))
            continue
        U = max(int(u) for u in rate[(rate.group == G20) & (rate.set == d)].users)
        x = rate[(rate.group == G20) & (rate.set == d) & (rate.users == str(U)) & (rate.gamma_db.astype(float) == GAMMA) & (rate.method == m)]
        if len(x) != 1:
            stop(f"rate row count {len(x)} for {G20} {d} U={U} {m}")
        txt = x.iloc[0].rate_loss_step1
        s = rnd(txt, 3, f"Table II {name} rate {m}")
        printed.append(("rate", m, s, False))
        vals_II.append([name, d, form, "rate_loss_step1_g10_U%d" % U, LAB[m], m, G20, "rate_loss_step1", txt, s, 0, 0])
    rows_II.append((name, form, printed))

# ----------------------------------------------------------------------------- tex
CAP_I = (r"The 18 WiFo test sets: step-1 NMSE (dB) on the test half at 20~dB, $L_h=L_f$. "
         r"Blend-N combines AR-N with WiFo-2. Lowest value among VP, PAD-N, AR-N, WiFo and WiFo-2 in bold. "
         r"$\dagger$: matched sets (configuration of a WiFo-2 pretraining set).")
CAP_II = (r"The WiFo-2 test sets, $L_h=L_f=8$: NMSE (dB) on the test half and multi-user rate loss one step ahead "
          r"(bit/s/Hz per user, $\gamma=10$~dB, 20~dB noise). "
          r"Lowest value among the single predictors (VP, PAD-N, AR-N, WiFo-2) of each NMSE group in bold. "
          r"$\ast$: single-antenna measurements, the four noisy copies averaged; no multi-user rate.")
NC_II = 1 + sum(len(b[3]) for b in BLOCKS_II) + len(RATE_M)


def table_I():
    L = ["% Written by task41_tables.py from results/task27_distribution.csv and results/task41_pooled.csv (groups u3_s20_r50 for WiFo, u3b_s20_r50 for the "
         "rest). Do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\caption{" + CAP_I + "}", r"\label{tab:wifo}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\renewcommand{\arraystretch}{0.94}",
         r"\begin{tabular}{@{}l" + "r" * len(COLS_I) + r"@{}}", r"\toprule",
         "Set & " + " & ".join(c[2] for c in COLS_I) + r"\\", r"\midrule"]
    for d, printed, best in rows_I:
        L.append(d + (r"$^\dagger$" if d in MATCHED else "") + " & " + " & ".join(tex_num(s, i == best) for i, s in enumerate(printed)) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def table_II():
    n1, n2, n3, n4 = tuple(len(b[3]) for b in BLOCKS_II) + (len(RATE_M),)
    c = [2, 2 + n1, 2 + n1 + n2, 2 + n1 + n2 + n3]
    L = ["% Written by task41_tables.py from results/task27_distribution.csv, results/task41_pooled.csv (groups u1_s20_r50, u1_s10_r50), "
         "results/kaggle_task25_rate.csv, results/task34_vp_rate.csv and results/task39_rate.csv (u1_s20_r50, gamma 10 dB, step 1, largest user count). Do not edit by hand.",
         r"\begin{table*}[t]", r"\centering", r"\caption{" + CAP_II + "}", r"\label{tab:wifo2}", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
         r"\begin{tabular}{@{}l" + "r" * (NC_II - 1) + r"@{}}", r"\toprule",
         rf" & \multicolumn{{{n1}}}{{c}}{{20 dB, step 1}} & \multicolumn{{{n2}}}{{c}}{{20 dB, full horizon}} & \multicolumn{{{n3}}}{{c}}{{10 dB, step 1}} & "
         rf"\multicolumn{{{n4}}}{{c}}{{Rate loss, 20 dB, step 1}}\\",
         rf"\cmidrule(lr){{{c[0]}-{c[1] - 1}}}\cmidrule(lr){{{c[1]}-{c[2] - 1}}}\cmidrule(lr){{{c[2]}-{c[3] - 1}}}\cmidrule(l){{{c[3]}-{NC_II}}}"]
    heads = [LAB[m] for _, _, _, meths in BLOCKS_II for m in meths] + [LAB[m] for m in RATE_M]
    L.append("Set & " + " & ".join(heads) + r"\\")
    L.append(r"\midrule")
    for name, form, printed in rows_II:
        if form == "averaged" and name == "RMC8":
            L.append(r"\midrule")
        L.append(name + (r"$^\ast$" if form == "averaged" else "") + " & " + " & ".join("--" if s is None else tex_num(s, b) for _, _, s, b in printed) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    return "\n".join(L) + "\n"


tI, tII = table_I(), table_II()
for txt, ncol, name in ((tI, 1 + len(COLS_I), "Table I"), (tII, NC_II, "Table II")):
    rows = [l for l in txt.splitlines() if l.endswith(r"\\") and not l.startswith(r"\caption")]
    bad = [l for l in rows if l.count("&") != ncol - 1 and r"\multicolumn" not in l]
    if bad:
        stop(f"{name}: a row does not have {ncol} cells: {bad[0][:80]}")
    if txt.count("{") != txt.count("}"):
        stop(f"{name}: unbalanced braces")
print(f"check: Table I rows have {1 + len(COLS_I)} cells, Table II rows {NC_II} cells, braces balanced")


def csv_text(head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


print("\nFILES" + (" (dry run, nothing written)" if DRY else ""))
for path, text in ((OUT_I, tI), (OUT_II, tII)):
    if not DRY:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print(f"  {path}: {len(text.splitlines())} lines, {len(text.encode()):,} bytes")
for path, head, rows in ((VAL_I, ["set", "column", "method", "group", "nmse_db_stored", "printed", "bold", "two_lowest_within_half_unit"], vals_I),
                         (VAL_II, ["set", "repository_set", "input", "block", "column", "method", "group", "statistic", "value_stored", "printed", "bold",
                                   "two_lowest_within_half_unit"], vals_II)):
    t = csv_text(head, rows)
    if DRY:
        print(f"  {path}: {len(rows)} rows (would be written)")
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
for name, form, printed in rows_II:
    print("  " + name.ljust(5) + " ".join((("--" if s is None else s) + ("*" if b else " ")).rjust(7) for _, _, s, b in printed))
print("\nNEAR-TIES for bold (two lowest of the bolded set within half a unit of the last printed digit):")
for r in near_I:
    print("  Table I", r)
for r in near_II:
    print("  Table II", r)
if not near_I and not near_II:
    print("  none")

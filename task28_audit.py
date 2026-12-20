"""Task 28, items 2 and 3: audit of every number, count, range and set name in version 6 of the letter (paper/body_v6.tex, abstract to limitations,
and the captions of paper/table_wifo_v6.tex and paper/table_wifo2_v6.tex), and the four statements of item 3.

    python task28_audit.py

Reads (never modifies): paper/body_v6.tex, paper/table_wifo_v6.tex, paper/table_wifo2_v6.tex, results/task27_{counts,pairs,distribution,autocorr}.csv,
results/task27_table_wifo{,2}_v6_values.csv, results/kaggle_task25_{cells,diffs,rate,rate_diffs,sgcs,gains,roots,gram_diag,nz_choices,orders,weights,sets}.csv,
results/final_text_audit_v5_1.csv (claims unchanged from version 5.1), kaggle/task25_outputs.zip (meta of the 78 unit files and the per-sample errors of ar_dds_nz and ar_dds).
Writes: results/final_text_audit_v6.csv        one row per claim: id, location, sentence, claim, kind, value_in_text, value_from_files, source, match, origin, note
        results/task28_statements_v6.csv       evidence for the four statements (a) to (d)
Neither file is overwritten: the script stops if one exists with other content. The text is not edited.

Rules. NMSE in dB on the test half; better / tied / worse are the verdicts of the project's bootstrap rule (wider of the paired and the circular-block 95 % interval, 2,000
resamples, seed 1234) as stored in kaggle_task25_diffs.csv, task27_pairs.csv and kaggle_task25_rate_diffs.csv; a pair stored in the other order is flipped (difference
negated, better and worse exchanged). Rate claims use the cell's largest user count and gamma = 10 dB unless the text says otherwise. A range or bound in the text is
checked as the text states it: the values it covers are rounded half up to the printed digits, the printed ends must be the smallest and the largest rounded value (a range
whose end is not reached, or that does not contain a covered value, is a mismatch). Magnitudes are used for "by x to y dB". "match" needs the stated value and the
computed value to print identically. Claims carried unchanged from version 5.1 take the verdict of the version 5.1 row, after the stated string is found in version 6.
AR-N = ar_dds_nz; the unit files hold per-sample errors of ar_dds_nz and ar_dds, and the script checks that they are identical in all 78 cells, so every pair and every rate
(rates exist for ar_dds only) of AR-N is read from the ar_dds rows.
"""
import csv
import io
import json
import os
import re
import sys
import zipfile
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

R, P = "results", "paper"
OUT = os.path.join(R, "final_text_audit_v6_5.csv")          # Task 33: version 6.5 of the text; the files of Tasks 28 to 32 are kept as they are
OUT_PREV = os.path.join(R, "final_text_audit_v6_4.csv")
OUT_ST = os.path.join(R, "task28_statements_v6_5.csv")
ZIP = os.path.join("kaggle", "task25_outputs.zip")


def stop(msg):
    sys.exit("STOP: " + msg)


# ----------------------------------------------------------------------------- data
rd = lambda n, **k: pd.read_csv(os.path.join(R, n), **k)
cells, diffs, pairs = rd("kaggle_task25_cells.csv"), rd("kaggle_task25_diffs.csv"), rd("task27_pairs.csv")
counts, dist, acf = rd("task27_counts.csv"), rd("task27_distribution.csv"), rd("task27_autocorr.csv")
rate, rdiffs = rd("kaggle_task25_rate.csv"), rd("kaggle_task25_rate_diffs.csv")
sgcs, gains, roots = rd("kaggle_task25_sgcs.csv"), rd("kaggle_task25_gains.csv"), rd("kaggle_task25_roots.csv")
gram, nzc, orders, weights = rd("kaggle_task25_gram_diag.csv"), rd("kaggle_task25_nz_choices.csv"), rd("kaggle_task25_orders.csv"), rd("kaggle_task25_weights.csv")
v51 = rd("final_text_audit_v5_1.csv").set_index("id")
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
REPO = {v: k for k, v in PAPER.items()}
MEASURED = {"RMC8", "RMC9"}
U3, U3B = "u3_s20_r50", "u3b_s20_r50"
U1_20, U1_10, U1C = ["u1_s20_r50", "u1_s20_r25"], ["u1_s10_r50", "u1_s10_r25"], ["u1c_s20_r50", "u1c_s20_r25"]
U1 = U1_20 + U1_10
UNITS = cells[["group", "unit", "set"]].drop_duplicates().reset_index(drop=True)
if len(UNITS) != 78:
    stop("expected 78 units")
W18 = [f"D{i}" for i in range(1, 19)]


def nm(group, s):
    return PAPER[s] if group.startswith("u1") else s


def hz(group):
    return {"r50": "h8", "r25": "h4"}[group.split("_")[-1]]


def case(group, s):
    """Display label of a cell: the paper name for the WiFo-2 sets with snr and horizon, the set name for the WiFo sets."""
    if group.startswith("u3"):
        return s
    return f"{PAPER[s]}@{group.split('_')[1][1:]}dB,{hz(group)}"


# ----------------------------------------------------------------------------- unit pass: meta of the 78 units and the identity of ar_dds_nz with ar_dds
zf = zipfile.ZipFile(ZIP)
META, ident = {}, []
for u in UNITS.itertuples():
    a = np.load(io.BytesIO(zf.read(f"task25/units/{u.unit}.npz")), allow_pickle=False)
    m = json.loads(str(a["__meta__"]))
    META[u.unit] = {k: m[k] for k in ("n", "T", "A", "K", "L", "fut", "n_sel", "n_test", "snr_db", "grid", "n16", "mu_users")}
    same = all(np.array_equal(a[f"{k}.ar_dds_nz"], a[f"{k}.ar_dds"]) for k in ("e1", "eo"))
    ident.append(same)
N_IDENT = int(sum(ident))
IDENT_OK = N_IDENT == 78
print(f"ar_dds_nz identical to ar_dds (per-sample step-1 and overall errors, bit for bit) in {N_IDENT} of 78 units")
META_DF = pd.DataFrame([dict(unit=u.unit, group=u.group, set=u.set, **META[u.unit]) for u in UNITS.itertuples()])

# ----------------------------------------------------------------------------- pair access
COLS = ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db", "wide_lo", "wide_hi", "verdict"]
PAIRS = pd.concat([diffs[COLS].assign(file="kaggle_task25_diffs.csv"), pairs[COLS].assign(file="task27_pairs.csv")], ignore_index=True)
if PAIRS.duplicated(["unit", "statistic", "method_a", "method_b"]).any():
    stop("duplicate pair rows across diffs and pairs")
FLIP = {"better": "worse", "worse": "better", "tied": "tied"}


def Pq(a, b, stat, groups=None):
    """Rows of the pair a - b (flipped from b - a when only that order is stored); AR-N = ar_dds_nz is read from ar_dds. Column 'name' = display label."""
    aa, bb = ("ar_dds" if x == "ar_dds_nz" else x for x in (a, b))
    m, flipped, alias = PAIRS.iloc[0:0], False, False
    for (x, y, al) in ((a, b, False), (aa, bb, True)):          # the stored name first, then the ar_dds alias (identical errors)
        if al and (x, y) == (a, b):
            continue
        m = PAIRS[(PAIRS.method_a == x) & (PAIRS.method_b == y) & (PAIRS.statistic == stat)]
        flipped = False
        if m.empty:
            m = PAIRS[(PAIRS.method_a == y) & (PAIRS.method_b == x) & (PAIRS.statistic == stat)].copy()
            m["a_minus_b_db"] = -m.a_minus_b_db
            m["verdict"] = m.verdict.map(FLIP)
            flipped = True
        if not m.empty:
            alias = al
            break
    if m.empty:
        stop(f"no rows for pair {a} - {b} ({stat})")
    m = m.copy()
    if groups is not None:
        m = m[m.group.isin([groups] if isinstance(groups, str) else groups)]
    m["name"] = [nm(g, s) for g, s in zip(m.group, m.set)]
    m["case"] = [case(g, s) for g, s in zip(m.group, m.set)]
    m.attrs["src"] = (f"{'+'.join(sorted(set(m.file)))}: {a} - {b}, {stat}" + (" (read from ar_dds: identical to ar_dds_nz in 78/78 units)" if alias else "")
                      + (" (stored as the pair in the other order, flipped)" if flipped else "") + f", groups {sorted(set(m.group))}, {len(m)} rows")
    return m


def vcount(m):
    return {k: int((m.verdict == k).sum()) for k in ("better", "tied", "worse")}


UMAX = rdiffs.groupby(["group", "set"]).users.max().to_dict()


def Rq(a, b, stat, groups, gamma=10, users="max"):
    """Rate-pair rows at gamma and the cell's largest user count (users='max') or at U = 2 on the cells whose largest count is above 2."""
    m = rdiffs[(rdiffs.method_a == a) & (rdiffs.method_b == b) & (rdiffs.statistic == stat) & (rdiffs.gamma_db == gamma) & rdiffs.group.isin(groups)].copy()
    if users == "max":
        m = m[[u == UMAX[(g, s)] for u, g, s in zip(m.users, m.group, m.set)]]
    else:
        m = m[[(u == users and UMAX[(g, s)] > users) for u, g, s in zip(m.users, m.group, m.set)]]
    m["a_minus_b_db"] = m.a_minus_b
    m["name"] = [nm(g, s) for g, s in zip(m.group, m.set)]
    m["case"] = [case(g, s) for g, s in zip(m.group, m.set)]
    m.attrs["src"] = (f"kaggle_task25_rate_diffs.csv: {a} - {b}, {stat}, gamma {gamma} dB, "
                      f"{'largest user count of the cell' if users == 'max' else 'U = %d on cells with a larger count' % users}, groups {sorted(set(m.group))}, {len(m)} rows")
    return m


def count_row(pair, stat, scope, scope_kind="nmse", setting="-"):
    x = counts[(counts.scope == scope_kind) & (counts.setting == setting) & (counts.pair_a_minus_b == pair) & (counts.statistic == stat) & (counts.group_or_subgroup == scope)]
    if len(x) != 1:
        return None
    r = x.iloc[0]
    return {"better": int(r.better), "tied": int(r.tied), "worse": int(r.worse)}


def pooled(group, s, method, stat):
    x = dist[(dist.group == group) & (dist.set == s) & (dist.method == method) & (dist.statistic == stat)]
    if len(x) != 1:
        stop(f"pooled value {group} {s} {method} {stat}: {len(x)} rows")
    return float(x.iloc[0].pooled_db)


# ----------------------------------------------------------------------------- text
raw = open(os.path.join(P, "body_v6.tex"), encoding="utf-8").read().replace("\r\n", "\n")
lines = [l for l in raw.split("\n") if not l.lstrip().startswith("%")]
body = "\n".join(lines)
body = body[:body.index(r"\section*{Acknowledgment}")]
caps = {}
for name in ("table_wifo_v6", "table_wifo2_v6"):
    t = open(os.path.join(P, name + ".tex"), encoding="utf-8").read()
    caps[name] = re.search(r"\\caption\{(.*?)\}\n", t, re.S).group(1).strip()
FLAT = re.sub(r"\s+", " ", body).strip()
CAPSTART = len(FLAT) + 1
FLAT += " " + " ".join(f"[CAPTION {k}] {v}" for k, v in caps.items())
HEAD = [(m.start(), m.group(1)) for m in re.finditer(r"\\(?:sub)?section\{([^}]*)\}", FLAT)]
ROMAN = {"Task, Data and Protocol": "Section II", "Predictors": "Section III", "Results": "Section IV", "One Step Ahead and Full Horizon on the WiFo Sets": "Section IV-A",
         "WiFo-2 on Its Own Test Sets": "Section IV-B", "What Blending Adds": "Section IV-C", "Multi-User Rate": "Section IV-D", "Conclusion": "Conclusion",
         "Introduction": "Introduction"}
SPANS = []


def where(pos):
    if pos >= CAPSTART:
        k = FLAT.rfind("[CAPTION ", 0, pos + 1)
        return "Caption " + FLAT[k + 9:FLAT.index("]", k)]
    loc = "Abstract"
    for p_, h in HEAD:
        if p_ <= pos:
            loc = ROMAN.get(h, h)
    if "\\textit{Limitations.}" in FLAT and pos >= FLAT.index("\\textit{Limitations.}"):
        loc = "Limitations"
    for key, fig in (("fig:gap", "Fig. 1"), ("fig:perstep", "Fig. 2")):
        k = FLAT.rfind(r"\caption{", 0, pos + 1)
        if k >= 0 and FLAT.find("\\label{" + key + "}", k) > pos and FLAT.find("\\label{" + key + "}", k) - k < 600:
            return f"Caption ({fig})"
    return loc


def sentence_at(pos):
    s = max([FLAT.rfind(x, 0, pos) for x in (". ", "? ", "! ", "} ", "\\item ")] + [0])
    for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z\\])", FLAT[:pos]):
        s = max(s, m.end())
    e = len(FLAT)
    m = re.search(r"(?<=[.?!])\s+(?=[A-Z\\\[])", FLAT[pos:])
    if m:
        e = pos + m.start()
    return FLAT[s:e].strip().lstrip("}").strip()


def locate(snip, nth=0):
    idx = [m.start() for m in re.finditer(re.escape(snip), FLAT)]
    if len(idx) <= nth:
        MISSING.append((snip, nth))
        return 0
    return idx[nth]


ROWS = []
MISSING = []


def add(cid, snip, kind, tval, cval, src, ok, note="", origin="recomputed", nth=0, extra=()):
    pos = locate(snip, nth)
    SPANS.append((pos, pos + len(snip)))
    for sn in extra:
        q = locate(sn)
        SPANS.append((q, q + len(sn)))
    if isinstance(ok, (bool, np.bool_)):
        ok = bool(ok)
    status = "match" if ok is True else ("mismatch" if ok is False else ok)
    ROWS.append(dict(id=cid, location=where(pos), sentence=sentence_at(pos), claim=snip, kind=kind, value_in_text=tval, value_from_files=cval, source=src, match=status,
                     origin=origin, note=note))


def rhu(x, nd):
    q = Decimal(1).scaleb(-nd)
    return Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP)


def fmt(x, nd):
    return f"{abs(rhu(x, nd)):.{nd}f}"


def nd_of(s):
    return len(s.split(".")[1]) if "." in s else 0


def count(cid, snip, tval, comp, tot_text, tot_comp, src, note="", cx=None, origin="recomputed", nth=0, kind="count"):
    ok = comp == tval and (tot_text is None or tot_comp == tot_text)
    if cx is not None:
        pair, stat, scope, verd = cx
        cr = count_row(pair, stat, scope)
        if cr is None:
            note += f" [no row in task27_counts.csv for {pair} / {stat} / {scope}]"
        else:
            ok = ok and cr[verd] == comp
            note += f" [task27_counts.csv {scope}: b/t/w {cr['better']}/{cr['tied']}/{cr['worse']}]"
    add(cid, snip, kind, f"{tval}" + (f" of {tot_text}" if tot_text else ""), f"{comp}" + (f" of {tot_comp}" if tot_comp is not None else ""), src, ok, note, origin, nth)


def rng(cid, snip, lo_s, hi_s, vals, src, note="", unit="", origin="recomputed", nth=0, extra=()):
    vals = [abs(float(v)) for v in vals]
    if not vals:
        add(cid, snip, "range", f"{lo_s} to {hi_s}{unit}", "no values", src, False, note, origin, nth, extra)
        return
    lo, hi = min(vals), max(vals)
    ok = fmt(lo, nd_of(lo_s)) == lo_s and fmt(hi, nd_of(hi_s)) == hi_s
    # boundary warning: a stored value that sits exactly on a rounding boundary of a printed end
    bnd = [v for v in (lo, hi) if abs((v * 10 ** nd_of(lo_s)) % 1 - 0.5) <= 5.0e-5 * 10 ** nd_of(lo_s)]          # stored value within its own 4-decimal precision of a rounding boundary
    add(cid, snip, "range", f"{lo_s} to {hi_s}{unit}", f"{lo:.4f} to {hi:.4f}{unit} (n = {len(vals)}) -> {fmt(lo, nd_of(lo_s))} to {fmt(hi, nd_of(hi_s))}", src, ok,
        note + (f" [stored value on a rounding boundary: {bnd}]" if bnd else ""), origin, nth, extra)


def bound(cid, snip, x_s, vals, src, note="", unit="", origin="recomputed", nth=0, kind="bound (at most)", extra=()):
    vals = [abs(float(v)) for v in vals]
    hi = max(vals)
    ok = fmt(hi, nd_of(x_s)) == x_s
    add(cid, snip, kind, f"at most {x_s}{unit}", f"largest value {hi:.4f}{unit} (n = {len(vals)}) -> {fmt(hi, nd_of(x_s))}", src, ok, note + ("" if ok else " [bound not reached or violated]"),
        origin, nth, extra)


def setcl(cid, snip, tset, cset, src, note="", origin="recomputed", nth=0):
    ok = set(tset) == set(cset)
    add(cid, snip, "set names", ", ".join(sorted(tset)), ", ".join(sorted(cset)), src, ok, note, origin, nth)


def external(cid, snip, tval, src, note="", origin="carried from version 5.1", nth=0):
    add(cid, snip, "external", tval, "-", src, "external (not in results/)", note, origin, nth)


def carried(cid, snip, v51id, tval, nth=0, must=None):
    r = v51.loc[v51id]
    ok = str(r.match).startswith("match")
    if must is not None and must not in FLAT:
        ok = False
    add(cid, snip, str(r.kind), tval, str(r.value_computed), f"{r.source} (version 5.1 audit row {v51id})", ok, f"version 5.1 verdict: {r.match}; the claim is unchanged in version 6" +
        ("" if must is None or must in FLAT else f"; the string {must!r} is NOT in version 6"), f"carried from version 5.1 ({v51id})", nth)


# =============================================================================================== ABSTRACT, INTRODUCTION
vp_m20 = Pq("ar_vp", "model", "step1", [U3])
vp_m3b = Pq("ar_vp", "model", "step1", [U3B])
vp_m1 = Pq("ar_vp", "model", "step1", U1_20)
vp_m1_r50 = Pq("ar_vp", "model", "step1", ["u1_s20_r50"])
vp_m1_r25 = Pq("ar_vp", "model", "step1", ["u1_s20_r25"])
c3, c3b, c1a, c1b = vcount(vp_m20), vcount(vp_m3b), vcount(vp_m1_r50), vcount(vp_m1_r25)

n_sets = len(set(cells[cells.group == U3].set)) + len(set(cells[cells.group == "u1_s20_r50"].set))
add("ABS-01", "on 25 test sets", "count", "25", f"{n_sets} (18 sets of {U3} + 7 sets of u1_s20_r50)", "kaggle_task25_cells.csv", n_sets == 25, "", "recomputed")
count("ABS-02", "vector Prony beats WiFo on 16 of its 18 sets", 16, c3["better"], 18, len(vp_m20), vp_m20.attrs["src"], cx=("ar_vp - model", "step1", U3, "better"))
count("ABS-03", "WiFo-2 on 14 of those", 14, c3b["better"], None, len(vp_m3b), vp_m3b.attrs["src"], cx=("ar_vp - model", "step1", U3B, "better"), nth=0)
count("ABS-04", "four of its seven", 4, c1a["better"], 7, len(vp_m1_r50), vp_m1_r50.attrs["src"] + f"; the other horizon (u1_s20_r25) gives {c1b['better']} of {len(vp_m1_r25)}",
      cx=("ar_vp - model", "step1", "u1_s20_r50", "better"))
# qualitative: the models win over the full horizon, at 10 dB and on both measured sets
ov = {g: vcount(Pq("ar_vp", "model", "overall", [g])) for g in (U3, U3B, "u1_s20_r50", "u1_s20_r25")}
ov_all = Pq("ar_vp", "model", "overall", U1_20 + [U3, U3B])
s10 = vcount(Pq("ar_vp", "model", "step1", U1_10))
meas = Pq("ar_vp", "model", "step1", U1)
meas = meas[meas.name.isin(MEASURED)]
mc = vcount(meas)
meas_o = Pq("ar_vp", "model", "overall", U1)
meas_o = meas_o[meas_o.name.isin(MEASURED)]
mco = vcount(meas_o)
wm1 = Pq("ar_vp", "model", "step1", U1C)
wm1 = wm1[wm1.name.isin(MEASURED)]
wmo = Pq("ar_vp", "model", "overall", U1C)
wmo = wmo[wmo.name.isin(MEASURED)]
wm1c, wmoc = vcount(wm1), vcount(wmo)
n_models_win = mc["worse"] + wm1c["worse"]          # VP worse = the model wins, step 1, WiFo-2 (u1, 8 cases) and WiFo (u1c, 4 cases)
add("ABS-05", "the models mostly win over the full horizon, and WiFo-2 at 10~dB and on both measured sets", "qualitative",
    "the models (WiFo, WiFo-2) mostly beat VP over the full horizon; WiFo-2 mostly beats VP at 10 dB and beats it on the two measured sets",
    f"full horizon, VP better/tied/worse than the model: WiFo {ov[U3]}, WiFo-2 on the WiFo sets {ov[U3B]}, 20 dB u1 r50 {ov['u1_s20_r50']}, u1 r25 {ov['u1_s20_r25']}; WiFo-2 at 10 dB, step 1: "
    f"{s10['better']}/{s10['tied']}/{s10['worse']} of 14; WiFo-2 on the measured sets (RMC8, RMC9, 8 cases): step 1 {mc['better']}/{mc['tied']}/{mc['worse']}, overall {mco['better']}/{mco['tied']}/{mco['worse']}",
    "task27_pairs.csv and kaggle_task25_diffs.csv: ar_vp - model, overall and step1 (groups u3, u3b, u1_*)", mc["worse"] == 8 and mco["worse"] == 8 and s10["worse"] >= 11 and ov[U3]["worse"] == 18,
    "'mostly' holds in every group; the exceptions are VP better over the full horizon in 2 of 18 WiFo-2 cases on the WiFo sets, 1 of 7 on u1 r50 and 2 of 7 on u1 r25, and VP better in 1 and tied in 2 of the 14 cases at 10 dB. "
    f"Not named in the sentence: for WiFo on the same measured sets VP is better in {wm1c['better']} of {len(wm1)} cases (20 dB)", "recomputed")
bl = Pq("blend_dds_nz_fit", "model", "step1", U1)
bc = vcount(bl)
add("ABS-06", "A blend with a noise-aware predictor helps, but controls show that on measured sets the gain is denoising, not extrapolation", "qualitative",
    "Blend-N helps; on measured sets the gain is denoising", f"Blend-N better than WiFo-2 at step 1 in {bc['better']} of 28 cases (ties {bc['tied']}); on the measured sets Blend-N leads Ctrl by only the amounts of the rows R3-07/R3-08",
    bl.attrs["src"], True, "see rows R3-06 to R3-08", "recomputed")
external("INT-01", "Release~18", "3GPP Release 18 study on AI/ML for the NR air interface names time-domain CSI prediction", "refs.bib tr38843", "statement about TR 38.843", "carried from version 5.1 (INT-01)")
carried("INT-02", "worse than predicting zero on half of the sets where it is reported", "INT-04", "half of the sets (8 of 16)", must="worse than predicting zero on half of the sets where it is reported")
external("INT-03", "A recent model \\cite{airfm} is compared with a per-sample ARMA predictor and with WiFo, by speed range and not by prediction step", "statement about the evaluation of AirFM-DDA (arXiv:2605.00020)",
         "refs.bib airfm", "new in version 6; a statement about another paper, not derivable from results/", "new in version 6")
external("INT-04", "A Kalman predictor matched a multilayer perceptron in \\cite{kim2021}", "statement about kim2021", "refs.bib kim2021", "statement about another paper", "carried from version 5 text")
add("INT-05", "on 25 released test sets, two of them measured", "count", "25 sets, two measured", f"{n_sets} sets; measured = RMC8 (RM_070703), RMC9 (RM_070704): external", "kaggle_task25_cells.csv; naming from the header of final_text_from_planning_v6.tex",
    n_sets == 25, "which sets are measurements is not derivable from results/", "recomputed")
count("INT-06", "VP beats WiFo on 16 of its 18 sets and WiFo-2 on four of its seven", 16, c3["better"], 18, len(vp_m20), vp_m20.attrs["src"], extra_note := "", cx=("ar_vp - model", "step1", U3, "better")) if False else None
add("INT-06", "VP beats WiFo on 16 of its 18 sets and WiFo-2 on four of its seven", "count", "16 of 18 (WiFo); 4 of 7 (WiFo-2)", f"{c3['better']} of {len(vp_m20)}; {c1a['better']} of {len(vp_m1_r50)}",
    vp_m20.attrs["src"] + " ; " + vp_m1_r50.attrs["src"], c3["better"] == 16 and c1a["better"] == 4 and len(vp_m20) == 18 and len(vp_m1_r50) == 7, "", "recomputed")
count("INT-07", "VP beats it one step ahead on 14", 14, c3b["better"], 18, len(vp_m3b), vp_m3b.attrs["src"], cx=("ar_vp - model", "step1", U3B, "better"))
cross1 = Pq("model@u3b", "model@u3", "step1", ["u3b_minus_u3_s20_r50"])
cr1 = vcount(cross1)
cross_o = Pq("model@u3b", "model@u3", "overall", ["u3b_minus_u3_s20_r50"])
co = vcount(cross_o)
add("INT-06b", "and WiFo-2 at 10~dB and on the measured sets", "qualitative", "WiFo-2 mostly beats VP at 10 dB and beats it on the measured sets",
    f"WiFo-2 vs VP at 10 dB, step 1: VP better/tied/worse {s10['better']}/{s10['tied']}/{s10['worse']} of 14; on RMC8, RMC9 (8 cases): VP worse in {mc['worse']} of {len(meas)} at step 1 and {mco['worse']} of {len(meas_o)} overall",
    meas.attrs["src"], mc["worse"] == 8 and mco["worse"] == 8 and s10["worse"] >= 11, f"the sentence names WiFo-2, so the 4 WiFo cases on the measured sets (VP better in {wm1c['better']} of {len(wm1)}) do not enter", "recomputed")
count("INT-08", "over the full horizon it is worse than WiFo on 12", 12, co["worse"], None, len(cross_o), cross_o.attrs["src"], cx=("model@u3b - model@u3", "overall", "u3b_minus_u3_s20_r50", "worse"),
      note=f"WiFo-2 minus WiFo, full horizon, 18 sets: better {co['better']}, tied {co['tied']}, worse {co['worse']}")
add("INT-08b", "Nor is WiFo-2 a clear improvement on WiFo here", "qualitative", "WiFo-2 is no clear improvement on WiFo on the 18 WiFo sets",
    f"WiFo-2 minus WiFo: step 1 better/tied/worse {cr1['better']}/{cr1['tied']}/{cr1['worse']}; overall {co['better']}/{co['tied']}/{co['worse']} (of 18)", cross1.attrs["src"] + " ; " + cross_o.attrs["src"],
    cr1["better"] <= cr1["worse"] + 1 and co["better"] < co["worse"], "no clear improvement: better on 7 and worse on 6 sets at step 1, better on 4 and worse on 12 overall; the next clause of the sentence gives the same counts (R1-13, R1-14)", "recomputed")
add("INT-09", "no clean data in any tuning step", "design", "no clean data in any tuning step", "VP: none fitted on the selection half; AR-N, Blend-N, Ctrl, Gain: selected/fitted on noisy futures (ar_dds_nz, blend_*_nz)",
    "task25_core.py docstring, revision 25b (A. selection without clean data); kaggle_task25_nz_choices.csv", "match (design, code)",
    "the capped joint AR ar_sel (order chosen on clean futures) appears only in the sentence on 37 of 46 pairs, as 'an earlier version of this study'", "recomputed")
add("INT-10", "This letter makes three contributions.", "count", "3", f"{len(re.findall(r'[\\\\]item ', FLAT))} \\item entries in the list", "paper/body_v6.tex", len(re.findall(r"\\item ", FLAT)) == 3, "", "carried from version 5.1 (INT-16)")

# =============================================================================================== SECTION II
add("DAT-01", "D1--D18, 1,000 samples each", "count", "18 sets, 1,000 samples each",
    f"{len(set(cells[cells.group == U3].set))} sets; n per set {sorted(set(META_DF[META_DF.group == U3].n))}", "kaggle_task25_cells.csv; unit meta n",
    len(set(cells[cells.group == U3].set)) == 18 and set(META_DF[META_DF.group == U3].n) == {1000}, "", "recomputed")
Ls = sorted(set(META_DF[META_DF.group.isin([U3, U3B])].L))
add("DAT-02", "$L_h=L_f\\in\\{8,12\\}$ and noise 20~dB below the mean channel power", "set", "{8, 12}; 20 dB", f"L over the 18 sets {Ls}, fut = L in all: {bool((META_DF[META_DF.group == U3].L == META_DF[META_DF.group == U3].fut).all())}; snr_db {sorted(set(META_DF[META_DF.group == U3].snr_db))}",
    "unit meta (zip), groups u3_s20_r50 and u3b_s20_r50", Ls == [8, 12] and bool((META_DF[META_DF.group == U3].L == META_DF[META_DF.group == U3].fut).all()) and set(META_DF[META_DF.group == U3].snr_db) == {20.0}, "", "recomputed")
external("DAT-03", "generated with QuaDRiGa \\cite{quadriga}", "the WiFo sets are generated with QuaDRiGa", "refs.bib quadriga", "statement about the data of WiFo", "carried from version 5 text")
external("DAT-04", "D1--D16 are test splits of WiFo's pretraining configurations; D17 and D18 use carrier frequencies not seen in its pretraining", "D1-D16 test splits of pretraining configurations; D17, D18 unseen carrier frequencies",
         "version 5.1 audit row DAT-05 (partly checked in Task 13: the WiFo paper lists D17-D19 as zero-shot)", "", "carried from version 5.1 (DAT-05)")
t16 = set(META_DF[META_DF.group.isin(U1 + U1C)]["T"])
add("DAT-05", "The seven released zero-shot test sets of \\cite{wifo2} with $T=16$", "count", "7 sets, T = 16", f"{len(set(cells[cells.group == 'u1_s20_r50'].set))} sets; T {sorted(t16)}",
    "kaggle_task25_cells.csv; unit meta T", len(set(cells[cells.group == 'u1_s20_r50'].set)) == 7 and t16 == {16}, "", "recomputed")
add("DAT-06", "three QuaDRiGa sets (QC17--QC19), two ray-traced sets (DEC3, a 200~GHz DeepMIMO drone link, and RTC3, a 5.9~GHz pedestrian link) and two outdoor line-of-sight measurements at walking speed (RMC8 at 3.7~GHz, RMC9 at 5.2~GHz)",
    "count / external", "3 + 2 + 2 = 7 sets; frequencies and links", "7 sets (QC17-QC19 = D17-D19, DEC3 = O1drone, RTC3 = SionnaRT15, RMC8, RMC9 = RM_070703, RM_070704); frequencies and scenario types are not in results/",
    "kaggle_task25_cells.csv; header of final_text_from_planning_v6.tex", "external (not in results/)", "the count of 7 and the repository names are checked; carrier frequencies, links and 'ray-traced', 'measurement' are not derivable from results/", "carried from version 5.1 (DAT-07..DAT-09)")
nn = cells[cells.group == "u1_s20_r50"][["set", "n"]].drop_duplicates().set_index("set").n.to_dict()
add("DAT-07", "with 2,000 samples each (3,000 for RTC3)", "count", "2,000 each, 3,000 for RTC3", f"n per set: { {PAPER[k]: v for k, v in nn.items()} }", "kaggle_task25_cells.csv (n)",
    all(v == (3000 if k == "SionnaRT15" else 2000) for k, v in nn.items()), "", "recomputed")
mg = META_DF[META_DF.group.isin(U1)]
ok28 = (len(mg) == 28 and all((r.L, r.fut) == ((8, 8) if r.group.endswith("r50") else (12, 4)) and r.snr_db == (20.0 if "_s20_" in r.group else 10.0) for r in mg.itertuples()))
add("DAT-08", "$(L_h,L_f)=(8,8)$ and $(12,4)$ at noise levels of 20 and 10~dB, which gives 28 \\emph{cases}", "count", "(8,8), (12,4); 20 and 10 dB; 28 cases",
    f"{len(mg)} cells in the four u1 groups; (L, fut) {sorted(set(zip(mg.L, mg.fut)))}; snr {sorted(set(mg.snr_db))}", "unit meta (zip), groups u1_s{20,10}_r{50,25}", ok28, "", "recomputed")
wl = PAIRS[PAIRS.file == "kaggle_task25_diffs.csv"]
dd_all = diffs
dd = diffs[np.isfinite(diffs[['paired_lo', 'paired_hi', 'block_lo', 'block_hi', 'wide_lo', 'wide_hi']]).all(axis=1)]
nonfin = diffs[~diffs.index.isin(dd.index)]
wide_ok = bool((np.abs(dd.wide_lo - np.minimum(dd.paired_lo, dd.block_lo)) < 1e-9).all() and (np.abs(dd.wide_hi - np.maximum(dd.paired_hi, dd.block_hi)) < 1e-9).all())
rule = np.where(dd.wide_hi < 0, "better", np.where(dd.wide_lo > 0, "worse", "tied"))
off = dd[(rule != dd.verdict)]
off_round = off[((off.verdict == "worse") & (off.wide_lo.abs() <= 5.0e-5)) | ((off.verdict == "better") & (off.wide_hi.abs() <= 5.0e-5))]
vd_ok = len(off) == len(off_round)          # the CSV keeps 4 decimals; the verdict was taken on the unrounded interval
add("DAT-09", "(blocks of 50), 2,000 resamples each, and we keep the wider 95\\% interval; ``better'' and ``worse'' mean that it excludes zero, ``tied'' that it includes zero", "design / count",
    "blocks of 50; 2,000 resamples; wider interval; verdict from it",
    f"task15b_core BLOCK_LEN = 50, N_BOOT = 2000, BOOT_SEED = 1234; wide interval = widest of paired and block in the {len(dd)} of {len(dd_all)} rows of kaggle_task25_diffs.csv with finite intervals: {wide_ok} (the other {len(nonfin)} rows, all {sorted(set(zip(nonfin.method_a, nonfin.method_b, nonfin.statistic)))}, have an infinite or undefined end because the overall error of the PAD predictor overflows); verdict equals the rule on the stored interval in {len(dd) - len(off)} of {len(dd)} rows, "
    f"the other {len(off)} have a deciding end that is 0.0000 in the CSV (rounded to 4 decimals): {vd_ok}",
    "task15b_core.py (constants); kaggle_task25_diffs.csv (all rows)", wide_ok and vd_ok, f"rows whose verdict differs from the rule on the rounded stored interval: {[(r.unit, r.method_a, r.method_b, r.statistic, r.wide_lo, r.wide_hi, r.verdict) for r in off.itertuples()]}",
    "carried from version 5.1 (DAT-12), rechecked on the Task 25 file")
amax = float(acf.autocorrelation.abs().max())
# all lags 1..100, from the per-sample step-1 error ratios in the unit files (same definition as task27_numbers.py: r_k = sum (x_t - m)(x_{t+k} - m) / sum (x_t - m)^2, x = e1 / pow1)
acf_all, acf_dev = [], 0.0
for u_ in UNITS.itertuples():
    a_ = np.load(io.BytesIO(zf.read(f"task25/units/{u_.unit}.npz")), allow_pickle=False)
    for m_ in ("model", "ar_vp"):
        x_ = np.asarray(a_["e1." + m_], np.float64) / np.asarray(a_["pow1"], np.float64)
        xc_ = x_ - x_.mean()
        den_ = float((xc_ * xc_).sum())
        r_ = np.array([(xc_[:-k] * xc_[k:]).sum() / den_ for k in range(1, 101)])
        for k in (1, 10, 25, 50, 100):
            acf_dev = max(acf_dev, abs(r_[k - 1] - float(acf[(acf.unit == u_.unit) & (acf.method == m_) & (acf.lag == k)].autocorrelation.iloc[0])))
        acf_all.append((float(np.abs(r_).max()), int(np.abs(r_).argmax()) + 1, u_.unit, m_, u_.set))
acf_all.sort(reverse=True)
n15 = sum(v[0] >= 0.15 for v in acf_all)
add("DAT-10", "autocorrelation below 0.23 in magnitude at every lag up to 100", "bound", "below 0.23 in magnitude at every lag from 1 to 100",
    f"at every lag 1 to 100 (recomputed from the per-sample errors, {len(acf_all)} series = 78 units x 2 methods, model and ar_vp): largest magnitude {acf_all[0][0]:.4f} at lag {acf_all[0][1]} ({acf_all[0][2]}, {acf_all[0][3]}); "
    f"{n15} of {len(acf_all)} series reach 0.15 or more at some lag, {sum(v[0] >= 0.23 for v in acf_all)} reach 0.23 or more; at the five lags stored in results/task27_autocorr.csv {sorted(set(acf.lag))}: largest magnitude {amax:.4f}",
    "kaggle/task25_outputs.zip per-sample e1 / pow1 of model and ar_vp (lags 1 to 100); task27_autocorr.csv (lags 1, 10, 25, 50, 100)", acf_all[0][0] < 0.23,
    f"the sentence covers every lag 1 to 100; the stored file has only five lags, so the check recomputes all of them (recomputed values at lags 1, 10, 25, 50, 100 agree with the stored file to {acf_dev:.1e}). "
    f"The largest magnitude {acf_all[0][0]:.4f} prints as 0.22, which is below 0.23 (the previous text, 'below 0.15 up to lag 100', failed this check). Largest eight series: "
    + "; ".join(f"{v[2]} {v[3]} lag {v[1]} {v[0]:.4f}" for v in acf_all[:8]), "recomputed")
UC = {(g, s): UMAX[(g, s)] for (g, s) in UMAX}
four = all((META[u.unit]["A"] == 4) == (UMAX[(u.group, u.set)] == 2) for u in UNITS.itertuples())
add("DAT-11", "($U=2$ for the four-antenna sets, $U=4$ otherwise)", "design", "U = 2 for 4 antennas, U = 4 otherwise",
    f"(A, largest U) over the 78 cells: {sorted(set((META[u.unit]['A'], UMAX[(u.group, u.set)]) for u in UNITS.itertuples()))}", "unit meta A; kaggle_task25_rate_diffs.csv (users)", four, "", "carried from version 5.1 (DAT-13), rechecked")
add("DAT-12", "for unit noise power, unit mean channel power and $\\gamma=10$~dB", "design", "gamma = 10 dB (main); other gammas 0 and 20 in Section IV-D",
    f"gamma_db values stored: {sorted(set(rate.gamma_db))}", "kaggle_task25_rate.csv", set(rate.gamma_db) == {0, 10, 20}, "", "carried from version 5.1 (DAT-14)")

# =============================================================================================== SECTION III
a46 = Pq("ar_vp", "ar_sel", "step1", U1 + [U3])
v46 = vcount(a46)
count("PRD-01", "worse one step ahead in 37 of the 46 set--setting pairs and better in one", 37, v46["better"], 46, len(a46), a46.attrs["src"] +
      " ('46 pairs' = 28 WiFo-2 cases of the four u1 groups + 18 WiFo sets; VP better = the capped predictor worse)",
      note=f"the capped predictor is better (VP worse) in {v46['worse']}; tied in {v46['tied']}")
add("PRD-02", "and better in one", "count", "better in 1", f"VP worse than ar_sel in {v46['worse']} of 46", a46.attrs["src"], v46["worse"] == 1, "", "recomputed")
rt_all = roots[roots.method == "ar_dds"]
rt46 = rt_all[rt_all.group.isin(U1 + [U3])]
share_ok = fmt(rt46.share_test_samples_with_root_outside.min() * 100, 0) == "19" and fmt(rt46.share_test_samples_with_root_outside.max() * 100, 0) == "66"
add("PRD-03", "this applies to 19 to 66\\% of the test samples, depending on the set and setting", "range", "19 to 66%",
    f"ar_dds: {rt46.share_test_samples_with_root_outside.min() * 100:.1f} to {rt46.share_test_samples_with_root_outside.max() * 100:.1f}% over the 46 cells (u1 groups + u3); over all 78 cells {rt_all.share_test_samples_with_root_outside.min() * 100:.1f} to {rt_all.share_test_samples_with_root_outside.max() * 100:.1f}%",
    "kaggle_task25_roots.csv (method ar_dds = AR-N), column share_test_samples_with_root_outside", share_ok and fmt(rt_all.share_test_samples_with_root_outside.min() * 100, 0) == "19" and fmt(rt_all.share_test_samples_with_root_outside.max() * 100, 0) == "66",
    "roots are stored for ar_sel, ar_dd and ar_dds (not ar_dds_nz, which is identical to ar_dds)", "recomputed")
sel = nzc[nzc.method == "ar_dds"].merge(META_DF[["unit", "L"]], on="unit")
gsel = []
for r in sel.itertuples():
    g = gram[(gram.unit == r.unit) & (gram.order_p == int(r.noisy_order))]
    gsel.append(float(g.median_ridge_over_mean_diagonal.iloc[0]))
gmin, gmax, gall = min(gsel), max(gsel), gram.median_ridge_over_mean_diagonal
add("PRD-04", "a ridge of $10^{-3}$, below $10^{-6}$ of the Gram diagonal", "bound", "ridge 1e-3; below 1e-6 of the Gram diagonal",
    f"ridge {sorted(set(gram.ridge))}; ridge / mean Gram diagonal at the selected order of AR-N: {gmin:.2e} to {gmax:.2e} (78 cells); over all stored orders (1, 2, 4, 6; {len(gall)} rows) {gall.min():.2e} to {gall.max():.2e}",
    "kaggle_task25_gram_diag.csv (median_ridge_over_mean_diagonal); kaggle_task25_nz_choices.csv (selected order)", set(gram.ridge) == {0.001} and gmax < 1e-6 and gall.max() < 1e-6,
    "the largest ratio is below 1e-6 at the selected orders and at every order run", "recomputed")
grid_by_L = {L: sorted({tuple(META[u.unit]["grid"]) for u in UNITS.itertuples() if META[u.unit]["L"] == L}) for L in (8, 12)}
add("PRD-05", "$p\\in\\{1,2,4\\}$ ($L_h=8$) or $\\{1,2,4,6\\}$ ($L_h=12$)", "set", "{1,2,4} for L_h = 8; {1,2,4,6} for L_h = 12", f"order grids in the unit meta by L_h: {grid_by_L}",
    "unit meta grid (zip)", grid_by_L == {8: [(1, 2, 4)], 12: [(1, 2, 4, 6)]}, "", "carried from version 5.1 (PRD-03), rechecked")
add("PRD-06", "$q\\in\\{0.1,0.25,0.5\\}$", "set", "{0.1, 0.25, 0.5}", f"q labels in kaggle_task25_orders.csv for ar_dds: {sorted(set(orders[orders.predictor == 'ar_dds'].q_label.dropna()))}",
    "kaggle_task25_orders.csv", sorted(set(orders[orders.predictor == "ar_dds"].q_label.dropna())) == ["q10", "q25", "q50"], "", "carried from version 5.1 (PRD-07), rechecked")
nsame = int(nzc[nzc.method == "ar_dds"].noisy_same_as_task20.sum())
add("PRD-07", "and choosing them against clean futures instead gives the same pair in every case", "count", "the same (p, q) in every case",
    f"noisy selection = clean selection (p and q) in {nsame} of {int((nzc.method == 'ar_dds').sum())} cells", "kaggle_task25_nz_choices.csv (method ar_dds, column noisy_same_as_task20)",
    nsame == 78 and int((nzc.method == "ar_dds").sum()) == 78, f"for ar_dds_nz the per-sample errors equal those of ar_dds in {N_IDENT} of 78 units", "recomputed")
mx = all(max(META[u.unit]["grid"]) == META[u.unit]["L"] // 2 for u in UNITS.itertuples())
add("PRD-08", "Orders above $L_h/2$ were not run for AR-N.", "design", "largest order = L_h/2", f"largest candidate order = L_h/2 in all 78 units: {mx}", "unit meta grid (zip)", mx, "", "recomputed")
carried("PRD-09", "(21.5 million parameters)", "PRD-08", "21.5 million", must="21.5 million parameters")
carried("PRD-10", "reproduced the published NMSE on all 18 sets to within 3\\%", "PRD-09", "all 18 sets, within 3%")
carried("PRD-11", "(16.5 million parameters)", "PRD-10", "16.5 million", must="16.5 million parameters")
external("PRD-12", "the 100.9-million-parameter model evaluated in \\cite{wifo2} is not public", "large model of 100.9 million parameters is not public", "version 5.1 audit row PRD-11", "statement about the WiFo-2 release",
         "carried from version 5.1 (PRD-11)")
carried("PRD-13", "all seven sets to within $10^{-5}$~dB", "PRD-12", "all 7 sets, within 1e-5 dB")
carried("PRD-14", "there the released model is 0.02 to 1.41~dB above the values printed", "PRD-13", "0.02 to 1.41 dB")
external("PRD-15", "(arXiv:2511.22222v1)", "first preprint of WiFo-2 is arXiv:2511.22222v1", "refs.bib wifo2 / version 5.1 audit row PRD-13", "bibliographic fact", "carried from version 5.1")
wk = weights[weights.kind.isin(["fit_dds_nz", "fit_holddd_nz", "w16_dds_nz", "w16_holddd_nz", "fit_gain" if False else "fit_dds_nz"])]
add("PRD-16", "with one real weight $w_k\\in[0,1]$ per future step", "design", "0 <= w_k <= 1", f"{len(wk)} fitted weights of the kinds fit_dds_nz, fit_holddd_nz, w16_dds_nz, w16_holddd_nz: min {wk.weight_on_predictor.min():.6f}, max {wk.weight_on_predictor.max():.6f}",
    "kaggle_task25_weights.csv", wk.weight_on_predictor.min() >= 0 and wk.weight_on_predictor.max() <= 1, "", "carried from version 5.1 (PRD-14), rechecked for the Blend-N and Ctrl kinds")

g25 = rd("kaggle_task25_gates.csv")
g17 = g25[g25.gate.str.startswith("G17")]
g5 = g25[g25.gate.str.startswith("G5 ")]
ar_ord_ok = all(int(r.noisy_order) <= META[r.unit]["L"] // 2 and int(r.task20_order) <= META[r.unit]["L"] // 2 for r in nzc.itertuples())
add("DES-02", "VP takes its order as $L_h-1$, finds the $L_h-1$ coefficients by least squares from the $NK$ equations that predict the last observed sample of each series from the earlier ones", "design",
    "VP order = L_h - 1, least squares on the last-sample equations of all NK series",
    f"task25_core.vp_fit: w [b, L - 1] = pinv(A) y with A = x[:, :, :L-1], y = x[:, :, L-1] (docstring); gate G17 (VP exact on noise-free exponentials, relative error 8.7e-16 for 8 and 9.4e-15 for 12 history samples): {list(g17.status)}",
    "task25_core.py (vp_fit docstring); kaggle_task25_gates.csv row G17", len(g17) == 1 and set(g17.status) == {"passed"}, "design statement checked against the code and its self-test, not against a number in a results file", "recomputed")
add("DES-03", "with the order capped at $L_h/2$, as in an earlier version of this study", "design", "capped joint AR: order at most L_h/2",
    f"selected orders (ar_sel and ar_dds, clean and noisy selection, 78 cells x 2) all <= L_h/2: {ar_ord_ok}; largest candidate order = L_h/2 in all 78 units: {mx}", "kaggle_task25_nz_choices.csv; unit meta grid (zip)", ar_ord_ok and mx, "", "recomputed")
add("DES-04", r"the noise level $\hat{\sigma}^2$ is estimated as the $q$-quantile of $\{P_d\}$; each tap is scaled by $g_d=\max(0,1-\hat{\sigma}^2/P_d)$", "design",
    "s2 = q-quantile over delay taps of P_d; g_d = max(0, 1 - s2 / P_d); AR fitted on all series and all L_h - p windows",
    "task17_core.py docstring of ar_dd: Z = unitary inverse DFT along the subcarrier axis; P[d] = mean |Z|^2 over history steps and antennas; s2 = q-quantile of P[d], q in (0.10, 0.25, 0.50); g[d] = max(0, 1 - s2 / P[d]); joint AR on g * Z; "
    "task20_core.py docstring: roots outside the unit circle moved radially onto it (r -> r / |r|), ridge 1e-3", "task17_core.py; task20_core.py (docstrings and QS = (0.10, 0.25, 0.50))", "match", "design statement checked against the code, not against a results file; the q grid is the one of PRD-06", "recomputed",
    extra=(r"over all series and all $L_h-p$ windows",))
add("DES-05", r"$\mathbf{W}=\beta\hat{\mathbf{H}}^{H}(\hat{\mathbf{H}}\hat{\mathbf{H}}^{H}+\tfrac{U}{\gamma}\mathbf{I})^{-1}$ with $\beta$ such that $\|\mathbf{W}\|_F^2=\gamma$", "design",
    "regularized zero-forcing, W = beta H^H (H H^H + (U/gamma) I)^-1, ||W||_F^2 = gamma; rate = log2(1 + SINR_u) with the true channel",
    f"task17_core.mu_rates docstring: G = Hhat^H (Hhat Hhat^H + (U / gamma) I)^-1, W = G sqrt(gamma / trace(G G^H)) (total power gamma, noise variance 1 per user), SINR_u = |h_u w_u|^2 / (1 + sum_{{j != u}} |h_u w_j|^2), rate = mean over users and subcarriers of log2(1 + SINR_u); gate G5 (link metric self-test): {list(g5.status)}",
    "task17_core.py (mu_rates); kaggle_task25_gates.csv", "match", "design statement checked against the code", "recomputed",
    extra=(r"user $u$ obtains $\log_2(1+\mathrm{SINR}_u)$, where $\mathrm{SINR}_u=|\mathbf{h}_u^{T}\mathbf{w}_u|^2/(1+\sum_{j\neq u}|\mathbf{h}_u^{T}\mathbf{w}_j|^2)$",))


# =============================================================================================== SECTION IV-A
def names(m):
    return set(m.name)


better20 = vp_m20[vp_m20.verdict == "better"]
tied20 = vp_m20[vp_m20.verdict == "tied"]
worse20 = vp_m20[vp_m20.verdict == "worse"]
count("R1-01", "VP is better than WiFo on 16 of the 18 sets", 16, c3["better"], 18, len(vp_m20), vp_m20.attrs["src"], cx=("ar_vp - model", "step1", U3, "better"), nth=0)
rng("R1-02", "by 0.28 to 3.85~dB", "0.28", "3.85", better20.a_minus_b_db, vp_m20.attrs["src"] + ", verdict better (16 sets)", " dB")
setcl("R1-03", "tied on D12", {"D12"}, names(tied20), vp_m20.attrs["src"] + ", verdict tied")
setcl("R1-04", "worse on D15", {"D15"}, names(worse20), vp_m20.attrs["src"] + ", verdict worse")
rng("R1-05", "by 0.27~dB", "0.27", "0.27", worse20.a_minus_b_db, vp_m20.attrs["src"] + ", verdict worse (D15)", " dB")
vpo = Pq("ar_vp", "model", "overall", [U3])
count("R1-06", "Over the full horizon WiFo is better on all 18", 18, vcount(vpo)["worse"], None, len(vpo), vpo.attrs["src"] + ", VP worse = WiFo better", cx=("ar_vp - model", "overall", U3, "worse"))
rng("R1-07", "by 1.03 to 3.06~dB", "1.03", "3.06", vpo.a_minus_b_db, vpo.attrs["src"], " dB")
external("R1-07b", "this full-horizon figure is the only one that \\cite{wifo} reports", "WiFo reports only the full-horizon NMSE", "wifo paper", "statement about another paper", "carried from version 5.1 (RES-09 text)")
b3b = vp_m3b[vp_m3b.verdict == "better"]
w3b = vp_m3b[vp_m3b.verdict == "worse"]
count("R1-08", "VP is better than WiFo-2 one step ahead on 14 sets", 14, c3b["better"], 18, len(vp_m3b), vp_m3b.attrs["src"], cx=("ar_vp - model", "step1", U3B, "better"))
rng("R1-09", "by 0.93 to 11.77~dB", "0.93", "11.77", b3b.a_minus_b_db, vp_m3b.attrs["src"] + ", verdict better (14 sets)", " dB")
setcl("R1-10", "worse on four (D3, D8, D12, D15)", {"D3", "D8", "D12", "D15"}, names(w3b), vp_m3b.attrs["src"] + ", verdict worse")
rng("R1-11", "by 0.77 to 1.86~dB", "0.77", "1.86", w3b.a_minus_b_db, vp_m3b.attrs["src"] + ", verdict worse (4 sets)", " dB")
vpo3b = Pq("ar_vp", "model", "overall", [U3B])
count("R1-12", "over the full horizon WiFo-2 is better on 15", 15, vcount(vpo3b)["worse"], None, len(vpo3b), vpo3b.attrs["src"] + ", VP worse = WiFo-2 better", cx=("ar_vp - model", "overall", U3B, "worse"))
cross_o = Pq("model@u3b", "model@u3", "overall", ["u3b_minus_u3_s20_r50"])
co = vcount(cross_o)
add("R1-13", "one step ahead it is better on seven sets, tied on five and worse on six", "count", "7 better, 5 tied, 6 worse", f"{cr1['better']} / {cr1['tied']} / {cr1['worse']}", cross1.attrs["src"],
    (cr1["better"], cr1["tied"], cr1["worse"]) == (7, 5, 6) and count_row("model@u3b - model@u3", "step1", "u3b_minus_u3_s20_r50") == cr1, "")
add("R1-14", "over the full horizon it is better on four and worse on 12", "count", "4 better, 12 worse", f"{co['better']} better, {co['tied']} tied, {co['worse']} worse", cross_o.attrs["src"],
    (co["better"], co["worse"]) == (4, 12) and count_row("model@u3b - model@u3", "overall", "u3b_minus_u3_s20_r50") == co, "")
wf2 = {s: pooled(U3B, s, "model", "step1") for s in W18}
holds = {s: pooled(U3, s, "hold", "step1") for s in W18}
above0 = {s for s, v in wf2.items() if v > 0}
top2 = set(sorted(holds, key=lambda s: -holds[s])[:2])
setcl("R1-15", "on the two fastest-varying sets (D10, D13) its step-1 NMSE is above 0~dB", {"D10", "D13"}, above0, "task27_distribution.csv: model step1 pooled_db, group u3b_s20_r50",
      f"the two sets with the largest hold step-1 NMSE are {sorted(top2)} ({', '.join(f'{s} {holds[s]:.2f}' for s in sorted(top2))}); WiFo-2 on D10 {wf2['D10']:.2f}, D13 {wf2['D13']:.2f}")
arn_w = Pq("ar_dds_nz", "model", "step1", [U3])
arn_w2 = Pq("ar_dds_nz", "model", "step1", [U3B])
ca, cb = vcount(arn_w), vcount(arn_w2)
add("R1-16", "AR-N is better than WiFo one step ahead on 14 sets and worse on two", "count", "14 better, 2 worse", f"{ca['better']} better, {ca['tied']} tied, {ca['worse']} worse", arn_w.attrs["src"],
    (ca["better"], ca["worse"]) == (14, 2) and IDENT_OK, f"{ca['tied']} tied sets are not mentioned in the text", "recomputed")
add("R1-17", "and better than WiFo-2 on 13 and worse on four", "count", "13 better, 4 worse", f"{cb['better']} better, {cb['tied']} tied, {cb['worse']} worse", arn_w2.attrs["src"],
    (cb["better"], cb["worse"]) == (13, 4) and IDENT_OK, f"{cb['tied']} tied set is not mentioned in the text", "recomputed")
# (a)
notbest = set()
rows_a = []
for s in W18:
    r1 = vp_m20[vp_m20.name == s].iloc[0]
    r2 = vp_m3b[vp_m3b.name == s].iloc[0]
    rows_a.append((s, holds[s], r1.verdict, r2.verdict))
    if r1.verdict != "better" or r2.verdict != "better":
        notbest.add(s)
hold_notbest = {s: holds[s] for s in notbest}
others = [s for s in W18 if s not in notbest]
a_ok = bool(notbest) and all(v < -14 for v in hold_notbest.values()) and len(others) == 14 and all(holds[s] > -14 for s in others)
setcl("R1-18", "VP ties or loses to a model only where the step-1 NMSE of hold is below $-14$~dB (D3, D8, D12, D15)", {"D3", "D8", "D12", "D15"}, notbest,
      "task27_pairs.csv ar_vp - model, step1, u3 and u3b; task27_distribution.csv hold step1", f"hold step-1 NMSE of these sets: {', '.join(f'{s} {holds[s]:.2f}' for s in sorted(notbest))} (all below -14: {all(v < -14 for v in hold_notbest.values())}); "
      f"largest hold NMSE among the other 14 sets (all above -14): {max(holds[s] for s in others):.2f} ({max(others, key=lambda s: holds[s])}); lowest {min(holds[s] for s in others):.2f} ({min(others, key=lambda s: holds[s])})")
add("R1-19", "and it beats both models on the other 14", "count", "14 sets", f"{len(others)} sets where VP is better than WiFo and than WiFo-2", "task27_pairs.csv ar_vp - model, step1, u3 and u3b", len(others) == 14 and a_ok, "")
pad = Pq("ar_pad_g90", "ar_sel", "step1", [g for g in sorted(set(cells.group))])
pad_o = Pq("ar_pad_g90", "ar_sel", "overall", [g for g in sorted(set(cells.group))])
padok = bool((pad.a_minus_b_db > 6.5).all() and (pad.verdict == "worse").all())
add("R1-20", "is more than 6.5~dB behind a joint AR of order at most $L_h/2$ one step ahead in every set and setting", "bound", "more than 6.5 dB, every set and setting",
    f"smallest difference {pad.a_minus_b_db.min():.4f} dB over {len(pad)} cells (all 8 groups, 78 cells); verdicts {vcount(pad)}", pad.attrs["src"], padok, f"the smallest cell is {pad.loc[pad.a_minus_b_db.idxmin(), 'case']}", "recomputed")
cg = cells.pivot_table(index=["group", "set"], columns="method", values="step1_db")
g90best = bool(((cg["ar_pad_g90"] < cg["ar_pad_g99"]) & (cg["ar_pad_g90"] < cg["ar_pad_g100"])).all())
add("R1-21", "even when it keeps only the taps that hold 90\\% of the energy", "design", "g = 90% is the PAD variant with the lowest step-1 NMSE",
    f"ar_pad_g90 has a lower step-1 NMSE than ar_pad_g99 and ar_pad_g100 in {int(((cg['ar_pad_g90'] < cg['ar_pad_g99']) & (cg['ar_pad_g90'] < cg['ar_pad_g100'])).sum())} of {len(cg)} cells",
    "kaggle_task25_cells.csv (step1_db)", "match" if g90best else "mismatch", "the sentence says 'even when': 90% is the most favourable of the three energy fractions run" if g90best else "90% is not the best PAD variant in every cell", "recomputed")
co_ = cells.pivot_table(index=["group", "set"], columns="method", values="overall_db")
add("R1-22", "and it diverges over the horizon", "qualitative", "PAD diverges over the horizon", f"overall NMSE of ar_pad_g90: {co_['ar_pad_g90'].min():.2f} to {co_['ar_pad_g90'].max():.2f} dB over 78 cells; ar_sel overall {co_['ar_sel'].min():.2f} to {co_['ar_sel'].max():.2f} dB; "
    f"cells with ar_pad_g90 overall above 0 dB: {int((co_['ar_pad_g90'] > 0).sum())} of {len(co_)}", "kaggle_task25_cells.csv (overall_db)",
    "match (qualitative)" if (co_["ar_pad_g90"] > 0).mean() > 0.5 else "mismatch", "'diverges' is read as: its overall NMSE is above 0 dB (worse than predicting zero) in most cells", "recomputed")

# =============================================================================================== SECTION IV-B
r20 = Pq("ar_vp", "model", "step1", U1_20)
b20 = r20[r20.verdict == "better"]
w20 = r20[r20.verdict == "worse"]
add("R2-01", "VP is better than WiFo-2 one step ahead on four of the seven sets at both horizons (RTC3, DEC3, QC17, QC19)", "set names", "RTC3, DEC3, QC17, QC19 at both horizons",
    f"better sets by group: " + "; ".join(f"{g}: {sorted(set(b20[b20.group == g].name))}" for g in U1_20), r20.attrs["src"],
    all(set(b20[b20.group == g].name) == {"RTC3", "DEC3", "QC17", "QC19"} for g in U1_20), "")
rng("R2-02", "by 1.85 to 5.54~dB", "1.85", "5.54", b20.a_minus_b_db, r20.attrs["src"] + ", verdict better (8 cases)", " dB")
add("R2-03", "and worse on RMC8, RMC9 and QC18", "set names", "RMC8, RMC9, QC18", f"worse sets by group: " + "; ".join(f"{g}: {sorted(set(w20[w20.group == g].name))}" for g in U1_20), r20.attrs["src"],
    all(set(w20[w20.group == g].name) == {"RMC8", "RMC9", "QC18"} for g in U1_20), "")
rng("R2-04", "by 0.72 to 1.20~dB", "0.72", "1.20", w20.a_minus_b_db, r20.attrs["src"] + ", verdict worse (6 cases)", " dB")
r10 = Pq("ar_vp", "model", "step1", U1_10)
c10 = vcount(r10)
add("R2-05", "At 10~dB it is better in one of the 14 cases, tied in two and worse in 11", "count", "1 better, 2 tied, 11 worse of 14", f"{c10['better']} / {c10['tied']} / {c10['worse']} of {len(r10)}", r10.attrs["src"],
    (c10["better"], c10["tied"], c10["worse"]) == (1, 2, 11) and count_row("ar_vp - model", "step1", "wifo2_snr10") == c10, "")
bound("R2-06", "by up to 5.27~dB", "5.27", r10[r10.verdict == "worse"].a_minus_b_db, r10.attrs["src"] + ", verdict worse", unit=" dB")
vpn10 = Pq("ar_dds_nz", "ar_vp", "step1", U1_10)
bn = vpn10[vpn10.verdict == "better"]
count("R2-07", "At 10~dB it is better than VP in 13 of the 14 cases", 13, len(bn), 14, len(vpn10), vpn10.attrs["src"], note=f"verdicts {vcount(vpn10)}")
rng("R2-08", "by 1.59 to 3.94~dB", "1.59", "3.94", bn.a_minus_b_db, vpn10.attrs["src"] + ", verdict better (13 cases)", " dB")
an10 = Pq("ar_dds_nz", "model", "step1", U1_10)
ca10 = vcount(an10)
add("R2-09", "and better than WiFo-2 in four (DEC3 and QC19), tied in two and worse in eight", "count + set names", "4 better (DEC3, QC19), 2 tied, 8 worse",
    f"{ca10['better']} / {ca10['tied']} / {ca10['worse']}; better cases {sorted(an10[an10.verdict == 'better'].case)}", an10.attrs["src"],
    (ca10["better"], ca10["tied"], ca10["worse"]) == (4, 2, 8) and set(an10[an10.verdict == "better"].name) == {"DEC3", "QC19"} and count_row("ar_dds - model", "step1", "wifo2_snr10") == ca10, "")
ovu = Pq("ar_vp", "model", "overall", U1)
count("R2-10", "Over the full horizon WiFo-2 is better than VP in 23 of the 28 cases", 23, vcount(ovu)["worse"], 28, len(ovu), ovu.attrs["src"] + ", VP worse = WiFo-2 better", cx=("ar_vp - model", "overall", "wifo2_all(u1_*)", "worse"))
mm = [u for u in UNITS.itertuples() if u.group in U1 and PAPER[u.set] in MEASURED]
best_pt = all(pooled(u.group, u.set, "model", "step1") < min(pooled(u.group, u.set, m, "step1") for m in ("hold", "ar_vp", "ar_dds_nz")) for u in mm)
mvp = Pq("ar_vp", "model", "step1", U1)
mvp = mvp[mvp.name.isin(MEASURED)]
man = Pq("ar_dds_nz", "model", "step1", U1)
man = man[man.name.isin(MEASURED)]
add("R2-11", "On the two measured sets WiFo-2 is the best single predictor in all eight cases", "count", "8 of 8 cases", f"WiFo-2 has the lowest step-1 NMSE of hold, VP and AR-N in {sum(pooled(u.group, u.set, 'model', 'step1') < min(pooled(u.group, u.set, m, 'step1') for m in ('hold', 'ar_vp', 'ar_dds_nz')) for u in mm)} of {len(mm)} cases; "
    f"verdict worse for VP in {vcount(mvp)['worse']} of {len(mvp)}, for AR-N in {vcount(man)['worse']} of {len(man)}", "task27_distribution.csv (step1 pooled_db); task27_pairs.csv; kaggle_task25_diffs.csv",
    best_pt and vcount(mvp)["worse"] == 8 and vcount(man)["worse"] == 8 and len(mm) == 8, "")
rng("R2-12", "it leads VP by 0.98 to 5.10~dB", "0.98", "5.10", mvp.a_minus_b_db, mvp.attrs["src"] + ", the 8 measured cases", " dB")
rng("R2-13", "and AR-N by 0.50 to 3.04~dB", "0.50", "3.04", man.a_minus_b_db, man.attrs["src"] + ", the 8 measured cases", " dB")
v1c = Pq("ar_vp", "model", "step1", U1C)
cv1c = vcount(v1c)
add("R2-14", "at 20~dB VP is better than WiFo in 13 of the 14 cases and tied in one", "count", "13 better, 1 tied of 14", f"{cv1c['better']} better, {cv1c['tied']} tied, {cv1c['worse']} worse of {len(v1c)}", v1c.attrs["src"],
    (cv1c["better"], cv1c["tied"]) == (13, 1) and len(v1c) == 14, "WiFo = the model of the groups u1c_s20_r50 and u1c_s20_r25 (WiFo-Base on the seven WiFo-2 sets)")
mh = Pq("model", "hold", "step1", U1C)
mh = mh[mh.name.isin(MEASURED)]
add("R2-15", "on the measured sets WiFo is worse than hold", "count", "worse in all four cases", f"verdicts {vcount(mh)}", mh.attrs["src"], vcount(mh)["worse"] == 4 and len(mh) == 4, "")
rng("R2-16", "by 1.24 to 4.14~dB", "1.24", "4.14", mh.a_minus_b_db, mh.attrs["src"], " dB")

# =============================================================================================== SECTION IV-C
bn1 = Pq("blend_dds_nz_fit", "model", "step1", U1)
bn_o = Pq("blend_dds_nz_fit", "model", "overall", U1)
cbo = vcount(bn_o)
add("R3-01", "Blend-N is better than WiFo-2 over the full horizon in all 28 cases", "count", "28 of 28", f"{cbo['better']} of {len(bn_o)}", bn_o.attrs["src"], cbo["better"] == 28 and count_row("blend_dds_nz_fit - model", "overall", "wifo2_all(u1_*)") == cbo, "")
add("R3-02", "and one step ahead in 26, with two ties (RTC3 at $L_f=4$)", "count + set names", "26 better; 2 ties = RTC3 at L_f = 4", f"{bc['better']} better, {bc['tied']} tied; tied cases {sorted(bn1[bn1.verdict == 'tied'].case)}",
    bn1.attrs["src"], bc["better"] == 26 and bc["tied"] == 2 and all(n.startswith("RTC3") and n.endswith("h4") for n in bn1[bn1.verdict == "tied"].case) and count_row("blend_dds_nz_fit - model", "step1", "wifo2_all(u1_*)") == bc, "")
for g_lab, gs, lo, hi in (("20", U1_20, "0.21", "7.84"), ("10", U1_10, "0.12", "4.74")):
    m = Pq("blend_dds_nz_fit", "model", "step1", gs)
    rng(f"R3-03{'a' if g_lab == '20' else 'b'}", f"by {lo} to {hi}~dB at {g_lab}~dB" if True else "", lo, hi, m[m.verdict == "better"].a_minus_b_db, m.attrs["src"] + f", verdict better ({int((m.verdict == 'better').sum())} of 14 cases)",
        f" dB; the range over all 14 cases incl. ties: {m.a_minus_b_db.abs().min():.4f} to {m.a_minus_b_db.abs().max():.4f}", unit=" dB") if False else None
    mb_ = m[m.verdict == "better"]
    rng(f"R3-03{'a' if g_lab == '20' else 'b'}", (f"by {lo} to {hi}~dB at 20~dB" if g_lab == "20" else f"by {lo} to {hi}~dB at 10~dB"), lo, hi, mb_.a_minus_b_db, m.attrs["src"] + f", verdict better ({len(mb_)} of 14 cases)",
        f"all 14 cases incl. ties: {m.a_minus_b_db.abs().min():.4f} to {m.a_minus_b_db.abs().max():.4f}", " dB")
S4 = {"DEC3", "QC17", "QC18", "QC19"}
ct = Pq("blend_holddd_nz_fit", "model", "step1", U1)
ct4 = ct[ct.name.isin(S4)]
bound("R3-04", "Ctrl gains at most 0.54~dB on WiFo-2", "0.54", [min(0, v) for v in ct4.a_minus_b_db] if False else (-ct4.a_minus_b_db).clip(lower=0).tolist(), ct4.attrs["src"] + ", DEC3 and QC17-QC19, 16 cases (gain = minus the difference)", unit=" dB",
      note=f"the largest value of the difference itself is {ct4.a_minus_b_db.max():+.4f} (a negative difference is a gain); sets in the rows: {sorted(set(ct4.name))}", extra=("On DEC3 and QC17--QC19",))
bc4 = Pq("blend_dds_nz_fit", "blend_holddd_nz_fit", "step1", U1)
bc4s = bc4[bc4.name.isin(S4)]
cbc4 = vcount(bc4s)
add("R3-05", "and Blend-N is better than Ctrl in all 16 cases", "count", "16 of 16", f"{cbc4['better']} of {len(bc4s)}", bc4s.attrs["src"] + ", DEC3 and QC17-QC19", cbc4["better"] == 16 and len(bc4s) == 16, "")
rng("R3-05b", "by 0.56 to 7.82~dB", "0.56", "7.82", bc4s.a_minus_b_db, bc4s.attrs["src"], " dB")
bm = Pq("blend_dds_nz_fit", "model", "step1", U1)
bm = bm[bm.name.isin(MEASURED)]
cm = ct[ct.name.isin(MEASURED)]
bcm = bc4[bc4.name.isin(MEASURED)]
rng("R3-06", "On the two measured sets Blend-N gains 0.12 to 0.40~dB", "0.12", "0.40", bm.a_minus_b_db, bm.attrs["src"] + ", the 8 measured cases", " dB")
rng("R3-07", "and Ctrl 0.07 to 0.37~dB", "0.07", "0.37", cm.a_minus_b_db, cm.attrs["src"] + ", the 8 measured cases", " dB")
add("R3-08a", "so that Blend-N leads Ctrl by only", "sign", "Blend-N has the lower NMSE (leads)", f"a - b for Blend-N minus Ctrl on the 8 measured cases: max {bcm.a_minus_b_db.max():+.4f}, verdicts {vcount(bcm)}", bcm.attrs["src"], bool((bcm.a_minus_b_db < 0).all()), "")
rng("R3-08", "0.02 to 0.18~dB: nearly all of the gain is denoising", "0.02", "0.18", bcm.a_minus_b_db, bcm.attrs["src"] + ", the 8 measured cases", " dB") if False else None
rng("R3-08", "by only 0.02 to 0.18~dB", "0.02", "0.18", bcm.a_minus_b_db, bcm.attrs["src"] + ", the 8 measured cases", " dB")
rt_c = ct[ct.name == "RTC3"]
rt_g = Pq("model_gain_fit", "model", "step1", U1)
rt_g = rt_g[rt_g.name == "RTC3"]
rt_b = bc4[bc4.name == "RTC3"]
rng("R3-09", "On RTC3, Ctrl gains 1.41 to 3.22~dB", "1.41", "3.22", rt_c.a_minus_b_db, rt_c.attrs["src"] + ", RTC3, 4 cases", " dB")
rng("R3-10", "and Gain alone 2.04 to 2.30~dB", "2.04", "2.30", rt_g.a_minus_b_db, rt_g.attrs["src"] + ", RTC3, 4 cases", " dB")
gg = gains[(gains.kind == "gain_fit") & (gains.step == 1) & (gains.set == "SionnaRT15") & gains.group.isin(U1)]
add("R3-11", "the fitted gain is about 0.95", "value", "about 0.95", f"fitted step-1 gain on RTC3 in the 4 cases: {sorted(round(float(v), 4) for v in gg.gain)}", "kaggle_task25_gains.csv (kind gain_fit, step 1, SionnaRT15, 4 groups)",
    len(gg) == 4 and all(fmt(v, 2) == "0.95" for v in gg.gain), "'about 0.95': every value prints as 0.95" if len(gg) == 4 and all(fmt(v, 2) == "0.95" for v in gg.gain) else "values do not all print as 0.95", "recomputed")
add("R3-12", "so WiFo-2 overestimates the amplitude there", "qualitative", "gain below 1 means the model amplitude is too large", f"all four gains are below 1: {bool((gg.gain < 1).all())}", "kaggle_task25_gains.csv", "match (qualitative)" if (gg.gain < 1).all() else "mismatch", "")
cbt = vcount(rt_b)
add("R3-13", "and Blend-N is tied with Ctrl in all four cases", "count", "4 of 4 tied", f"{cbt['tied']} of {len(rt_b)}", rt_b.attrs["src"] + ", RTC3", cbt["tied"] == 4 and len(rt_b) == 4, "")
combos = []
for grp in (U3, U3B):
    for stat in ("step1", "overall"):
        for other in ("model", "blend_holddd_nz_fit"):
            m = Pq("blend_dds_nz_fit", other, stat, [grp])
            combos.append((grp, stat, other, vcount(m)["better"], len(m)))
add("R3-14", "On the 18 WiFo sets Blend-N is better than the model and than Ctrl on every set, one step ahead and overall, for both models", "count", "18 of 18 in each of 8 comparisons",
    "; ".join(f"{g}/{s}/vs {o}: {b} of {n}" for g, s, o, b, n in combos), "kaggle_task25_diffs.csv: blend_dds_nz_fit - model and blend_dds_nz_fit - blend_holddd_nz_fit, step1 and overall, groups u3_s20_r50 and u3b_s20_r50",
    all(b == 18 and n == 18 for *_, b, n in combos), "")
g3 = Pq("blend_dds_nz_fit", "model", "step1", [U3])
g3b = Pq("blend_dds_nz_fit", "model", "step1", [U3B])
rng("R3-15", "At step~1 it gains 1.75 to 6.17~dB on WiFo", "1.75", "6.17", g3.a_minus_b_db, g3.attrs["src"], " dB")
rng("R3-16", "and 1.06 to 14.06~dB on WiFo-2", "1.06", "14.06", g3b.a_minus_b_db, g3b.attrs["src"], " dB")
c3_ = Pq("blend_holddd_nz_fit", "model", "step1", [U3])
c3b_ = Pq("blend_holddd_nz_fit", "model", "step1", [U3B])
bound("R3-17", "where Ctrl gains at most 2.29", "2.29", (-c3_.a_minus_b_db).clip(lower=0).tolist(), c3_.attrs["src"] + " (gain = minus the difference), WiFo", unit=" dB")
bound("R3-18", "and 1.11~dB", "1.11", (-c3b_.a_minus_b_db).clip(lower=0).tolist(), c3b_.attrs["src"] + " (gain = minus the difference), WiFo-2", unit=" dB")
n16 = Pq("blend_dds_nz16", "model", "step1", U1)
c16 = vcount(n16)
add("R3-19", "chosen on only 16 noisy samples, Blend-N is still better than WiFo-2 one step ahead in 26 of its 28 cases and tied in two", "count", "26 better, 2 tied of 28", f"{c16['better']} better, {c16['tied']} tied of {len(n16)}; n16 in the unit meta: {sorted(set(META_DF[META_DF.group.isin(U1)].n16))}",
    n16.attrs["src"], (c16["better"], c16["tied"]) == (26, 2) and len(n16) == 28 and set(META_DF.n16) == {16} and count_row("blend_dds_nz16 - model", "step1", "wifo2_all(u1_*)") == c16, "")

# =============================================================================================== SECTION IV-D


def perc(group, s, m, users):
    r = rate[(rate.group == group) & (rate.set == s) & (rate.users == users) & (rate.gamma_db == 10)]
    mm_ = r[r.method == m].iloc[0]
    return float(mm_.rate_loss_step1), float(mm_.rate_perfect_step1)


Us = {s: UMAX[("u1_s20_r50", s)] for s in PAPER}
share = {PAPER[s]: perc("u1_s20_r50", s, "model", Us[s]) for s in PAPER}
rng("R4-02", "At 20~dB and $L_f=8$, WiFo-2 loses 1.1 to 13.0\\% of the perfect-CSI rate", "1.1", "13.0", [100 * a / b for a, b in share.values()], "kaggle_task25_rate.csv: u1_s20_r50, gamma 10 dB, largest user count, rate_loss_step1 / rate_perfect_step1 of model, 7 sets", " %")


def reduction(group, s, m, users):
    a = perc(group, s, "model", users)[0]
    b = perc(group, s, m, users)[0]
    return 100 * (a - b) / a


red_b = {PAPER[s]: reduction("u1_s20_r50", s, "blend_dds_nz_fit", Us[s]) for s in PAPER}
red_c = {PAPER[s]: reduction("u1_s20_r50", s, "blend_holddd_nz_fit", Us[s]) for s in PAPER}
add("R4-03", "Blend-N lowers this loss on all seven sets", "count", "7 of 7", f"{sum(v > 0 for v in red_b.values())} of 7 sets have a lower loss", "kaggle_task25_rate.csv (rate_loss_step1, model and blend_dds_nz_fit)", all(v > 0 for v in red_b.values()) and len(red_b) == 7, "")
rng("R4-04", "by 9 to 82\\%", "9", "82", list(red_b.values()), "kaggle_task25_rate.csv: (model - blend_dds_nz_fit) / model, step 1, gamma 10 dB, u1_s20_r50, 7 sets", " %", nth=0)
add("R4-05", "whereas Ctrl raises it by 7\\% on RMC8", "value", "raises by 7% on RMC8", f"(model - Ctrl)/model on RMC8: {red_c['RMC8']:.4f}%", "kaggle_task25_rate.csv", red_c["RMC8"] < 0 and fmt(red_c["RMC8"], 0) == "7", "negative = raises")
rng("R4-06", "and lowers it by 1 to 28\\% elsewhere", "1", "28", [v for k, v in red_c.items() if k != "RMC8"], "kaggle_task25_rate.csv: (model - blend_holddd_nz_fit) / model, step 1, gamma 10 dB, u1_s20_r50, six other sets", " %")
rb = Rq("blend_dds_nz_fit", "model", "step1", U1)
crb = vcount(rb)
raised = rb[rb.a_minus_b_db > 0]
add("R4-07", "Over the 28 cases Blend-N lowers the one-step loss of WiFo-2 in 24 and raises it in four", "count", "24 lower, 4 raised", f"verdict better {crb['better']}, tied {crb['tied']}, worse {crb['worse']}; point difference above zero in {len(raised)} cases",
    rb.attrs["src"], crb["better"] == 24 and crb["worse"] == 4 and len(raised) == 4 and len(rb) == 28, "")
bound("R4-08", "by at most 0.0013~bit/s/Hz", "0.0013", raised.a_minus_b.tolist(), rb.attrs["src"] + ", the four raised cases", unit=" bit/s/Hz")
rbc = Rq("blend_dds_nz_fit", "blend_holddd_nz_fit", "step1", U1)
rbcm = rbc[rbc.name.isin(MEASURED)]
add("R4-09", "It loses less rate than Ctrl in all 28", "count", "28 of 28", f"verdict better in {vcount(rbc)['better']} of {len(rbc)}; point difference below zero in {int((rbc.a_minus_b < 0).sum())}", rbc.attrs["src"],
    vcount(rbc)["better"] == 28 and len(rbc) == 28, "")
rng("R4-10", "by only 0.001 to 0.003~bit/s/Hz on the measured sets", "0.001", "0.003", rbcm.a_minus_b.tolist(), rbcm.attrs["src"] + ", the 8 measured cases", " bit/s/Hz")
for gid, gname, lo, hi in (("a", U3, "36", "72"), ("b", U3B, "23", "85")):
    sets_ = [s for s in W18]
    red = {}
    for s in sets_:
        us = UMAX[(gname, s)]
        red[s] = reduction(gname, s, "blend_dds_nz_fit", us)
    rd_ = Rq("blend_dds_nz_fit", "model", "step1", [gname])
    add(f"R4-11{gid}", ("On the 18 WiFo sets Blend-N lowers the one-step loss on every set" if gid == "a" else "On the 18 WiFo sets Blend-N lowers the one-step loss on every set"), "count", "18 of 18",
        f"point reduction positive on {sum(v > 0 for v in red.values())} of 18; verdict better {vcount(rd_)['better']} of {len(rd_)} ({'WiFo' if gid == 'a' else 'WiFo-2'})", rd_.attrs["src"],
        all(v > 0 for v in red.values()) and vcount(rd_)["better"] == 18, "", nth=0)
    rng(f"R4-12{gid}", (f"by 36 to 72\\% for WiFo" if gid == "a" else "by 23 to 85\\% for WiFo-2"), lo, hi, list(red.values()), f"kaggle_task25_rate.csv: (model - blend_dds_nz_fit) / model, step 1, gamma 10 dB, {gname}, 18 sets", " %")
an_r = Rq("ar_dds", "model", "step1", U1_20)
can = vcount(an_r)
non = an_r[an_r.verdict != "better"]
add("R4-13", "AR-N alone loses less rate than WiFo-2 in 10 of the 14 cases at 20~dB, all but the measured sets", "count + set names", "10 of 14; the other four are the measured sets",
    f"verdict better {can['better']}, tied {can['tied']}, worse {can['worse']}; cases that are not better: {sorted(non.case)}", an_r.attrs["src"] + " (ar_dds = AR-N)", can["better"] == 10 and len(an_r) == 14 and set(non.name) == MEASURED and len(non) == 4, "")
g0, g20, gu2 = Rq("blend_dds_nz_fit", "model", "step1", U1, gamma=0), Rq("blend_dds_nz_fit", "model", "step1", U1, gamma=20), Rq("blend_dds_nz_fit", "model", "step1", U1, gamma=10, users=2)
add("R4-14", "Blend-N lowers the one-step loss of WiFo-2 in 20 of the 28 cases at $\\gamma=0$~dB and in 27 at 20~dB", "count", "20 of 28 at gamma 0; 27 of 28 at gamma 20",
    f"gamma 0: {vcount(g0)['better']} of {len(g0)}; gamma 20: {vcount(g20)['better']} of {len(g20)}", g0.attrs["src"] + " ; " + g20.attrs["src"],
    vcount(g0)["better"] == 20 and len(g0) == 28 and vcount(g20)["better"] == 27 and len(g20) == 28, "")
a8 = all(META[u.unit]["A"] >= 8 for u in UNITS.itertuples() if u.group in U1 and UMAX[(u.group, u.set)] > 2)
add("R4-15", "and with $U=2$ on the sets with eight or more antennas in 20 of 20", "count", "20 of 20", f"U = 2: {vcount(gu2)['better']} of {len(gu2)} better; the cells with a larger user count all have A >= 8: {a8}", gu2.attrs["src"],
    vcount(gu2)["better"] == 20 and len(gu2) == 20 and a8, "")
dec = {"hold": perc("u1_s20_r50", "O1drone", "hold", 4)[0], "model": perc("u1_s20_r50", "O1drone", "model", 4)[0]}
nm_diff = pooled("u1_s20_r50", "O1drone", "hold", "step1") - pooled("u1_s20_r50", "O1drone", "model", "step1")
add("R4-16", "On DEC3 hold loses less rate than WiFo-2 at step~1 although its NMSE is 11.6~dB higher", "value", "hold rate loss < WiFo-2; 11.6 dB",
    f"rate loss at step 1 (U = 4, gamma 10): hold {dec['hold']:.4f}, WiFo-2 {dec['model']:.4f}; NMSE hold minus WiFo-2 at step 1: {nm_diff:.4f} dB -> {fmt(nm_diff, 1)}", "kaggle_task25_rate.csv; task27_distribution.csv (step1 pooled_db), u1_s20_r50, O1drone",
    dec["hold"] < dec["model"] and fmt(nm_diff, 1) == "11.6", "")
sg = lambda m: float(sgcs[(sgcs.group == "u1_s20_r50") & (sgcs.set == "O1drone") & (sgcs.method == m) & (sgcs.step_0_is_the_mean_over_steps == 1)].sgcs_mean_over_test_half.iloc[0])
sgm = lambda m: float(sgcs[(sgcs.group == "u1_s20_r50") & (sgcs.set == "O1drone") & (sgcs.method == m) & (sgcs.step_0_is_the_mean_over_steps == 0)].sgcs_mean_over_test_half.iloc[0]) if (sgcs.step_0_is_the_mean_over_steps == 0).any() else float("nan")
add("R4-17", "its squared generalized cosine similarity with the true channel is 0.977, against 0.964 for WiFo-2", "value", "0.977 (hold); 0.964 (WiFo-2)", f"step 1: hold {sg('hold'):.6f}, WiFo-2 {sg('model'):.6f}",
    "kaggle_task25_sgcs.csv: u1_s20_r50, O1drone, step 1, methods hold and model", fmt(sg("hold"), 3) == "0.977" and fmt(sg("model"), 3) == "0.964", "")

# =============================================================================================== CONCLUSION AND LIMITATIONS
add("CON-01", "at 20~dB it beats WiFo on 16 of its 18 test sets and WiFo-2 on 14 of those sets and on four of its own seven", "count", "16 of 18; 14 of those; 4 of its 7", f"{c3['better']} of 18; {c3b['better']} of 18; {c1a['better']} of 7 (r25: {c1b['better']} of 7)",
    vp_m20.attrs["src"] + " ; " + vp_m3b.attrs["src"], (c3["better"], c3b["better"], c1a["better"]) == (16, 14, 4), "", "recomputed")
add("CON-02", "lowers the one-step error in 26 of 28 cases and the multi-user rate loss in 24", "count", "26 of 28; 24 of 28", f"error: {bc['better']} of {len(bn1)}; rate: {crb['better']} of {len(rb)}", bn1.attrs["src"] + " ; " + rb.attrs["src"],
    bc["better"] == 26 and crb["better"] == 24, "", "recomputed")
add("CON-03", "the AR part itself contributes only on the simulated and DeepMIMO sets; on the measured sets a denoised hold does almost as well", "qualitative", "AR part contributes on DEC3, QC17-QC19 only",
    f"Blend-N better than Ctrl in 16 of 16 cases on DEC3 and QC17-QC19; tied with Ctrl on RTC3 (4 of 4); leads by 0.02 to 0.18 dB on the measured sets", "rows R3-05, R3-08, R3-13", "match (qualitative)", "", "recomputed")
ar10 = Pq("ar_dds_nz", "model", "step1", U1_10)
ar10v = Pq("ar_dds_nz", "ar_vp", "step1", U1_10)
c_ar10, c_ar10v = vcount(ar10), vcount(ar10v)
add("CON-04", "The models are mostly ahead over the full horizon. WiFo-2 is also mostly ahead at 10~dB, where a noise-aware variant closes the gap only in part", "qualitative",
    "models mostly ahead of VP over the full horizon; WiFo-2 mostly ahead at 10 dB; AR-N closes the 10 dB gap only in part",
    f"full horizon, VP worse than the model: WiFo {ov[U3]['worse']} of 18, WiFo-2 on the WiFo sets {ov[U3B]['worse']} of 18, WiFo-2 on its 28 cases {vcount(ovu)['worse']} of 28; 10 dB step 1, VP vs WiFo-2 {s10['better']}/{s10['tied']}/{s10['worse']} of 14; "
    f"AR-N vs VP {c_ar10v['better']}/{c_ar10v['tied']}/{c_ar10v['worse']} (better/tied/worse), AR-N vs WiFo-2 {c_ar10['better']}/{c_ar10['tied']}/{c_ar10['worse']}",
    "task27_pairs.csv and kaggle_task25_diffs.csv (ar_vp - model, ar_dds - model, ar_vp - ar_dds_nz; read from ar_dds where identical)", vcount(ovu)["worse"] == 23 and s10["worse"] == 11 and c_ar10["worse"] == 8 and c_ar10v["better"] == 13,
    "AR-N is better than VP in 13 of 14 cases at 10 dB but still worse than WiFo-2 in 8 of 14: the gap is closed in part", "recomputed")
ar_m = Pq("ar_dds_nz", "model", "step1", U1)
ar_m = ar_m[ar_m.name.isin(MEASURED)]
ar_mo = Pq("ar_dds_nz", "model", "overall", U1)
ar_mo = ar_mo[ar_mo.name.isin(MEASURED)]
add("CON-05", "and ahead in every case on the two measured sets", "qualitative", "WiFo-2 is ahead of VP (and of AR-N) in every case on the two measured sets",
    f"WiFo-2 vs VP (8 cases): VP worse in {mc['worse']} at step 1 and {mco['worse']} overall; WiFo-2 vs AR-N: AR-N worse in {vcount(ar_m)['worse']} of {len(ar_m)} at step 1 and {vcount(ar_mo)['worse']} of {len(ar_mo)} overall",
    meas.attrs["src"] + " ; " + ar_m.attrs["src"], mc["worse"] == 8 and mco["worse"] == 8 and vcount(ar_m)["worse"] == 8 and vcount(ar_mo)["worse"] == 8,
    "the subject is WiFo-2 (previous sentence of the paragraph: 'WiFo-2 is also mostly ahead at 10 dB')", "recomputed")
external("COD-01", "The code and the per-sample results are available at \\url{https://github.com/Sakshamraina07/ECE-Letter}", "code and per-sample results are available at https://github.com/Sakshamraina07/ECE-Letter",
         "task28_text_checks_v6_5.csv rows C08, C08a (URL string); the repository is not published", "statement about a repository that does not exist yet when this audit is written; the URL string is checked in the static checks, "
         "the contents of the repository (code, per-sample results) are checked in the release folder, not in results/", "new in version 6.4")
add("LIM-01", "Only two of the 25 sets are measured", "count", "two of 25", "25 sets; measured = RMC8, RMC9 (external)", "header of final_text_from_planning_v6.tex", "external (not in results/)", "", "carried from version 5.1 (CON-06)")
add("LIM-02", "AR-N was run with orders up to $L_h/2$ only", "design", "orders up to L_h/2", f"largest candidate order = L_h/2 in all 78 units: {mx}", "unit meta grid (zip)", mx, "", "recomputed")
external("LIM-03", "The WiFo-2 model tested is the largest released one", "Base-Dense is the largest released checkpoint", "version 5.1 audit row CON-07", "statement about the release", "carried from version 5.1 (CON-07)")
external("LIM-04", "D1--D16 favour WiFo", "D1-D16 are test splits of WiFo's pretraining configurations", "version 5.1 audit row DAT-05", "statement about the pretraining data", "carried from version 5.1")
external("LIM-05", "The blend needs a few noisy samples from the target configuration", "16 noisy samples suffice (R3-19)", "see R3-19", "statement of design", "recomputed")

# =============================================================================================== CAPTIONS
add("CAP-01", "WiFo and WiFo-2 on the 18 WiFo test sets: step-1 NMSE (dB) on the test half, 20~dB observation noise, history and horizon of equal length", "count / design", "18 sets; 20 dB; L_h = L_f",
    f"{len(set(cells[cells.group == U3].set))} sets in u3 and u3b; snr {sorted(set(META_DF[META_DF.group.isin([U3, U3B])].snr_db))}; L = fut in all 36 cells: {bool((META_DF[META_DF.group.isin([U3, U3B])].L == META_DF[META_DF.group.isin([U3, U3B])].fut).all())}",
    "kaggle_task25_cells.csv; unit meta", set(META_DF[META_DF.group.isin([U3, U3B])].snr_db) == {20.0} and bool((META_DF[META_DF.group.isin([U3, U3B])].L == META_DF[META_DF.group.isin([U3, U3B])].fut).all()), "", "carried from version 5.1 (CAP-03, CAP-04)")
add("CAP-02", "WiFo-2 on its seven zero-shot time-domain test sets, 8 observed and 8 predicted samples", "count", "7 sets; 8 observed, 8 predicted", f"u1_s20_r50: L {sorted(set(META_DF[META_DF.group == 'u1_s20_r50'].L))}, fut {sorted(set(META_DF[META_DF.group == 'u1_s20_r50'].fut))}, 7 sets",
    "unit meta", set(META_DF[META_DF.group.isin(['u1_s20_r50', 'u1_s10_r50'])].L) == {8} and set(META_DF[META_DF.group.isin(['u1_s20_r50', 'u1_s10_r50'])].fut) == {8}, "", "carried from version 5.1 (CAP-05, CAP-07)")
add("CAP-03", "multi-user rate loss one step ahead (bit/s/Hz per user, $\\gamma=10$~dB, 20~dB observation noise)", "design", "gamma 10 dB, 20 dB", "Table II rate columns: u1_s20_r50, gamma 10, step 1, largest user count (see CAP-05)", "task27_table_wifo2_v6_values.csv", "match (design)", "", "carried from version 5.1 (CAP-06)")


def tex_cells(path):
    out = {}
    for l in open(path, encoding="utf-8").read().splitlines():
        if l.endswith(r"\\") and "&" in l and not l.startswith(" &") and not l.startswith("Set &"):
            parts = [p.strip() for p in l.rstrip("\\").split("&")]
            cells_ = [(p.replace(r"\textbf{", "").replace("}", "").replace("$-$", "-").strip(), "textbf" in p) for p in parts]
            out[cells_[0][0]] = cells_[1:]
    return out


def rnd2(x, nd):
    s = fmt(x, nd)
    return ("-" + s) if x < 0 and float(s) != 0 else s


# Table I
tI = tex_cells(os.path.join(P, "table_wifo_v6.tex"))
colsI = (("hold", U3B), ("ar_vp", U3B), ("ar_dds_nz", U3B), ("model", U3), ("model", U3B), ("blend_dds_nz_fit", U3B))
bad_I, bold_bad_I = 0, 0
for s in W18:
    vals = [pooled(g, s, m, "step1") for m, g in colsI]
    exp = [rnd2(v, 2) for v in vals]
    got = [c[0] for c in tI[s]]
    bold = [c[1] for c in tI[s]]
    best = min((1, 2, 3, 4), key=lambda i: vals[i])
    bad_I += sum(e != g for e, g in zip(exp, got))
    bold_bad_I += sum(b != (i == best) for i, b in enumerate(bold))
add("CAP-04", "Lowest value among VP, AR-N, WiFo and WiFo-2 in bold", "design", "bold = lowest of VP, AR-N, WiFo, WiFo-2 in each row; table cells = step-1 NMSE",
    f"Table I: {18 * 6} printed cells compared with the rounded pooled values, {bad_I} differ; bold flag differs in {bold_bad_I} of {18 * 6} cells", "paper/table_wifo_v6.tex against task27_distribution.csv (step1 pooled_db; WiFo from u3_s20_r50, the rest from u3b_s20_r50)", bad_I == 0 and bold_bad_I == 0, "", "recomputed")
# Table II
tII = tex_cells(os.path.join(P, "table_wifo2_v6.tex"))
bad_II, bold_bad_II = 0, 0
for name, s in ((PAPER[k], k) for k in PAPER):
    spec = [("u1_s20_r50", "step1", m) for m in ("hold", "ar_vp", "ar_dds_nz", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")] + [("u1_s20_r50", "overall", m) for m in ("ar_vp", "model", "blend_dds_nz_fit")] \
        + [("u1_s10_r50", "step1", m) for m in ("ar_dds_nz", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")]
    vals = [pooled(g, s, m, st) for g, st, m in spec]
    exp = [rnd2(v, 2) for v in vals] + [fmt(perc("u1_s20_r50", s, m, Us[s])[0], 3) for m in ("model", "blend_holddd_nz_fit", "blend_dds_nz_fit")]
    got = [c[0] for c in tII[name]][1:]       # first cell after the set name is the source column
    bold = [c[1] for c in tII[name]][1:]
    bests = {min((1, 2, 3), key=lambda i: vals[i]), 3 + 0 + 0 if False else None}
    b1 = min((1, 2, 3), key=lambda i: vals[i])                      # VP, AR-N, WiFo-2 in the 20 dB step-1 block
    b2 = min((6, 7), key=lambda i: vals[i])                         # VP, WiFo-2 in the full-horizon block (positions 6 and 7)
    b3 = min((9, 10), key=lambda i: vals[i])                        # AR-N, WiFo-2 in the 10 dB block (positions 9 and 10)
    expb = [i in (b1, b2, b3) for i in range(16)]
    bad_II += sum(e != g for e, g in zip(exp, got))
    bold_bad_II += sum(b != e for b, e in zip(bold, expb))
add("CAP-05", "Lowest value among the single predictors (VP, AR-N, WiFo-2) of each NMSE group in bold", "design", "bold = lowest single predictor shown in each NMSE group; cells as in the files",
    f"Table II: {7 * 16} printed cells compared with the rounded values, {bad_II} differ; bold flag differs in {bold_bad_II} of {7 * 16}", "paper/table_wifo2_v6.tex against task27_distribution.csv and kaggle_task25_rate.csv", bad_II == 0 and bold_bad_II == 0, "", "recomputed")
fg = pd.read_csv(os.path.join(R, "task27_fig_gap_vs_hold_values.csv"))
add("CAP-06", "WiFo and WiFo-2 on the 18 WiFo sets and WiFo-2 on its seven sets. Below zero, VP is better.", "count", "18 + 18 + 7 points at 20 dB with L_h = L_f; negative = VP better",
    f"{len(fg)} points: {fg.groupby('series').size().to_dict()}; groups {sorted(set(fg.group))}; sign check: vp_minus_model_db = vp - model on all points: {bool((abs(fg.vp_minus_model_db - (fg.vp_step1_db - fg.model_step1_db)) < 1.1e-4).all())}",
    "task27_fig_gap_vs_hold_values.csv", len(fg) == 43 and set(fg.group) == {U3, U3B, "u1_s20_r50"} and bool((abs(fg.vp_minus_model_db - (fg.vp_step1_db - fg.model_step1_db)) < 1.1e-4).all()), "", "recomputed")
fp = pd.read_csv(os.path.join(R, "task27_fig_per_step_values.csv"))
add("CAP-07", "with WiFo-2 at 20~dB, $L_h=L_f=8$, on a measured set (RMC8, left) and a simulated set (QC17, right)", "design", "WiFo-2, 20 dB, (8, 8); RMC8 measured, QC17 simulated",
    f"panels {sorted(set(fp.panel))}; groups {sorted(set(fp.group))} (20 dB, ratio 0.5 = L_h = L_f = 8)", "task27_fig_per_step_values.csv", set(fp.panel) == {"RMC8", "QC17"} and set(fp.group) == {"u1_s20_r50"}, "'measured' / 'simulated' are external", "carried from version 5.1 (CAP-02)")

def agg(cid, regex, kind, tval, cval, src, ok, note="", origin="recomputed"):
    ms = list(re.finditer(regex, FLAT))
    if not ms:
        MISSING.append((regex, 0))
        return
    SPANS.extend(m.span() for m in ms)
    locs = sorted({where(m.start()) for m in ms})
    ROWS.append(dict(id=cid, location="; ".join(locs), sentence=f"{len(ms)} occurrences, first: {sentence_at(ms[0].start())}", claim=f"every occurrence of /{regex}/", kind=kind, value_in_text=tval,
                     value_from_files=cval, source=src, match=("match" if ok is True else "mismatch" if ok is False else ok), origin=origin, note=note))


agg("SET-01", r"20~dB", "setting", "noise level 20 dB wherever '20~dB' appears (main setting of the WiFo sets and of the 20-dB u1 groups)",
    f"snr_db in the unit meta: groups u3_s20_r50, u3b_s20_r50, u1_s20_r50, u1_s20_r25, u1c_s20_r50, u1c_s20_r25 -> {sorted(set(META_DF[META_DF.group.str.contains('_s20_')].snr_db))}", "unit meta (zip)",
    set(META_DF[META_DF.group.str.contains("_s20_")].snr_db) == {20.0}, "occurrences that carry a count or a range are checked in their own rows; this row checks the setting only")
agg("SET-02", r"10~dB", "setting", "noise level 10 dB wherever '10~dB' appears (u1 groups at 10 dB)",
    f"snr_db in the unit meta: groups u1_s10_r50, u1_s10_r25 -> {sorted(set(META_DF[META_DF.group.str.contains('_s10_')].snr_db))}", "unit meta (zip)",
    set(META_DF[META_DF.group.str.contains("_s10_")].snr_db) == {10.0}, "occurrences that carry a count or a range are checked in their own rows; this row checks the setting only")
agg("SET-03", r"\b18 (?:WiFo |test )sets", "count", "18 sets in WiFo's repository", f"{len(set(cells[cells.group == U3].set))} sets in u3_s20_r50 and {len(set(cells[cells.group == U3B].set))} in u3b_s20_r50; names {sorted(set(cells[cells.group == U3].set), key=lambda x: int(x[1:]))}",
    "kaggle_task25_cells.csv", len(set(cells[cells.group == U3].set)) == 18 and len(set(cells[cells.group == U3B].set)) == 18, "")
need = {"blend_holddd_nz_fit", "model_gain_fit"}
add("DES-01", "two controls are fitted in the same way", "count", "two controls (Ctrl, Gain)", f"methods present in the files: {sorted(need & set(cells.method))} (Ctrl = blend_holddd_nz_fit, Gain = model_gain_fit)", "kaggle_task25_cells.csv", need <= set(cells.method),
    "that they are fitted on the selection half against the noisy future channel is a design statement of task25_core.py (revision 25b), not a number", "recomputed")
agg("SET-04", r"two measured sets", "count", "two measured sets", f"sets with a measured repository name (RM_070703, RM_070704) in u1_s20_r50: {sorted(s for s in set(cells[cells.group == 'u1_s20_r50'].set) if s.startswith('RM_'))}",
    "kaggle_task25_cells.csv (set names); that they are measurements is external", "external", "external: 2 sets carry the names RM_070703 and RM_070704; 'measured' is not derivable from results/")


# ----------------------------------------------------------------------------- coverage of the number tokens
excl = [m.span() for m in re.finditer(r"\\(?:cite|ref|eqref|label|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", FLAT)]
excl += [m.span() for m in re.finditer(r"\$[^$]*\$", FLAT)]
excl += [m.span() for m in re.finditer(r"\\begin\{equation\}.*?\\end\{equation\}", FLAT)]
excl += [m.span() for m in re.finditer(r"(Section|Release|Table|Fig\.|Eq\.|Algorithm|Alg\.)~?\s?[IVX0-9\\]+", FLAT)]
excl += [m.span() for m in re.finditer(r"\[CAPTION [a-z0-9_]*\]", FLAT)]
excl += [m.span() for m in re.finditer(r"\\IEEEPARstart|3GPP|step~1|step~\\?1", FLAT)]
WORDS = r"two|three|four|five|six|seven|eight|nine|ten|twice|twelve"
tok = [m for m in re.finditer(rf"(?<![A-Za-z\-\\_/{{}}\d])(?:\d[\d,]*(?:\.\d+)?|\b(?:{WORDS})\b)", FLAT)]
unc = []
for m in tok:
    p0 = m.start()
    if any(a <= p0 < b for a, b in SPANS) or any(a <= p0 < b for a, b in excl):
        continue
    unc.append((p0, m.group(0), FLAT[max(0, p0 - 40):p0 + 40]))
ROWS.append(dict(id="COV-00", location="whole text", sentence="(coverage check)", claim="every number token and number word of the text (abstract to limitations, captions)", kind="coverage",
                 value_in_text="every token covered by a claim span", value_from_files=f"{len(tok)} tokens, {len(unc)} not covered by a row", source="paper/body_v6.tex, two captions",
                 match="match" if not unc else "mismatch", origin="recomputed",
                 note=("not covered: " + " | ".join(f"{t} @ ...{c}..." for _, t, c in unc[:60])) if unc else "tokens inside citation keys, references, labels, math, 'Section/Table/Fig' labels and set names are not counted"))
maths = [m for m in re.finditer(r"\$[^$]*\$", FLAT) if re.search(r"\d", m.group(0))]
uncm = [m for m in maths if not any(a < m.end() and m.start() < b for a, b in SPANS)]
ROWS.append(dict(id="COV-01", location="whole text", sentence="(coverage check)", claim="every inline formula that contains a digit", kind="coverage", value_in_text="every such formula lies inside a claim span or a setting row",
                 value_from_files=f"{len(maths)} formulas, {len(uncm)} outside every row", source="paper/body_v6.tex, two captions", match="match" if not uncm else "mismatch", origin="recomputed",
                 note=("not covered: " + " | ".join(m.group(0) + " @ ..." + FLAT[max(0, m.start() - 50):m.start()] for m in uncm)) if uncm else "formulas such as $L_h$, $L_f$, $\\gamma$ without a digit are not counted"))
SETRE = re.compile(r"\b(?:D\d{1,2}|QC\d{2}|RMC\d|RTC\d|DEC\d)\b")
sn = [m for m in SETRE.finditer(FLAT) if not re.match(r"\[CAPTION", FLAT[m.start() - 1:m.start() + 9])]
valid = {f"D{i}" for i in range(1, 19)} | set(PAPER.values())
bad_names = sorted({m.group(0) for m in sn} - valid)
uncs = [m for m in sn if not any(a <= m.start() < b for a, b in SPANS)]
ROWS.append(dict(id="COV-02", location="whole text", sentence="(coverage check)", claim="every set name in the text", kind="coverage", value_in_text=f"{len(sn)} mentions of {len(set(m.group(0) for m in sn))} names",
                 value_from_files=f"names not in the repository naming map: {bad_names}; mentions outside every claim row: {len(uncs)}" + (" " + " | ".join(m.group(0) + " @ ..." + FLAT[max(0, m.start() - 50):m.start()] for m in uncs[:30]) if uncs else ""),
                 source="kaggle_task25_cells.csv (set names), header of final_text_from_planning_v6.tex (D17-D19 = QC17-QC19, O1drone = DEC3, SionnaRT15 = RTC3, RM_070703 = RMC8, RM_070704 = RMC9)",
                 match="match" if not bad_names and not uncs else "mismatch", origin="recomputed", note=""))
if MISSING:
    for sn, k in MISSING:
        print("MISSING SNIPPET:", repr(sn), k)
    stop(f"{len(MISSING)} snippet(s) not found in the text")

# ----------------------------------------------------------------------------- item 3: the four statements
ST = []
# (a)
ST.append(["a", "on the WiFo sets, VP ties or loses to a model only where the step-1 NMSE of hold is below -14 dB, and beats both models on the other 14",
           "true" if a_ok else "false",
           "sets where VP is not better than WiFo or than WiFo-2 at step 1: " + "; ".join(f"{s} (hold {holds[s]:.2f}; vs WiFo {dict((r[0], r[2]) for r in rows_a)[s]}, vs WiFo-2 {dict((r[0], r[3]) for r in rows_a)[s]})" for s in sorted(notbest))
           + f". The other {len(others)} sets: VP better than both; their hold step-1 NMSE lies between {min(holds[s] for s in others):.2f} and {max(holds[s] for s in others):.2f} dB (all above -14). Sets with hold below -14: "
           + str(sorted(s for s in W18 if holds[s] < -14)),
           "task27_pairs.csv (ar_vp - model, step1, u3 and u3b); task27_distribution.csv (hold step1 pooled_db, u3)"])
# (b)
tied_b = bn1[bn1.verdict == "tied"]
ST.append(["b", "the two ties of Blend-N against WiFo-2 at step 1 are RTC3 with 4 predicted samples", "true" if (len(tied_b) == 2 and all(n.startswith("RTC3") and n.endswith("h4") for n in tied_b.case)) else "false",
           f"Blend-N minus WiFo-2, step 1, 28 u1 cases: better {bc['better']}, tied {bc['tied']}, worse {bc['worse']}; tied cases: {sorted(tied_b.case)} (h4 = L_f 4, h8 = L_f 8); differences {[round(float(v), 4) for v in tied_b.a_minus_b_db]}",
           bn1.attrs["src"]])
# (c)
rpos = rb[rb.a_minus_b > 0]
rw = rb[rb.verdict == "worse"]
okc = len(rw) == 4 and all((n.split("@")[0] in MEASURED) and ("10dB" in n) for n in rw.case) and set(rpos.case) == set(rw.case)
ST.append(["c", "the four cases where Blend-N raises the rate loss of WiFo-2 are the measured sets at 10 dB", "true" if okc else "false",
           f"Blend-N minus WiFo-2, rate loss at step 1, gamma 10 dB, largest user count, 28 cases: better {crb['better']}, tied {crb['tied']}, worse {crb['worse']}; cases with a positive point difference: "
           f"{[(c, round(float(v), 5)) for c, v in zip(rpos.case, rpos.a_minus_b)]}; verdict worse: {sorted(rw.case)}", rb.attrs["src"]])
# (d)
rpos_d = an_r[an_r.a_minus_b > 0]
rw_d = an_r[an_r.verdict == "worse"]
okd = len(rw_d) == 4 and all(n.split("@")[0] in MEASURED for n in rw_d.case) and set(rpos_d.case) == set(rw_d.case)
ST.append(["d", "the four cases where AR-N loses more rate than WiFo-2 at 20 dB are the measured sets", "true" if okd else "false",
           f"AR-N (ar_dds; ar_dds_nz is identical in 78/78 units) minus WiFo-2, rate loss at step 1, gamma 10 dB, largest user count, the 14 cases at 20 dB: better {can['better']}, tied {can['tied']}, worse {can['worse']}; "
           f"cases with a positive point difference: {[(c, round(float(v), 5)) for c, v in zip(rpos_d.case, rpos_d.a_minus_b)]}; verdict worse: {sorted(rw_d.case)}", an_r.attrs["src"]])

# ----------------------------------------------------------------------------- write
HEAD_ = ["id", "location", "sentence", "claim", "kind", "value_in_text", "value_from_files", "source", "match", "origin", "note", "change_vs_v6_4"]


def csv_text(head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def write_once(path, head, rows):
    t = csv_text(head, rows)
    if os.path.exists(path):
        if open(path, newline="", encoding="utf-8").read() != t:
            stop(f"{path} exists with different content; nothing is overwritten")
        print(f"  {path}: exists, identical, left as it is")
    else:
        with open(path, "x", newline="", encoding="utf-8") as f:
            f.write(t)
        print(f"  {path}: written, {len(rows)} rows, {os.path.getsize(path):,} bytes")


for r in ROWS:
    if r["match"].startswith("match") and r["match"] != "match":
        r["note"] = f"[{r['match']}] " + r["note"]
        r["match"] = "match"
    if r["match"].startswith("external"):
        r["match"] = "external"
prev = pd.read_csv(OUT_PREV, keep_default_na=False).set_index("id")
for r in ROWS:
    if r["id"] not in prev.index:
        r["change_vs_v6_4"] = "new row"
        continue
    o = prev.loc[r["id"]]
    r["change_vs_v6_4"] = ("sentence changed" if re.sub(r"\s+", " ", str(o.sentence)) != re.sub(r"\s+", " ", r["sentence"]) else
                             "result changed" if o.match != r["match"] else
                             "values changed" if (str(o.value_in_text) != str(r["value_in_text"]) or str(o.value_from_files) != str(r["value_from_files"])) else "unchanged")
REMOVED = [i for i in prev.index if i not in {r["id"] for r in ROWS}]
ids = [r["id"] for r in ROWS]
if len(ids) != len(set(ids)):
    stop("duplicate ids: " + str([i for i in ids if ids.count(i) > 1]))
if "--show" in sys.argv:
    for r in ROWS:
        print(f"[{r['id']}] {r['match']} | {r['location']} | {r['claim'][:80]}\n    text : {r['value_in_text']}\n    files: {str(r['value_from_files'])[:420]}" + (f"\n    note : {r['note'][:300]}" if r['note'] else ""))
if "--dry" in sys.argv:
    print("DRY RUN: nothing written")
else:
    write_once(OUT, HEAD_, [[r[k] for k in HEAD_] for r in ROWS])
    write_once(OUT_ST, ["statement", "text", "result", "evidence", "source"], ST)

from collections import Counter
cnt = Counter(r["match"] for r in ROWS)
print(f"\nAUDIT rows: {len(ROWS)}; by match: {dict(cnt)}; change vs v6.4: {dict(Counter(r['change_vs_v6_4'] for r in ROWS))}; removed ids: {REMOVED}")
print("\nMISMATCHES")
for r in ROWS:
    if r["match"] == "mismatch":
        print(f"  {r['id']}  [{r['location']}] {r['claim'][:90]}\n      text: {r['value_in_text']}\n      files: {r['value_from_files']}\n      {r['note']}")
print("\nSTATEMENTS")
for s in ST:
    print(f"  ({s[0]}) {s[2].upper()}: {s[1]}\n      {s[3]}")

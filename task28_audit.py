"""Task 28 (extended in Task 33, Task 37, Task 37b, Task 37c and Task 37d), items 2 and 3: audit of every number, count, range and set name in version 7.3 of the letter (paper/body_v6.tex, abstract to
acknowledgment, and the captions of paper/table_wifo_v6.tex and paper/table_wifo2_v6.tex), and the four statements of item 3.

    python task28_audit.py            # --dry: compute and print, write nothing; --show: print every row

Reads (never modifies): paper/body_v6.tex, paper/table_wifo_v6.tex, paper/table_wifo2_v6.tex, results/task27_{counts,pairs,distribution,autocorr}.csv,
results/task27_table_wifo{,2}_v6_values.csv, results/task27_fig_{gap_vs_hold,per_step}_values.csv, results/kaggle_task25_{cells,diffs,rate,rate_diffs,rate_steps,sgcs,gains,roots,
gram_diag,nz_choices,orders,weights,sets,steps,ext_orders}.csv, results/task34_vp_{rate,rate_diffs,sgcs}.csv, results/task36_{nmse,diffs,antenna_copies}.csv, results/task38_{nmse,nmse_diffs}.csv,
results/task37_numbers.csv, results/final_text_audit_v5_1.csv (claims unchanged from version 5.1), results/final_text_audit_v7_2.csv (for the column change_vs_v7_2),
kaggle/task25_outputs.zip (meta of the 78 unit files and the per-sample errors).
Writes: results/final_text_audit_v7_3.csv        one row per claim: id, location, sentence, claim, kind, value_in_text, value_from_files, source, match, origin, note, change_vs_v7_2
        results/task28_statements_v7_3.csv       evidence for the four statements (a) to (d)
Neither file is overwritten: the script stops if one exists with other content. The text is not edited.

Rules. NMSE in dB on the test half; better / tied / worse are the verdicts of the project's bootstrap rule (wider of the paired and the circular-block 95 % interval, 2,000
resamples, seed 1234) as stored in kaggle_task25_diffs.csv, task27_pairs.csv, task36_diffs.csv, task38_nmse_diffs.csv and kaggle_task25_rate_diffs.csv, task34_vp_rate_diffs.csv;
a pair stored in the other order is flipped (difference negated, better and worse exchanged). Rate claims use the cell's largest user count and gamma = 10 dB unless the text says
otherwise. A range or bound in the text is checked as the text states it: the values it covers are rounded half up to the printed digits, the printed ends must be the smallest and
the largest rounded value (a range whose end is not reached, or that does not contain a covered value, is a mismatch). Magnitudes are used for "by x to y dB". "match" needs the
stated value and the computed value to print identically. Claims carried unchanged from version 5.1 take the verdict of the version 5.1 row, after the stated string is found in the text.
AR-N = ar_dds_nz; the unit files hold per-sample errors of ar_dds_nz and ar_dds, and the script checks that they are identical in all 78 cells, so every pair and every rate
(rates exist for ar_dds only) of AR-N is read from the ar_dds rows.
Version 7.0 (Task 37): many numbers were first computed by task37_numbers.py (results/task37_numbers.csv, keys). For every claim that names such a KEY, this script computes the
value a second time from the underlying files with its own code and requires text, second computation and KEY to print identically; the row says so in value_from_files.
Version 7.1 (Task 37b): seven wordings of version 7.0 were softened (abstract; IV-B "per set and setting"; IV-C "50 to 90%"; IV-D "better ... in three of the 10 cases" and "a complex gain common
to the antennas, which matters little for precoding"; Conclusion "mostly gone" and "mainly"). The one new number, "50 to 90%", is computed in row R3-08e: for each of the eight measured cells (groups u1_*,
released inputs) 100 x (step-1 NMSE of WiFo-2 minus that of Ctrl) / (step-1 NMSE of WiFo-2 minus that of Blend-N), in dB, from the pooled values (task27_distribution.csv, 6 decimals) and a second time
from the per-sample errors of the unit files at full precision; the smallest and the largest, rounded half up to whole percent, must print 50 and 90. The column of version 7.1 compared with the audit of 7.0.
Version 7.2 (Task 37c): four wordings of version 7.1 were made factual (abstract "and always on measured sets" and "on measured sets a control gives most of the gain"; IV-C "50 to 90% of the gain needs no
extrapolation"; Conclusion "contributes mainly on the QuaDRiGa and DeepMIMO sets"). The numbers are those of 7.1 (rows R3-08e, R3-14, R3-05); the rows ABS-05, ABS-06, R3-08e and CON-03 carry the new snippets and
state the extra support (cells above 50%, pooled share, Ctrl without an AR predictor, the 18 WiFo sets). The column of version 7.2 compared with the audit of 7.1.
Version 7.3 (Task 37d): one wording of the abstract was scoped to one step ("helps; there, a control gives most of the one-step gain"; 'there' = on measured sets, the last words of the sentence before). The numbers are
those of 7.2; row ABS-06 carries the new snippet and, for comparison, the share of the gain that Ctrl reaches in the NMSE over the full horizon. The column change_vs_v7_2 compares with the audit of 7.2.
The rows about other papers are "external" (source of v7_0_changes.txt in the note), never "match". The measured sets RM_070703 (RMC8) and RM_070704 (RMC9) are single-antenna links stored
as four identical antennas (Task 36); they are left out of every multi-user rate claim.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task15b_core as t15          # noqa: E402  (bootstrap indices and the verdict rule, for the second computations that need a verdict)

R, P = "results", "paper"
OUT = os.path.join(R, "final_text_audit_v7_3.csv")          # Task 37d: version 7.3 of the text; the files of Tasks 28 to 37c are kept as they are
OUT_PREV = os.path.join(R, "final_text_audit_v7_2.csv")
OUT_ST = os.path.join(R, "task28_statements_v7_3.csv")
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
steps, rsteps = rd("kaggle_task25_steps.csv"), rd("kaggle_task25_rate_steps.csv")
ext = rd("kaggle_task25_ext_orders.csv")
vrate, vdiff, vsgcs = rd("task34_vp_rate.csv"), rd("task34_vp_rate_diffs.csv"), rd("task34_vp_sgcs.csv")
t36n, t36d, t36c = rd("task36_nmse.csv"), rd("task36_diffs.csv"), rd("task36_antenna_copies.csv")
t38n, t38d = rd("task38_nmse.csv"), rd("task38_nmse_diffs.csv")
N37 = rd("task37_numbers.csv", dtype=str, keep_default_na=False).set_index("key")          # the first computation of the numbers of version 7.0 (task37_numbers.py)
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
    META[u.unit].update({k: m.get(k) for k in ("noise_seed", "noise_mode")})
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
caps = {}
for name in ("table_wifo_v6", "table_wifo2_v6"):
    t = open(os.path.join(P, name + ".tex"), encoding="utf-8").read()
    caps[name] = re.search(r"\\caption\{(.*?)\}\n", t, re.S).group(1).strip()
FLAT = re.sub(r"\s+", " ", body).strip()
CAPSTART = len(FLAT) + 1
FLAT += " " + " ".join(f"[CAPTION {k}] {v}" for k, v in caps.items())
HEAD = [(m.start(), m.group(1)) for m in re.finditer(r"\\(?:sub)?section\*?\{([^}]*)\}", FLAT)]
ROMAN = {"Task, Data and Protocol": "Section II", "Predictors": "Section III", "Results": "Section IV", "One Step Ahead and Full Horizon on the WiFo Sets": "Section IV-A",
         "WiFo-2 on Its Own Test Sets": "Section IV-B", "What Blending Adds": "Section IV-C", "Multi-User Rate": "Section IV-D", "Conclusion": "Conclusion",
         "Introduction": "Introduction", "Acknowledgment": "Acknowledgment"}
SPANS = []
ROWSPAN = []


def where(pos):
    if pos >= CAPSTART:
        k = FLAT.rfind("[CAPTION ", 0, pos + 1)
        return "Caption " + FLAT[k + 9:FLAT.index("]", k)]
    loc = "Abstract"
    for p_, h in HEAD:
        if p_ <= pos:
            loc = ROMAN.get(h, h)
    if "\\textit{Limitations.}" in FLAT and pos >= FLAT.index("\\textit{Limitations.}") and loc != "Acknowledgment":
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
    ROWSPAN.append((cid, pos, pos + len(snip)))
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


def kv(key):
    """Value of a row of results/task37_numbers.csv (the first computation of the numbers of version 7.0)."""
    return N37.loc[key, "value"]


def k_counts(key):
    m = re.fullmatch(r"(\d+) better, (\d+) tied, (\d+) worse", kv(key))
    return dict(zip(("better", "tied", "worse"), map(int, m.groups())))


def k_range(key):
    """The two printed ends of a key range as magnitudes, smaller first ('-0.52 to -0.18' -> 0.18, 0.52)."""
    m = re.fullmatch(r"(-?[\d.]+) to (-?[\d.]+)", kv(key))
    return tuple(sorted(abs(float(x)) for x in m.groups()))


def k_ints(key):
    return [int(x) for x in kv(key).split()]


def keyfmt(key):
    return f"task37_numbers.csv {key}: {kv(key)}"


def count(cid, snip, tval, comp, tot_text, tot_comp, src, note="", cx=None, origin="recomputed", nth=0, kind="count", key=None, key_verdict=None):
    ok = comp == tval and (tot_text is None or tot_comp == tot_text)
    if cx is not None:
        pair, stat, scope, verd = cx
        cr = count_row(pair, stat, scope)
        if cr is None:
            note += f" [no row in task27_counts.csv for {pair} / {stat} / {scope}]"
        else:
            ok = ok and cr[verd] == comp
            note += f" [task27_counts.csv {scope}: b/t/w {cr['better']}/{cr['tied']}/{cr['worse']}]"
    kx = ""
    if key is not None:
        kc = k_counts(key)[key_verdict]
        ok = ok and kc == tval
        kx = f"; {keyfmt(key)} (the {key_verdict} count is {kc}; second computation here and the KEY {'agree' if kc == comp else 'DIFFER'})"
    add(cid, snip, kind, f"{tval}" + (f" of {tot_text}" if tot_text else ""), f"{comp}" + (f" of {tot_comp}" if tot_comp is not None else "") + kx, src, ok, note, origin, nth)


def rng(cid, snip, lo_s, hi_s, vals, src, note="", unit="", origin="recomputed", nth=0, extra=(), key=None):
    vals = [abs(float(v)) for v in vals]
    if not vals:
        add(cid, snip, "range", f"{lo_s} to {hi_s}{unit}", "no values", src, False, note, origin, nth, extra)
        return
    lo, hi = min(vals), max(vals)
    ok = fmt(lo, nd_of(lo_s)) == lo_s and fmt(hi, nd_of(hi_s)) == hi_s
    kx = ""
    if key is not None:
        klo, khi = k_range(key)
        kok = fmt(klo, nd_of(lo_s)) == lo_s and fmt(khi, nd_of(hi_s)) == hi_s
        ok = ok and kok
        kx = f"; {keyfmt(key)} -> {fmt(klo, nd_of(lo_s))} to {fmt(khi, nd_of(hi_s))} ({'agrees' if kok else 'DIFFERS'})"
    # boundary warning: a stored value that sits exactly on a rounding boundary of a printed end
    bnd = [v for v in (lo, hi) if abs((v * 10 ** nd_of(lo_s)) % 1 - 0.5) <= 5.0e-5 * 10 ** nd_of(lo_s)]          # stored value within its own 4-decimal precision of a rounding boundary
    add(cid, snip, "range", f"{lo_s} to {hi_s}{unit}", f"{lo:.4f} to {hi:.4f}{unit} (n = {len(vals)}) -> {fmt(lo, nd_of(lo_s))} to {fmt(hi, nd_of(hi_s))}" + kx, src, ok,
        note + (f" [stored value on a rounding boundary: {bnd}]" if bnd else ""), origin, nth, extra)


def bound(cid, snip, x_s, vals, src, note="", unit="", origin="recomputed", nth=0, kind="bound (at most)", extra=(), key=None):
    vals = [abs(float(v)) for v in vals]
    hi = max(vals)
    ok = fmt(hi, nd_of(x_s)) == x_s
    kx = ""
    if key is not None:
        khi = k_range(key)[1]
        kok = fmt(khi, nd_of(x_s)) == x_s
        ok = ok and kok
        kx = f"; {keyfmt(key)} -> largest magnitude {fmt(khi, nd_of(x_s))} ({'agrees' if kok else 'DIFFERS'})"
    add(cid, snip, kind, f"at most {x_s}{unit}", f"largest value {hi:.4f}{unit} (n = {len(vals)}) -> {fmt(hi, nd_of(x_s))}" + kx, src, ok, note + ("" if ok else " [bound not reached or violated]"),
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


# =============================================================================================== SECOND-COMPUTATION HELPERS (version 7.0)
_IDX = {}


def _boot_idx(n):
    if n not in _IDX:
        _IDX[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    return _IDX[n]


def unit_verdicts(unit, ma, mb):
    """Second computation of an NMSE pair from the per-sample errors of a unit file: point difference (dB), the wider of the paired and the circular-block 95% interval
    (2,000 resamples, seed 1234, indices from task15b_core) and the verdict, for step 1 and overall. Used where no stored file holds the pair."""
    a = np.load(io.BytesIO(zf.read(f"task25/units/{unit}.npz")), allow_pickle=False)
    out = {}
    for stat, (ek, pk) in (("step1", ("e1.", "pow1")), ("overall", ("eo.", "powo"))):
        pw = np.asarray(a[pk], np.float64)
        ra, rb = np.asarray(a[ek + ma], np.float64) / pw, np.asarray(a[ek + mb], np.float64) / pw
        point = 10 * np.log10(ra.mean()) - 10 * np.log10(rb.mean())
        ends = []
        for idx in _boot_idx(len(pw)):
            d = 10 * np.log10(ra[idx].mean(axis=1)) - 10 * np.log10(rb[idx].mean(axis=1))
            ends += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        lo, hi = min(ends[0], ends[2]), max(ends[1], ends[3])
        out[stat] = (float(point), lo, hi, t15.verdict(lo, hi))
    return out


# the bootstrap routine of this script must reproduce the stored verdicts of ar_vp - model on the 18 WiFo-2 units before it is used
_chk = []
for _u in UNITS[UNITS.group == U3B].itertuples():
    _v = unit_verdicts(_u.unit, "ar_vp", "model")
    for _st in ("step1", "overall"):
        _r = PAIRS[(PAIRS.unit == _u.unit) & (PAIRS.statistic == _st) & (PAIRS.method_a == "ar_vp") & (PAIRS.method_b == "model")].iloc[0]
        _chk.append((abs(_v[_st][0] - _r.a_minus_b_db), _v[_st][3] == _r.verdict))
BOOT_OK = all(d < 1.1e-4 and v for d, v in _chk)
print(f"bootstrap routine of the audit reproduces ar_vp - model of the 18 units of {U3B} (step 1 and overall, {len(_chk)} rows): {BOOT_OK}")


def lead_counts(group, ma="ar_vp", mb="model"):
    """Per future step: (number of sets whose NMSE at that step is lower for ma than for mb, number of sets compared), from the point values of kaggle_task25_steps.csv."""
    out = {}
    for stp, g in steps[steps.group == group].groupby("step"):
        va = {r.set: r.nmse_db for r in g[g.method == ma].itertuples()}
        vb = {r.set: r.nmse_db for r in g[g.method == mb].itertuples()}
        both = [x for x in va if x in vb]
        out[int(stp)] = (sum(va[x] < vb[x] for x in both), len(both))
    return out


def kd(key):
    """Counts in the detail column of a KEY row."""
    m = re.search(r"(\d+) better, (\d+) tied, (\d+) worse", N37.loc[key, "detail"])
    return dict(zip(("better", "tied", "worse"), map(int, m.groups())))


def T36(inp, a, b, stat="step1"):
    d = t36d[(t36d.input == inp) & (t36d.method_a == a) & (t36d.method_b == b) & (t36d.statistic == stat)].copy()
    d["name"] = [PAPER[s] for s in d.set]
    return d


A36 = np.load(os.path.join(R, "task36_arrays.npz"), allow_pickle=False)


def t36_nmse_from_arrays(unit, inp, method, stat="step1"):
    """Step-1 (or overall) NMSE in dB from the per-sample arrays of Task 36: 10 log10 of the mean of error / power over the test half, in float64."""
    k = f"{unit}|{inp}|"
    e, p_ = ("e1.", "pow1") if stat == "step1" else ("eo.", "powo")
    return 10 * np.log10(float((np.asarray(A36[k + e + method], np.float64) / np.asarray(A36[k + p_], np.float64)).mean()))


def T36diff(inp, a, b):
    """Second computation of a - b at step 1 from the per-sample arrays of Task 36 (task36_arrays.npz), full precision, one value per unit (sorted by unit)."""
    return [t36_nmse_from_arrays(u, inp, a) - t36_nmse_from_arrays(u, inp, b) for u in sorted(set(t36n.unit))]


def T36tab(inp, a, b):
    """The same difference from the NMSE table task36_nmse.csv (each NMSE rounded to 4 decimals, so the difference is good to about 1e-4 dB only)."""
    x = t36n[(t36n.input == inp) & (t36n.method.isin([a, b]))].pivot(index="unit", columns="method", values="step1_db")
    return (x[a] - x[b]).sort_index().tolist()


LEAD_W, LEAD_W2 = lead_counts(U3), lead_counts(U3B)
LW, LW2 = [LEAD_W[k][0] for k in sorted(LEAD_W)], [LEAD_W2[k][0] for k in sorted(LEAD_W2)]
KW, KW2 = k_ints("steps.ar_vp_lower_than_wifo.18sets"), k_ints("steps.ar_vp_lower_than_wifo2.18sets")
ID_SETS = set(t36c[t36c.all_identical].set)
ID_OK = len(t36c) == 2 and ID_SETS == {"RM_070703", "RM_070704"} and bool((t36c.samples_with_identical_antennas == t36c.samples).all()) and bool((t36c.antennas == 4).all())

# =============================================================================================== ABSTRACT, INTRODUCTION
vp_m20 = Pq("ar_vp", "model", "step1", [U3])
vp_m3b = Pq("ar_vp", "model", "step1", [U3B])
vp_m1 = Pq("ar_vp", "model", "step1", U1_20)
vp_m1_r50 = Pq("ar_vp", "model", "step1", ["u1_s20_r50"])
vp_m1_r25 = Pq("ar_vp", "model", "step1", ["u1_s20_r25"])
c3, c3b, c1a, c1b = vcount(vp_m20), vcount(vp_m3b), vcount(vp_m1_r50), vcount(vp_m1_r25)

n_sets = len(set(cells[cells.group == U3].set)) + len(set(cells[cells.group == "u1_s20_r50"].set))
add("ABS-01", "on 25 test sets", "count", "25", f"{n_sets} (18 sets of {U3} + 7 sets of u1_s20_r50)", "kaggle_task25_cells.csv", n_sets == 25, "", "recomputed")
count("ABS-02", "vector Prony beats WiFo on 16 of its 18 sets", 16, c3["better"], 18, len(vp_m20), vp_m20.attrs["src"], cx=("ar_vp - model", "step1", U3, "better"),
      key="nmse.step1.ar_vp_vs_wifo.18sets", key_verdict="better")
count("ABS-03", "WiFo-2 on 14 of those", 14, c3b["better"], None, len(vp_m3b), vp_m3b.attrs["src"], cx=("ar_vp - model", "step1", U3B, "better"), nth=0,
      key="nmse.step1.ar_vp_vs_wifo2.18sets", key_verdict="better")
count("ABS-04", "four of its seven", 4, c1a["better"], 7, len(vp_m1_r50), vp_m1_r50.attrs["src"] + f"; the other horizon (u1_s20_r25) gives {c1b['better']} of {len(vp_m1_r25)}",
      cx=("ar_vp - model", "step1", "u1_s20_r50", "better"))
# item A1: "By the third step it leads on three and five of the 18"  (second computation from the point values of kaggle_task25_steps.csv)
add("ABS-07", "By the third step it leads on three and five of the 18", "count", "3 (WiFo) and 5 (WiFo-2) of 18 at step 3",
    f"step 3, VP lower than the model on {LEAD_W[3][0]} of {LEAD_W[3][1]} sets (WiFo) and {LEAD_W2[3][0]} of {LEAD_W2[3][1]} sets (WiFo-2); {keyfmt('steps.ar_vp_lower_than_wifo.18sets')}; {keyfmt('steps.ar_vp_lower_than_wifo2.18sets')}",
    "kaggle_task25_steps.csv (groups u3_s20_r50 and u3b_s20_r50, methods ar_vp and model, point values per step); results/task37_numbers.csv",
    LEAD_W[3] == (3, 18) and LEAD_W2[3] == (5, 18) and KW[2] == 3 and KW2[2] == 5 and LW == KW and LW2 == KW2,
    "second computation here (lists of all 12 steps equal to the KEY lists: " + str(LW == KW and LW2 == KW2) + "); 'leads' = lower step-3 NMSE of VP than of the model (point values, as in E3)", "recomputed")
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
man_ = Pq("ar_dds_nz", "model", "step1", U1)
man_ = man_[man_.name.isin(MEASURED)]
t36_vp_av, t36_an_av = vcount(T36("averaged", "ar_vp", "model")), vcount(T36("averaged", "ar_dds_nz", "model"))
add("ABS-05", "WiFo-2 is mostly ahead at 10~dB and always on measured sets", "qualitative",
    "WiFo-2 mostly beats VP at 10 dB (14 cases: VP better 1, tied 2, worse 11) and beats VP and AR-N in every one of the 8 cases on the two measured sets",
    f"10 dB, step 1, VP better/tied/worse than WiFo-2: {s10['better']}/{s10['tied']}/{s10['worse']} of 14; RMC8 and RMC9, 8 cases, step 1: VP worse in {mc['worse']} of {len(meas)}, AR-N worse in {vcount(man_)['worse']} of {len(man_)}; "
    f"overall: VP worse in {mco['worse']} of {len(meas_o)}; with the four copies averaged (task36_diffs.csv): VP worse in {t36_vp_av['worse']} of 8, AR-N worse in {t36_an_av['worse']} of 8; "
    f"{keyfmt('measured.released.step1.vp_minus_wifo2')} ({kd('measured.released.step1.vp_minus_wifo2')}); {keyfmt('measured.released.step1.arn_minus_wifo2')} ({kd('measured.released.step1.arn_minus_wifo2')})",
    "task27_pairs.csv and kaggle_task25_diffs.csv: ar_vp - model, ar_dds - model, step1 and overall (groups u1_*); task36_diffs.csv; results/task37_numbers.csv",
    (s10["better"], s10["tied"], s10["worse"]) == (1, 2, 11) and mc["worse"] == 8 and mco["worse"] == 8 and vcount(man_)["worse"] == 8 and t36_vp_av["worse"] == 8 and t36_an_av["worse"] == 8
    and kd("measured.released.step1.vp_minus_wifo2")["worse"] == 8 and kd("measured.released.step1.arn_minus_wifo2")["worse"] == 8,
    "'mostly' = 11 of 14 at 10 dB, with the exceptions of 1 better and 2 tied; 'always on measured sets' = all 8 cases on the two measured sets (RMC8, RMC9), as released and with the copies averaged; the comparison is with VP (the subject of the abstract's sentence); the word 'both' of version 7.1 is gone, the content is the same (changed in 7.2)", "recomputed (changed in 7.2)")
# Version 7.1: the share of the step-1 gain of Blend-N over WiFo-2 that Ctrl reaches, in each of the eight measured cells (released inputs), 100 x (WiFo-2 - Ctrl) / (WiFo-2 - Blend-N) in dB.
# Primary: the pooled values of task27_distribution.csv (6 decimals); second computation: the pooled values from the per-sample errors of the unit files (float64).
def _unit_pooled(unit, method):
    a_ = np.load(io.BytesIO(zf.read(f"task25/units/{unit}.npz")), allow_pickle=False)
    return float(10 * np.log10((np.asarray(a_["e1." + method], np.float64) / np.asarray(a_["pow1"], np.float64)).mean()))


SHARE, SHARE2, _SH_VALS = {}, {}, {}
for _u in UNITS.itertuples():
    if _u.group in U1 and PAPER[_u.set] in MEASURED:
        _m, _c, _b = (pooled(_u.group, _u.set, k, "step1") for k in ("model", "blend_holddd_nz_fit", "blend_dds_nz_fit"))
        _m2, _c2, _b2 = (_unit_pooled(_u.unit, k) for k in ("model", "blend_holddd_nz_fit", "blend_dds_nz_fit"))
        SHARE[_u.unit], SHARE2[_u.unit] = 100 * (_m - _c) / (_m - _b), 100 * (_m2 - _c2) / (_m2 - _b2)
        _SH_VALS[_u.unit] = (_m, _c, _b)
_share, _share2 = pd.Series(SHARE), pd.Series(SHARE2)
_share_pooled = 100 * sum(v[0] - v[1] for v in _SH_VALS.values()) / sum(v[0] - v[2] for v in _SH_VALS.values())
# the same ratio for the NMSE over the full horizon ("overall"; pooled values of task27_distribution.csv), for comparison only
_SHO = {}
for _u in UNITS.itertuples():
    if _u.unit in _SH_VALS:
        _mo, _co, _bo = (pooled(_u.group, _u.set, k, "overall") for k in ("model", "blend_holddd_nz_fit", "blend_dds_nz_fit"))
        _SHO[_u.unit] = 100 * (_mo - _co) / (_mo - _bo)
_share_overall = pd.Series(_SHO)
# the Gain control (WiFo-2 times one fitted real gain per step) on the same cells, in the same units: its share of the Blend-N gain (information for the note of R3-08e)
_GSH = {u_.unit: 100 * (_SH_VALS[u_.unit][0] - pooled(u_.group, u_.set, "model_gain_fit", "step1")) / (_SH_VALS[u_.unit][0] - _SH_VALS[u_.unit][2]) for u_ in UNITS.itertuples() if u_.unit in _SH_VALS}
_gsh_rm03 = [v for k_, v in _GSH.items() if "RM_070703" in k_]
_gsh_rm04 = [v for k_, v in _GSH.items() if "RM_070704" in k_]
bl = Pq("blend_dds_nz_fit", "model", "step1", U1)
bc = vcount(bl)
_bcm = Pq("blend_dds_nz_fit", "blend_holddd_nz_fit", "step1", U1)
_bcm = _bcm[_bcm.name.isin(MEASURED)]
add("ABS-06", "Blending with a noise-aware predictor helps; there, a control gives most of the one-step gain", "qualitative", "Blend-N helps; on measured sets ('there') a control (Ctrl: WiFo-2 blended with the delay-domain-scaled last sample, no AR predictor) gives most of the one-step gain of Blend-N",
    f"Blend-N better than WiFo-2 at step 1 in {bc['better']} of 28 cases (ties {bc['tied']}, worse {bc['worse']}); on the eight measured cells Ctrl reaches {_share.min():.2f} to {_share.max():.2f}% of the step-1 gain of Blend-N over WiFo-2 "
    f"({_share_pooled:.1f}% pooled over the eight cells; above 50% in {int((_share > 50).sum())} of 8 cells, the exception {_share.idxmin()} at {_share.min():.2f}%; cell shares {sorted(round(v, 1) for v in _share)}); Blend-N leads Ctrl by at most {_bcm.a_minus_b_db.abs().max():.4f} dB; "
    f"for comparison, the same ratio for the NMSE over the full horizon (not what the sentence says): {_share_overall.min():.2f} to {_share_overall.max():.2f}%, above 50% in {int((_share_overall > 50).sum())} of 8 cells; "
    f"rows R3-06 to R3-08e",
    bl.attrs["src"] + "; task27_distribution.csv (pooled_db, step 1 and overall)", "match (qualitative)" if (bc["better"] == 26 and bc["worse"] == 0 and fmt(_bcm.a_minus_b_db.abs().max(), 2) == "0.18" and _share_pooled > 50 and int((_share > 50).sum()) == 7 and fmt(_share.min(), 0) == "50") else "mismatch",
    f"rule used for 'most': Ctrl reaches more than half of the gain of Blend-N pooled over the eight measured cells ({_share_pooled:.1f}%) and is above 50% in 7 of the 8 cells; in the eighth the unrounded share is {_share.min():.2f}% ({_share.idxmin()}), just under half. "
    f"'a control' = Ctrl (also the Gain control, WiFo-2 times one fitted gain per step, gives part of the gain: see row R3-08e); 'measured sets' = the two single-antenna sets; 'the gain' = the step-1 gain of Blend-N over WiFo-2. The abstract does not define 'a control' (the body does, Section III). Version 7.3: 'there' = on measured sets (the last words of the sentence before) and 'one-step gain' = the step-1 gain, the quantity of the check; the claim is not made for the full-horizon NMSE, where the share is lower (see the value from the files)", "recomputed (changed in 7.3)")
external("INT-02b", "although the first preprint of \\cite{wifo2} (arXiv:2511.22222v1) has it ahead of WiFo-2 on a ray-traced set at 20~dB",
         "the first preprint of WiFo-2 has PAD ahead of WiFo-2 on a ray-traced set at 20 dB", "arXiv:2511.22222v1, Table 5 (high masking ratio, 20 dB), time-domain prediction, the SionnaRT set (RTC3 here): PAD -20.145 dB, WiFo-2 -19.016 dB; "
         "in Table 4 of the same preprint (low ratio, 10 dB) WiFo-2 is ahead of PAD (source: v7_0_changes.txt, item B2)", "statement about another paper; not derivable from results/", "new in version 7.0 (B2)")
carried("INT-02", "worse than predicting zero on half of the sets where it is reported", "INT-04", "half of the sets (8 of 16)", must="worse than predicting zero on half of the sets where it is reported")
external("INT-03", "A recent model \\cite{airfm} is compared with a per-sample ARMA predictor and with WiFo, by speed range and not by prediction step", "statement about the evaluation of AirFM-DDA (arXiv:2605.00020)",
         "refs.bib airfm", "new in version 6; a statement about another paper, not derivable from results/", "new in version 6")
external("INT-03b", "a recent benchmark \\cite{cfmbench} defines horizon-wise scores but has no classical predictor in its prediction experiments",
         "CFM-Bench defines scores at fixed horizons and has no classical predictor in its prediction experiments", "arXiv:2607.14975 (CFM-Bench): scores at fixed horizons h = 1, 5, 10; its channel-extrapolation experiments compare LLM4CP, WiFo and CSI-MAE "
         "(source: v7_0_changes.txt, item B3; refs.bib cfmbench)", "statement about another paper, not derivable from results/", "new in version 7.0 (B3)")
external("INT-04", "A Kalman predictor matched a multilayer perceptron in \\cite{kim2021}", "statement about kim2021", "refs.bib kim2021", "statement about another paper", "carried from version 5 text")
add("INT-05", "on 25 released test sets, two of them single-antenna measurements", "count", "25 sets, two of them single-antenna",
    f"{n_sets} sets; sets whose 2,000 samples all have four bit-identical antennas (task36_antenna_copies.csv): {sorted(ID_SETS)} ({'; '.join(f'{r.set} {r.samples_with_identical_antennas} of {r.samples}' for r in t36c.itertuples())}); "
    f"{keyfmt('task36.identical_antennas')}", "kaggle_task25_cells.csv; task36_antenna_copies.csv (written by task36_measured_copies.py)",
    n_sets == 25 and ID_OK, "that the two are measurements, and that the link is single-antenna (the preprint states it), is external (item C3); the files show that the four antennas of each sample are identical", "recomputed")
cross1 = Pq("model@u3b", "model@u3", "step1", ["u3b_minus_u3_s20_r50"])
cr1 = vcount(cross1)
cross_o = Pq("model@u3b", "model@u3", "overall", ["u3b_minus_u3_s20_r50"])
co = vcount(cross_o)
count("INT-08", "over the full horizon it is worse than WiFo on 12", 12, co["worse"], None, len(cross_o), cross_o.attrs["src"], cx=("model@u3b - model@u3", "overall", "u3b_minus_u3_s20_r50", "worse"),
      note=f"WiFo-2 minus WiFo, full horizon, 18 sets: better {co['better']}, tied {co['tied']}, worse {co['worse']}")
add("INT-08b", "Nor is WiFo-2 a clear improvement on WiFo here", "qualitative", "WiFo-2 is no clear improvement on WiFo on the 18 WiFo sets",
    f"WiFo-2 minus WiFo: step 1 better/tied/worse {cr1['better']}/{cr1['tied']}/{cr1['worse']}; overall {co['better']}/{co['tied']}/{co['worse']} (of 18)", cross1.attrs["src"] + " ; " + cross_o.attrs["src"],
    cr1["better"] <= cr1["worse"] + 1 and co["better"] < co["worse"], "no clear improvement: better on 7 and worse on 6 sets at step 1, better on 4 and worse on 12 overall; the clause after the colon gives the full-horizon counts (R1-14)", "recomputed")
add("INT-09", "no clean data in any tuning step", "design", "no clean data in any tuning step", "VP: none fitted on the selection half; AR-N, Blend-N, Ctrl, Gain: selected/fitted on noisy futures (ar_dds_nz, blend_*_nz)",
    "task25_core.py docstring, revision 25b (A. selection without clean data); kaggle_task25_nz_choices.csv", "match (design, code)",
    "the capped joint AR ar_sel (order chosen on clean futures) appears only in the sentence on 37 of 46 pairs; the blend with a joint AR whose order is chosen on clean futures (G4) is a comparison, not a tuned method of the letter", "recomputed")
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
external("DAT-04b", "One time step is 0.5 or 1~ms.", "one time step of the WiFo sets is 0.5 or 1 ms", "the WiFo paper \\cite{wifo}, Table 1, column Delta t, rows D1 to D18 (source: v7_0_changes.txt, item C1)",
         "statement about another paper; not derivable from results/", "new in version 7.0 (C1)")
t16 = set(META_DF[META_DF.group.isin(U1 + U1C)]["T"])
add("DAT-05", "those with $T=16$", "count", "7 sets, T = 16", f"{len(set(cells[cells.group == 'u1_s20_r50'].set))} sets; T {sorted(t16)}",
    "kaggle_task25_cells.csv; unit meta T", len(set(cells[cells.group == 'u1_s20_r50'].set)) == 7 and t16 == {16}, "", "recomputed")
external("DAT-05b", "Seven of the nine released zero-shot prediction test sets of \\cite{wifo2}, those with $T=16$ (the two Argos sets have $T=4$)",
         "nine released zero-shot time-domain test sets; seven with T = 16, two (Argos) with T = 4", "the released WiFo-2 dataset repository and arXiv:2511.22222v1 (source: v7_0_changes.txt, item C2)",
         "the seven sets with T = 16 are checked in DAT-05; the two Argos sets are not in results/", "new in version 6.6 (C2)")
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
_a_meas = sorted(set(META_DF[(META_DF.group.isin(U1 + U1C)) & (META_DF.set.isin(["RM_070703", "RM_070704"]))].A))
add("DAT-08b", "the release stores as four identical antennas", "count", "four antennas, identical in every sample, on RMC8 and RMC9",
    f"{'; '.join(f'{PAPER[r.set]} ({r.set}): {r.samples_with_identical_antennas} of {r.samples} samples with {r.antennas} bit-identical antennas' for r in t36c.itertuples())}; unit meta A of RM_070703 and RM_070704: {_a_meas}; {keyfmt('task36.identical_antennas')}",
    "task36_antenna_copies.csv (task36_measured_copies.py, part A: the clean test files); unit meta A (zip); results/task37_copies_range_check.csv (the same property read from the pinned release by HTTP range requests)",
    ID_OK and _a_meas == [4] and kv("task36.identical_antennas") == "RMC8 2000 of 2000; RMC9 2000 of 2000",
    "the part of the sentence about the release; the first part ('single-antenna measurements') and 'as the preprint of [wifo2] states' are in the external row DAT-08c", "recomputed (new in 7.0, item C3)")
external("DAT-08c", "RMC8 and RMC9 are single-antenna measurements", "RMC8 and RMC9 are single-antenna measurements, as the preprint of WiFo-2 states", "arXiv:2511.22222v1, Methods, PKU-RM: \"Since the measurement platform only supports a single-input single-output (SISO) link, "
         "we replicated each sample four times along the antenna dimension\" (source: v7_0_changes.txt, item C3); the files confirm the four identical antennas (DAT-08b)",
         "statement about another paper and about the measurement platform; the storage of the four identical antennas is checked in DAT-08b", "new in version 7.0 (C3)")
external("DAT-08d", "as the preprint of \\cite{wifo2} states and the files confirm", "the preprint of WiFo-2 states that the four antennas are copies", "arXiv:2511.22222v1, Methods, PKU-RM (quotation in DAT-08c); the files: DAT-08b",
         "statement about another paper; the 'files confirm' part is DAT-08b", "new in version 7.0 (C3)")
_pv = t36n[t36n.method == "hold"].pivot(index="unit", columns="input", values="step1_db")
_hchg = (_pv["averaged"] - _pv["released"]).tolist()
add("DAT-08e", "Noise is added to each copy independently, as to any antenna", "design", "independent noise on each of the four copies",
    f"task15b_core.noisy_stream draws one standard-normal value per tensor entry (shape [batch, 2, T, A, K]), so the four antenna entries of a sample get independent noise; supported by the data: hold at step 1 changes by {min(_hchg):.2f} to {max(_hchg):.2f} dB "
    f"when the four noisy copies are averaged (task36_nmse.csv, 8 units; identical noise would give 0 dB, independent noise at most 10 log10(4) = {10 * np.log10(4):.2f} dB)",
    "task15b_core.py (noisy_stream, mode dataset); task36_nmse.csv (hold, released and averaged)", all(-10 * np.log10(4) <= v < 0 for v in _hchg), "design statement checked against the code and against the hold change", "recomputed (new in 7.0, item C3)")
add("DAT-08f", "so a method that pools the copies sees 6~dB less noise", "value", "6 dB", f"10 log10(4) = {10 * np.log10(4):.4f} dB -> {fmt(10 * np.log10(4), 0)}", "arithmetic: independent noise on four copies, mean of four has a quarter of the noise power",
    fmt(10 * np.log10(4), 0) == "6", "", "recomputed (new in 7.0, item C4)")
_meth_av = sorted(set(t36n[t36n.input == "averaged"].method))
add("DAT-08g", "We report these sets as released, add the NMSE with the four noisy copies averaged for every method, and leave them out of the multi-user rate", "design",
    "released and averaged NMSE for every method of the letter on both sets; no rate for them in Table II",
    f"task36_nmse.csv: inputs {sorted(set(t36n.input))}; methods with an averaged input: {_meth_av}; units {t36n.unit.nunique()} (2 sets x 4 settings); Table II rate cells of RMC8 and RMC9: see row CAP-05 and CAP-08",
    "task36_nmse.csv; paper/table_wifo2_v6.tex", {"hold", "ar_vp", "ar_dds_nz", "model", "model_gain_fit", "blend_holddd_nz_fit", "blend_dds_nz_fit"} <= set(_meth_av) and t36n.unit.nunique() == 8 and set(t36n.input) == {"released", "averaged"},
    "design statement; the averaged input is computed by task36_measured_copies.py (averaged(): mean of the four noisy copies before any method runs, scored against the clean channel as before)", "recomputed (new in 7.0, items C5, F2)")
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
_MEAS_REPO = {"RM_070703", "RM_070704"}
_rate_units = [u for u in UNITS.itertuples() if u.set not in _MEAS_REPO]
_au = sorted(set((META[u.unit]["A"], UMAX[(u.group, u.set)]) for u in _rate_units))
four = all((META[u.unit]["A"] == 4) == (UMAX[(u.group, u.set)] == 2) for u in _rate_units) and (4, 2) in _au
add("DAT-11", "($U=2$ for the four-antenna sets, $U=4$ otherwise)", "design", "U = 2 for 4 antennas, U = 4 otherwise",
    f"(A, largest U) over the {len(_rate_units)} cells of the multi-antenna sets (the {len(UNITS) - len(_rate_units)} units of RMC8 and RMC9 are left out, they have no multi-user rate in 7.0): {_au}", "unit meta A; kaggle_task25_rate_diffs.csv (users)", four,
    "in 6.5 the check covered all 78 cells, including the two single-antenna sets stored as four antennas (largest U = 2 there)", "carried from version 5.1 (DAT-13), rechecked")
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
add("PRD-03", "this applies to 19 to 66\\% of the test samples", "range", "19 to 66%",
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
carried("PRD-09", "21.5 million parameters by our count", "PRD-08", "21.5 million", must="21.5 million parameters")
external("PRD-09b", "21.6 million in \\cite{wifo}", "WiFo-Base has 21.6 million parameters in the WiFo paper", "the WiFo paper \\cite{wifo}, Table 2, WiFo-Base 21.6M (source: v7_0_changes.txt, item D1)", "statement about another paper; our count (21,512,832) is row PRD-09", "new in version 6.6 (D1)")
carried("PRD-10", "reproduced the published NMSE on all 18 sets to within 3\\%", "PRD-09", "all 18 sets, within 3%")
carried("PRD-11", "(16.5 million parameters)", "PRD-10", "16.5 million", must="16.5 million parameters")
external("PRD-12", "the 100.9-million-parameter model evaluated in \\cite{wifo2} is not public", "large model of 100.9 million parameters is not public", "version 5.1 audit row PRD-11", "statement about the WiFo-2 release",
         "carried from version 5.1 (PRD-11)")
carried("PRD-14", "it is 0.02 to 1.41~dB above the values that the preprint of \\cite{wifo2} gives for the large model on the seven sets", "PRD-13", "0.02 to 1.41 dB")
external("PRD-15", "(arXiv:2511.22222v1)", "first preprint of WiFo-2 is arXiv:2511.22222v1", "refs.bib wifo2 / version 5.1 audit row PRD-13", "bibliographic fact", "carried from version 5.1")
wk = weights[weights.kind.isin(["fit_dds_nz", "fit_holddd_nz", "w16_dds_nz", "w16_holddd_nz"])]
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
add("DES-03", "with the order capped at $L_h/2$ the predictor", "design", "capped joint AR: order at most L_h/2",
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
    extra=(r"User $u$ obtains $\log_2(1+\mathrm{SINR}_u)$ with $\mathrm{SINR}_u=|\mathbf{h}_u^{T}\mathbf{w}_u|^2/(1+\sum_{j\neq u}|\mathbf{h}_u^{T}\mathbf{w}_j|^2)$ on the true channel $\mathbf{h}_u^{T}$",))


# =============================================================================================== SECTION IV-A
def names(m):
    return set(m.name)


better20 = vp_m20[vp_m20.verdict == "better"]
tied20 = vp_m20[vp_m20.verdict == "tied"]
worse20 = vp_m20[vp_m20.verdict == "worse"]
count("R1-01", "VP is better than WiFo on 16 of the 18 sets", 16, c3["better"], 18, len(vp_m20), vp_m20.attrs["src"], cx=("ar_vp - model", "step1", U3, "better"), nth=0,
      key="nmse.step1.ar_vp_vs_wifo.18sets", key_verdict="better")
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
count("R1-08", "VP is better than WiFo-2 one step ahead on 14 sets", 14, c3b["better"], 18, len(vp_m3b), vp_m3b.attrs["src"], cx=("ar_vp - model", "step1", U3B, "better"),
      key="nmse.step1.ar_vp_vs_wifo2.18sets", key_verdict="better")
rng("R1-09", "by 0.93 to 11.77~dB", "0.93", "11.77", b3b.a_minus_b_db, vp_m3b.attrs["src"] + ", verdict better (14 sets)", " dB")
setcl("R1-10", "worse on four (D3, D8, D12, D15)", {"D3", "D8", "D12", "D15"}, names(w3b), vp_m3b.attrs["src"] + ", verdict worse")
rng("R1-11", "by 0.77 to 1.86~dB", "0.77", "1.86", w3b.a_minus_b_db, vp_m3b.attrs["src"] + ", verdict worse (4 sets)", " dB")
vpo3b = Pq("ar_vp", "model", "overall", [U3B])
count("R1-12", "over the full horizon WiFo-2 is better on 15", 15, vcount(vpo3b)["worse"], None, len(vpo3b), vpo3b.attrs["src"] + ", VP worse = WiFo-2 better", cx=("ar_vp - model", "overall", U3B, "worse"))
add("R1-14", "over the full horizon it is better on four sets and worse on 12", "count", "4 better, 12 worse", f"{co['better']} better, {co['tied']} tied, {co['worse']} worse", cross_o.attrs["src"],
    (co["better"], co["worse"]) == (4, 12) and count_row("model@u3b - model@u3", "overall", "u3b_minus_u3_s20_r50") == co, "WiFo-2 minus WiFo, full horizon, 18 sets (the one-step clause of version 6.5 was removed)")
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
# item E2: "VP ties or loses to a model one step ahead only on the four sets where hold does best (D3, D8, D12, D15; Fig. 1)"
notbest, rows_a = set(), []
for s in W18:
    r1, r2 = vp_m20[vp_m20.name == s].iloc[0], vp_m3b[vp_m3b.name == s].iloc[0]
    rows_a.append((s, holds[s], r1.verdict, r2.verdict))
    if r1.verdict != "better" or r2.verdict != "better":
        notbest.add(s)
hold_steps = steps[(steps.group == U3) & (steps.method == "hold") & (steps.step == 1)].sort_values("nmse_db")          # second source for the hold values: the per-step file
low4_steps = set(hold_steps.set.head(4))
low4_pooled = set(sorted(holds, key=holds.get)[:4])
gap5 = float(hold_steps.nmse_db.iloc[4] - hold_steps.nmse_db.iloc[3])
others = [s for s in W18 if s not in notbest]
a_ok = (notbest == low4_steps == low4_pooled == {"D3", "D8", "D12", "D15"}
        and set(kv("hold.step1.four_lowest_sets").split(";")) == notbest and set(kv("nmse.step1.ar_vp_not_better_than_a_model.sets").split(";")) == notbest
        and k_counts("nmse.step1.ar_vp_vs_wifo.18sets") == c3 and k_counts("nmse.step1.ar_vp_vs_wifo2.18sets") == c3b)
add("R1-18", "VP ties or loses to a model one step ahead only on the four sets where hold does best (D3, D8, D12, D15; Fig.~\\ref{fig:gap})", "set names",
    "the sets where VP is not better than WiFo or than WiFo-2 are the four sets with the lowest hold NMSE: D3, D8, D12, D15",
    f"sets with a verdict other than better against WiFo or WiFo-2: {sorted(notbest)} (" + "; ".join(f"{s}: hold {holds[s]:.2f}, vs WiFo {dict((r[0], r[2]) for r in rows_a)[s]}, vs WiFo-2 {dict((r[0], r[3]) for r in rows_a)[s]}" for s in sorted(notbest, key=lambda x: int(x[1:])))
    + f"); the four lowest hold step-1 NMSE: {sorted(low4_steps, key=lambda x: int(x[1:]))} from kaggle_task25_steps.csv, {sorted(low4_pooled, key=lambda x: int(x[1:]))} from task27_distribution.csv (the fifth is {hold_steps.set.iloc[4]} at {hold_steps.nmse_db.iloc[4]:.2f}, {gap5:.2f} dB above the fourth); "
    f"counts against WiFo {c3['better']}/{c3['tied']}/{c3['worse']} and against WiFo-2 {c3b['better']}/{c3b['tied']}/{c3b['worse']} (better/tied/worse, equal to the KEYs); {keyfmt('hold.step1.four_lowest_sets')}; {keyfmt('nmse.step1.ar_vp_not_better_than_a_model.sets')}",
    "task27_pairs.csv ar_vp - model, step1, u3 and u3b; kaggle_task25_steps.csv (hold, step 1); task27_distribution.csv; results/task37_numbers.csv", a_ok,
    "the earlier wording of version 6.5 gave a threshold of -14 dB for hold; version 7.0 says 'the four sets where hold does best', which is checked as the four lowest hold NMSE", "recomputed (new in 7.0, item E2)")
# item E3: per-step counts, second computation from kaggle_task25_steps.csv
add("R1-18b", "it has the lower NMSE than WiFo on 16, 8, 3 and 1 of the 18 sets at steps 1 to 4 and on none from step~6", "count", "16, 8, 3, 1 of 18 at steps 1 to 4; none from step 6",
    f"WiFo, sets with VP lower, steps 1 to 12: {LW} (sets compared per step: {[LEAD_W[k][1] for k in sorted(LEAD_W)]}); {keyfmt('steps.ar_vp_lower_than_wifo.18sets')}",
    "kaggle_task25_steps.csv (group u3_s20_r50, ar_vp and model, point values per step; steps 9 to 12 exist on the nine sets with L_f = 12); results/task37_numbers.csv",
    LW[:4] == [16, 8, 3, 1] and [LEAD_W[k][1] for k in (1, 2, 3, 4)] == [18] * 4 and all(v == 0 for v in LW[5:]) and LW == KW,
    f"step 5: VP lower on {LW[4]} set (not in the text); 'none from step 6' covers steps 6 to 12", "recomputed (new in 7.0, item E3)")
add("R1-18c", "and than WiFo-2 on 14, 8, 5 and 3, and on two at step~8", "count", "14, 8, 5, 3 of 18 at steps 1 to 4; two at step 8",
    f"WiFo-2, sets with VP lower, steps 1 to 12: {LW2} (sets compared per step: {[LEAD_W2[k][1] for k in sorted(LEAD_W2)]}); {keyfmt('steps.ar_vp_lower_than_wifo2.18sets')}",
    "kaggle_task25_steps.csv (group u3b_s20_r50, ar_vp and model, point values per step); results/task37_numbers.csv",
    LW2[:4] == [14, 8, 5, 3] and LEAD_W2[8] == (2, 18) and LW2 == KW2,
    f"steps 5 to 7: {LW2[4:7]}; steps 9 to 12: {LW2[8:]} (of nine sets); not in the text", "recomputed (new in 7.0, item E3)")
# item E4: PAD
pad = Pq("ar_pad_g90", "ar_sel", "step1", [g for g in sorted(set(cells.group))])
padok = bool((pad.a_minus_b_db > 6.5).all() and (pad.verdict == "worse").all())
add("R1-20", "is more than 6.5~dB behind a joint AR of order at most $L_h/2$ one step ahead in every set and setting", "bound", "more than 6.5 dB, every set and setting",
    f"smallest difference {pad.a_minus_b_db.min():.4f} dB over {len(pad)} cells (all 8 groups, 78 cells); verdicts {vcount(pad)}", pad.attrs["src"], padok, f"the smallest cell is {pad.loc[pad.a_minus_b_db.idxmin(), 'case']}", "recomputed")
cg = cells.pivot_table(index=["group", "set"], columns="method", values="step1_db")
g90best = bool(((cg["ar_pad_g90"] < cg["ar_pad_g99"]) & (cg["ar_pad_g90"] < cg["ar_pad_g100"])).all())
_padg = re.search(r'PAD_G = \{"ar_pad_g90": ([\d.]+), "ar_pad_g99": ([\d.]+), "ar_pad_g100": ([\d.]+)\}', open("task25_core.py", encoding="utf-8").read())
add("R1-21", "keeping the taps that hold 90\\% of the energy", "design", "the PAD variant that keeps the taps holding 90% of the energy is the one compared (ar_pad_g90)",
    f"task25_core.PAD_G: ar_pad_g90 = {_padg.group(1)}, ar_pad_g99 = {_padg.group(2)}, ar_pad_g100 = {_padg.group(3)} (the fraction of the history energy that the kept angle-delay taps hold); ar_pad_g90 has a lower step-1 NMSE than ar_pad_g99 and ar_pad_g100 in "
    f"{int(((cg['ar_pad_g90'] < cg['ar_pad_g99']) & (cg['ar_pad_g90'] < cg['ar_pad_g100'])).sum())} of {len(cg)} cells", "task25_core.py (PAD_G); kaggle_task25_cells.csv (step1_db)",
    _padg is not None and float(_padg.group(1)) == 0.90 and g90best, "90% is also the most favourable of the three energy fractions run, so the comparison does not depend on this choice" if g90best else "90% is not the best PAD variant in every cell", "recomputed")
external("R1-21b", "We leave PAD out because we could not reproduce its published values: a direct implementation of \\cite[Alg.~2]{yin2020} without its denoising stage", "our direct implementation of Algorithm 2 of yin2020 without the denoising stage does not reproduce its published values",
         "Yin et al. 2020, Algorithm 2 (the published values are not in results/; our implementation is task25_core.pad_forecast)", "statement about another paper and about our attempt to reproduce it; the numbers of the sentence are rows R1-20 and R1-21", "carried from version 6.5, wording shortened (E4)")

# =============================================================================================== SECTION IV-B
def _tab_note(vals_b, tab):
    if tab is None:
        return "", True
    dmax = max(abs(abs(x) - abs(y)) for x, y in zip(vals_b, tab))
    return f"; the difference of the rounded NMSE of task36_nmse.csv agrees with it to {dmax:.1e} dB (the table carries 4 decimals, so its difference is good to about 1e-4 dB)", dmax <= 1.1e-4


def second_range(vals_b, label, tab=None):
    """A second source for the range row just added: the rounded ends must print as in the text; appended to value_from_files."""
    r = ROWS[-1]
    m = re.match(r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?)", r["value_in_text"])
    lo_s, hi_s = m.group(1), m.group(2)
    a = [abs(float(v)) for v in vals_b]
    tn, tok_ = _tab_note(vals_b, tab)
    ok2 = fmt(min(a), nd_of(lo_s)) == lo_s and fmt(max(a), nd_of(hi_s)) == hi_s and tok_
    r["value_from_files"] += f"; second source {label}: {min(a):.4f} to {max(a):.4f} -> {fmt(min(a), nd_of(lo_s))} to {fmt(max(a), nd_of(hi_s))} ({'agrees' if ok2 else 'DIFFERS'}){tn}"
    if not ok2:
        r["match"] = "mismatch"


def second_bound(vals_b, label, tab=None):
    r = ROWS[-1]
    x_s = re.match(r"at most (\d+(?:\.\d+)?)", r["value_in_text"]).group(1)
    hi = max(abs(float(v)) for v in vals_b)
    tn, tok_ = _tab_note(vals_b, tab)
    ok2 = fmt(hi, nd_of(x_s)) == x_s and tok_
    r["value_from_files"] += f"; second source {label}: largest {hi:.4f} -> {fmt(hi, nd_of(x_s))} ({'agrees' if ok2 else 'DIFFERS'}){tn}"
    if not ok2:
        r["match"] = "mismatch"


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
# item F6: Tufts-Kumaresan truncation (Task 38), second computation from task38_nmse_diffs.csv, task38_nmse.csv, task38_checks.csv and task27_pairs.csv
external("R2-F6a", "The Tufts--Kumaresan truncation that \\cite{yin2020} adds to VP for noisy samples", "Yin et al. add the Tufts-Kumaresan truncation to vector Prony for noisy samples",
         "Yin et al. 2020, Section IV, \"Tufts-Kumaresan's method\": SVD of the sample matrix of the linear prediction equations, small singular values removed (source: v7_0_changes.txt, item F6)",
         "statement about another paper", "new in version 7.0 (F6)")
vm = pairs[(pairs.method_a == "ar_vp") & (pairs.method_b == "model") & (pairs.statistic == "step1")].set_index("unit").verdict
_dif = {}
for m_ in ("vp_tk", "vp_tk99"):
    d_ = t38d[(t38d.method_a == m_) & (t38d.method_b == "model") & (t38d.statistic == "step1")].set_index("unit").verdict.reindex(vm.index)
    _dif[m_] = (int((d_ != vm).sum()), int(d_.notna().sum()), len(vm))
add("R2-F6b", "alters no one-step verdict against a model", "count", "0 of 78 verdicts differ (WiFo and WiFo-2, all units)",
    f"verdict of vp_tk against the model differs from that of ar_vp in {_dif['vp_tk'][0]} of {_dif['vp_tk'][2]} units (rows found: {_dif['vp_tk'][1]}); vp_tk99: {_dif['vp_tk99'][0]} of {_dif['vp_tk99'][2]}; "
    f"{keyfmt('task38.step1.vp_tk.verdicts_against_the_model_that_differ_from_ar_vp')}; {keyfmt('task38.step1.vp_tk99.verdicts_against_the_model_that_differ_from_ar_vp')}",
    "task38_nmse_diffs.csv (vp_tk, vp_tk99 minus model, step1) against task27_pairs.csv (ar_vp minus model, step1), joined on the unit; results/task37_numbers.csv",
    _dif["vp_tk"] == (0, 78, 78) and _dif["vp_tk99"] == (0, 78, 78) and kv("task38.step1.vp_tk.verdicts_against_the_model_that_differ_from_ar_vp").startswith("0 of 78")
    and kv("task38.step1.vp_tk99.verdicts_against_the_model_that_differ_from_ar_vp").startswith("0 of 78"), "'a model' = WiFo (on the 18 WiFo sets and on the 7 sets) and WiFo-2, all 78 units", "recomputed (new in 7.0, item F6)")
external("R2-F6c", "to keep the singular values that hold 99\\% of their sum", "the rule of Yin et al. keeps the singular values that hold 99% of their sum",
         "Yin et al. 2020, Section IV, Eq. (61): the minimum number of singular values with tr(Sigma_s) >= gamma_tk tr(Sigma), gamma_tk = 0.99 (source: v7_0_changes.txt, item F6); our code: task38_vp_rank.py GAMMA_TK = 0.99",
         "statement about another paper (the rule as coded here is checked in the next row)", "new in version 7.0 (F6)")
_gm = re.search(r"GAMMA_TK = ([\d.]+)", open("task38_vp_rank.py", encoding="utf-8").read())
_k38 = rd("task38_checks.csv")
_cells46 = t38n[~t38n.group.str.startswith(("u1c", "u3b"))]
_rem_units = t38n[t38n.vp_tk99_mean_rank < t38n.ranks - 5e-4]
_same = bool(((t38n.vp_tk99_step1_db - t38n.ar_vp_step1_db).abs() < 5e-5).all() and ((t38n.vp_tk99_overall_db - t38n.ar_vp_overall_db).abs() < 5e-5).all())
_a38 = np.load(os.path.join(R, "task38_arrays.npz"), allow_pickle=False)
add("R2-F6d", "removes none here", "count", "the 0.99 rule removes no singular value in any cell",
    f"GAMMA_TK in task38_vp_rank.py = {_gm.group(1)}; task38_nmse.csv: units whose mean rank kept by the 0.99 rule is below L - 1: {len(_rem_units)} of {len(t38n)} ({len(_cells46)} distinct cells: {int((_cells46.vp_tk99_mean_rank < _cells46.ranks - 5e-4).sum())}); "
    f"vp_tk99 equals ar_vp in step-1 and overall NMSE in all {len(t38n)} units: {_same}; task38_checks.csv tk99_share_full_rank below 1 in {int((_k38.tk99_share_full_rank < 1).sum())} of {len(_k38)} cells; "
    f"{keyfmt('task38.vp_tk99.cells_where_the_0.99_rule_removes_a_singular_value_in_any_test_sample')}",
    "task38_nmse.csv (vp_tk99_mean_rank, ranks, NMSE columns); task38_checks.csv (tk99_share_full_rank); task38_vp_rank.py (GAMMA_TK); results/task37_numbers.csv",
    float(_gm.group(1)) == 0.99 and len(_rem_units) == 0 and _same and int((_k38.tk99_share_full_rank < 1).sum()) == 0 and len(_k38) == 46
    and kv("task38.vp_tk99.cells_where_the_0.99_rule_removes_a_singular_value_in_any_test_sample") == "0 of 46", "'here' = the 46 distinct cells (78 units) of this study", "recomputed (new in 7.0, item F6)")
_lowrank = {"RM_070703", "RM_070704", "SionnaRT15"}
_cu = ~t38d.group.str.startswith(("u1c", "u3b"))
_dtk = t38d[(t38d.method_a == "vp_tk") & (t38d.method_b == "ar_vp") & (t38d.statistic == "step1") & _cu]
_qd = _dtk[~_dtk.set.isin(_lowrank)]
_lr = _dtk[_dtk.set.isin(_lowrank)]
_ntk = t38n[~t38n.group.str.startswith(("u1c", "u3b"))].copy()
_ntk["d"] = _ntk.vp_tk_step1_db - _ntk.ar_vp_step1_db
bound("R2-F6e", "moves by at most 0.10~dB on the QuaDRiGa and DeepMIMO sets", "0.10", _qd.a_minus_b_db, "task38_nmse_diffs.csv: vp_tk - ar_vp, step 1, the cells (one unit each) of all sets except RM_070703, RM_070704, SionnaRT15",
      note=f"{len(_qd)} cells: the 18 WiFo sets and QC17, QC18, QC19, DEC3 at four settings each", unit=" dB", key="task38.step1.vp_tk_minus_ar_vp.quadriga_and_deepmimo_sets")
second_bound(_ntk[~_ntk.set.isin(_lowrank)].d, "task38_nmse.csv (vp_tk_step1_db - ar_vp_step1_db)")
rng("R2-F6f", "falls by 0.16 to 0.93~dB on RMC8, RMC9 and RTC3", "0.16", "0.93", _lr.a_minus_b_db, "task38_nmse_diffs.csv: vp_tk - ar_vp, step 1, the cells of RM_070703, RM_070704, SionnaRT15", unit=" dB",
    note=f"{len(_lr)} cells; all differences negative (VP-TK lower than VP): {bool((_lr.a_minus_b_db < 0).all())}", key="task38.step1.vp_tk_minus_ar_vp.RMC8_RMC9_RTC3")
second_range(_ntk[_ntk.set.isin(_lowrank)].d, "task38_nmse.csv (vp_tk_step1_db - ar_vp_step1_db)")
if not bool((_lr.a_minus_b_db < 0).all()):
    ROWS[-1]["match"] = "mismatch"
add("R2-F6g", "with their number chosen per set and setting on noisy data", "design", "the number of singular values is chosen per cell (set and setting) on the noisy future of the selection half",
    f"task38_nmse.csv chosen_rank: one rank per unit, between {int(t38n.chosen_rank.min())} and {int(t38n.chosen_rank.max())}; ranks per cell L - 1 = {sorted(set(t38n.ranks))}; task38_vp_rank.py docstring: 'One rank per cell is chosen WITHOUT CLEAN DATA: the r with the lowest mean noisy overall error ratio on the selection half'",
    "task38_nmse.csv; task38_vp_rank.py (docstring)", "match", "design statement checked against the code and the output file (the text now says 'per set and setting', which is the unit of the choice: one rank per cell)", "recomputed (changed in 7.1)")
mm = [u for u in UNITS.itertuples() if u.group in U1 and PAPER[u.set] in MEASURED]
best_pt = all(pooled(u.group, u.set, "model", "step1") < min(pooled(u.group, u.set, m, "step1") for m in ("hold", "ar_vp", "ar_dds_nz")) for u in mm)
mvp = Pq("ar_vp", "model", "step1", U1)
mvp = mvp[mvp.name.isin(MEASURED)]
man = Pq("ar_dds_nz", "model", "step1", U1)
man = man[man.name.isin(MEASURED)]
add("R2-11", "On the two measured sets WiFo-2 is the best single predictor in all eight cases", "count", "8 of 8 cases", f"WiFo-2 has the lowest step-1 NMSE of hold, VP and AR-N in {sum(pooled(u.group, u.set, 'model', 'step1') < min(pooled(u.group, u.set, m, 'step1') for m in ('hold', 'ar_vp', 'ar_dds_nz')) for u in mm)} of {len(mm)} cases; "
    f"verdict worse for VP in {vcount(mvp)['worse']} of {len(mvp)}, for AR-N in {vcount(man)['worse']} of {len(man)}", "task27_distribution.csv (step1 pooled_db); task27_pairs.csv; kaggle_task25_diffs.csv",
    best_pt and vcount(mvp)["worse"] == 8 and vcount(man)["worse"] == 8 and len(mm) == 8, "")
rng("R2-12", "it leads VP by 0.98 to 5.10~dB", "0.98", "5.10", mvp.a_minus_b_db, mvp.attrs["src"] + ", the 8 measured cases", " dB", key="measured.released.step1.vp_minus_wifo2")
rng("R2-13", "and AR-N by 0.50 to 3.04~dB", "0.50", "3.04", man.a_minus_b_db, man.attrs["src"] + ", the 8 measured cases", " dB", key="measured.released.step1.arn_minus_wifo2")
# items F2 to F4 (Task 36): the four noisy copies averaged. Primary: task36_diffs.csv; second computation: differences of task36_nmse.csv
tv, ta = T36("averaged", "ar_vp", "model"), T36("averaged", "ar_dds_nz", "model")
add("R2-17", "it still leads in all eight", "count", "8 of 8 cases (VP and AR-N worse than WiFo-2)",
    f"copies averaged, step 1: VP worse than WiFo-2 in {vcount(tv)['worse']} of {len(tv)}, AR-N worse in {vcount(ta)['worse']} of {len(ta)}; the differences recomputed from task36_arrays.npz are all positive: VP {all(x > 0 for x in T36diff('averaged', 'ar_vp', 'model'))}, AR-N {all(x > 0 for x in T36diff('averaged', 'ar_dds_nz', 'model'))}; "
    f"{keyfmt('task36.averaged.step1.vp_minus_wifo2')} ({kd('task36.averaged.step1.vp_minus_wifo2')}); {keyfmt('task36.averaged.step1.arn_minus_wifo2')} ({kd('task36.averaged.step1.arn_minus_wifo2')})",
    "task36_diffs.csv (input averaged, step1); task36_arrays.npz; results/task37_numbers.csv", vcount(tv)["worse"] == 8 and vcount(ta)["worse"] == 8 and len(tv) == len(ta) == 8
    and all(x > 0 for x in T36diff("averaged", "ar_vp", "model")) and all(x > 0 for x in T36diff("averaged", "ar_dds_nz", "model"))
    and kd("task36.averaged.step1.vp_minus_wifo2")["worse"] == 8 and kd("task36.averaged.step1.arn_minus_wifo2")["worse"] == 8, "", "recomputed (new in 7.0, item F2)", extra=("With the four copies averaged",))
rng("R2-18", "by 0.36 to 3.52~dB", "0.36", "3.52", tv.a_minus_b_db, "task36_diffs.csv: ar_vp - model, input averaged, step 1, the 8 cases", " dB", key="task36.averaged.step1.vp_minus_wifo2")
second_range(T36diff("averaged", "ar_vp", "model"), "task36_arrays.npz (ar_vp - model, averaged, full precision)", tab=T36tab("averaged", "ar_vp", "model"))
rng("R2-19", "and 0.36 to 1.69~dB", "0.36", "1.69", ta.a_minus_b_db, "task36_diffs.csv: ar_dds_nz - model, input averaged, step 1, the 8 cases", " dB", key="task36.averaged.step1.arn_minus_wifo2")
second_range(T36diff("averaged", "ar_dds_nz", "model"), "task36_arrays.npz (ar_dds_nz - model, averaged, full precision)", tab=T36tab("averaged", "ar_dds_nz", "model"))
_units36 = sorted(set(t36n.unit))
_chg_tab = [x for x in (t36n[(t36n.method == "model") & (t36n.input == "averaged")].set_index("unit").step1_db - t36n[(t36n.method == "model") & (t36n.input == "released")].set_index("unit").step1_db).tolist()]
_chg_arr = [t36_nmse_from_arrays(u, "averaged", "model") - t36_nmse_from_arrays(u, "released", "model") for u in _units36]
bound("R2-20", "its own error changes by at most 0.13~dB", "0.13", _chg_tab, "task36_nmse.csv: model step 1, averaged minus released, the 8 units", " dB", key="task36.step1.change_when_copies_averaged.wifo2")
second_bound(_chg_arr, "task36_arrays.npz (per-sample errors of the model, pooled NMSE, averaged minus released)")
_cv = [x for x in (t36n[(t36n.method == "ar_vp") & (t36n.input == "averaged")].set_index("unit").step1_db - t36n[(t36n.method == "ar_vp") & (t36n.input == "released")].set_index("unit").step1_db).tolist()]
_ca = [x for x in (t36n[(t36n.method == "ar_dds_nz") & (t36n.input == "averaged")].set_index("unit").step1_db - t36n[(t36n.method == "ar_dds_nz") & (t36n.input == "released")].set_index("unit").step1_db).tolist()]
_cm = T36("released", "model_copyavg", "model")
add("R2-21", "which suggests that it already pools the copies, as VP and AR-N do not", "interpretation", "WiFo-2's step-1 NMSE hardly changes when the copies are averaged, those of VP and AR-N do",
    f"step-1 NMSE, averaged minus released: WiFo-2 {min(_chg_tab):.2f} to {max(_chg_tab):.2f} dB; VP {min(_cv):.2f} to {max(_cv):.2f} dB (up to {max(abs(x) for x in _cv):.2f}); AR-N {min(_ca):.2f} to {max(_ca):.2f} dB (up to {max(abs(x) for x in _ca):.2f}); "
    f"WiFo-2's own output averaged over the four copies: {_cm.a_minus_b_db.min():.2f} to {_cm.a_minus_b_db.max():.2f} dB against its released output; {keyfmt('task36.step1.change_when_copies_averaged.vp')}; {keyfmt('task36.step1.change_when_copies_averaged.arn')}",
    "task36_nmse.csv; task36_diffs.csv (model_copyavg - model)", "match (interpretation)" if (max(abs(x) for x in _chg_tab) < 0.2 and max(abs(x) for x in _cv) > 1.0 and max(abs(x) for x in _ca) > 1.0) else "mismatch",
    "'suggests' is an interpretation: the numbers are consistent with it (WiFo-2 changes by at most 0.13 dB, VP by up to 2.35 dB and AR-N by up to 1.56 dB); they do not prove how the model uses the four antennas", "recomputed (new in 7.0, item F4)")
v1c = Pq("ar_vp", "model", "step1", U1C)
cv1c = vcount(v1c)
add("R2-14", "at 20~dB VP is better in 13 of the 14 cases and tied in one", "count", "13 better, 1 tied of 14", f"{cv1c['better']} better, {cv1c['tied']} tied, {cv1c['worse']} worse of {len(v1c)}; {keyfmt('nmse.step1.ar_vp_vs_wifo.on_wifo2_sets.20dB')}", v1c.attrs["src"],
    (cv1c["better"], cv1c["tied"]) == (13, 1) and len(v1c) == 14 and k_counts("nmse.step1.ar_vp_vs_wifo.on_wifo2_sets.20dB") == cv1c,
    "WiFo = the model of the groups u1c_s20_r50 and u1c_s20_r25 (WiFo-Base on the seven WiFo-2 sets); the clause on hold (R2-15, R2-16 of version 6.5) is removed from the text")
ovu = Pq("ar_vp", "model", "overall", U1)
count("R2-10", "Over the full horizon WiFo-2 is better than VP in 23 of the 28 cases", 23, vcount(ovu)["worse"], 28, len(ovu), ovu.attrs["src"] + ", VP worse = WiFo-2 better", cx=("ar_vp - model", "overall", "wifo2_all(u1_*)", "worse"))

# =============================================================================================== SECTION IV-C
bn1 = Pq("blend_dds_nz_fit", "model", "step1", U1)
bn_o = Pq("blend_dds_nz_fit", "model", "overall", U1)
cbo = vcount(bn_o)
add("R3-01", "Blend-N is better than WiFo-2 over the full horizon in all 28 cases", "count", "28 of 28", f"{cbo['better']} of {len(bn_o)}", bn_o.attrs["src"], cbo["better"] == 28 and count_row("blend_dds_nz_fit - model", "overall", "wifo2_all(u1_*)") == cbo, "")
add("R3-02", "and one step ahead in 26, with two ties (RTC3 at $L_f=4$)", "count + set names", "26 better; 2 ties = RTC3 at L_f = 4", f"{bc['better']} better, {bc['tied']} tied; tied cases {sorted(bn1[bn1.verdict == 'tied'].case)}",
    bn1.attrs["src"], bc["better"] == 26 and bc["tied"] == 2 and all(n.startswith("RTC3") and n.endswith("h4") for n in bn1[bn1.verdict == "tied"].case) and count_row("blend_dds_nz_fit - model", "step1", "wifo2_all(u1_*)") == bc, "")
for g_lab, gs, lo, hi in (("20", U1_20, "0.21", "7.84"), ("10", U1_10, "0.12", "4.74")):
    m = Pq("blend_dds_nz_fit", "model", "step1", gs)
    mb_ = m[m.verdict == "better"]
    rng(f"R3-03{'a' if g_lab == '20' else 'b'}", (f"by {lo} to {hi}~dB at 20~dB" if g_lab == "20" else f"by {lo} to {hi}~dB at 10~dB"), lo, hi, mb_.a_minus_b_db, m.attrs["src"] + f", verdict better ({len(mb_)} of 14 cases)",
        f"all 14 cases incl. ties: {m.a_minus_b_db.abs().min():.4f} to {m.a_minus_b_db.abs().max():.4f}", " dB")
S4 = {"DEC3", "QC17", "QC18", "QC19"}
ct = Pq("blend_holddd_nz_fit", "model", "step1", U1)
ct4 = ct[ct.name.isin(S4)]
bound("R3-04", "Ctrl gains at most 0.54~dB on WiFo-2", "0.54", (-ct4.a_minus_b_db).clip(lower=0).tolist(), ct4.attrs["src"] + ", DEC3 and QC17-QC19, 16 cases (gain = minus the difference)", unit=" dB",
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
rng("R3-06", "On the two measured sets Blend-N gains 0.12 to 0.40~dB", "0.12", "0.40", bm.a_minus_b_db, bm.attrs["src"] + ", the 8 measured cases", " dB", key="measured.released.step1.blend_minus_wifo2")
rng("R3-07", "and Ctrl 0.07 to 0.37~dB", "0.07", "0.37", cm.a_minus_b_db, cm.attrs["src"] + ", the 8 measured cases", " dB", key="measured.released.step1.ctrl_minus_wifo2")
add("R3-08a", "so that Blend-N leads Ctrl by only", "sign", "Blend-N has the lower NMSE (leads)", f"a - b for Blend-N minus Ctrl on the 8 measured cases: max {bcm.a_minus_b_db.max():+.4f}, verdicts {vcount(bcm)}", bcm.attrs["src"], bool((bcm.a_minus_b_db < 0).all()), "")
rng("R3-08", "by only 0.02 to 0.18~dB", "0.02", "0.18", bcm.a_minus_b_db, bcm.attrs["src"] + ", the 8 measured cases", unit=" dB",
    note="the share of the gain that Ctrl reaches is in row R3-08e")
_sh_lo, _sh_hi = fmt(_share.min(), 0), fmt(_share.max(), 0)
_sh_lo2, _sh_hi2 = fmt(_share2.min(), 0), fmt(_share2.max(), 0)
add("R3-08e", "50 to 90\\% of the gain needs no extrapolation", "range (percent)", "50 to 90 %",
    f"Ctrl gain / Blend-N gain over WiFo-2 at step 1, 100 x (WiFo-2 - Ctrl) / (WiFo-2 - Blend-N) in dB, per measured cell (8 cells, released inputs), pooled values task27_distribution.csv: "
    + "; ".join(f"{u.replace('u1_', '').replace('RM_0707', 'RM')}: {v:.4f}" for u, v in _share.items())
    + f"; smallest {_share.min():.4f} -> {_sh_lo}, largest {_share.max():.4f} -> {_sh_hi}; second computation from the per-sample errors (float64): smallest {_share2.min():.4f} -> {_sh_lo2}, largest {_share2.max():.4f} -> {_sh_hi2}; "
    f"largest difference between the two computations {float((_share - _share2).abs().max()):.1e} percentage points; pooled over the eight cells {_share_pooled:.1f}%",
    "task27_distribution.csv (pooled_db, step1, groups u1_*, sets RM_070703 and RM_070704; methods model, blend_holddd_nz_fit, blend_dds_nz_fit); kaggle/task25_outputs.zip (e1 / pow1)",
    (_sh_lo, _sh_hi, _sh_lo2, _sh_hi2) == ("50", "90", "50", "90") and len(_share) == 8 and bool((_share - _share2).abs().max() < 1e-2),
    f"'the gain' = the step-1 gain of Blend-N over WiFo-2, 'needs no extrapolation' = reached by Ctrl, which contains no AR predictor (Ctrl = blend_holddd_nz_fit: WiFo-2 and hold_dd, the last observed sample after the delay-domain scaling, one weight per future step fitted on the selection half; task25_core.py: no AR fit enters it); rounded half up to whole percent. "
    f"Ctrl cells above 50%: {int((_share > 50).sum())} of 8 (pooled {_share_pooled:.1f}%). The smallest unrounded share is {_share.min():.2f}% ({_share.idxmin()}), {_share.min() - 49.5:.2f} points above the rounding boundary 49.5, i.e. just under half before rounding; the other seven cells are at {sorted(round(v, 1) for v in _share if v != _share.min())}%. "
    f"The word 'denoising' of version 7.1 is gone: Ctrl is a blend, so its gain also contains the effect of one fitted weight per step; the Gain control (WiFo-2 times one fitted real gain per step, no hold) reaches {min(_gsh_rm03):.0f} to {max(_gsh_rm03):.0f}% of the Blend-N gain on RMC8 and {min(_gsh_rm04):.0f} to {max(_gsh_rm04):.0f}% on RMC9 in the same four cells each (changed in 7.2)",
    "recomputed (changed in 7.2)")
# item G1: the same three differences with the four copies averaged. Primary: task36_diffs.csv; second computation: differences of task36_nmse.csv
tb, tc, tbc = T36("averaged", "blend_dds_nz_fit", "model"), T36("averaged", "blend_holddd_nz_fit", "model"), T36("averaged", "blend_dds_nz_fit", "blend_holddd_nz_fit")
rng("R3-08b", "with the copies averaged: 0.18 to 0.52", "0.18", "0.52", tb.a_minus_b_db, "task36_diffs.csv: blend_dds_nz_fit - model, input averaged, step 1, the 8 cases", " dB", key="task36.averaged.step1.blend_minus_wifo2")
second_range(T36diff("averaged", "blend_dds_nz_fit", "model"), "task36_arrays.npz (blend_dds_nz_fit - model, averaged, full precision)", tab=T36tab("averaged", "blend_dds_nz_fit", "model"))
rng("R3-08c", "0.11 to 0.40", "0.11", "0.40", tc.a_minus_b_db, "task36_diffs.csv: blend_holddd_nz_fit - model, input averaged, step 1, the 8 cases", " dB", key="task36.averaged.step1.ctrl_minus_wifo2")
second_range(T36diff("averaged", "blend_holddd_nz_fit", "model"), "task36_arrays.npz (blend_holddd_nz_fit - model, averaged, full precision)", tab=T36tab("averaged", "blend_holddd_nz_fit", "model"))
bound("R3-08d", "at most 0.24~dB", "0.24", tbc.a_minus_b_db, "task36_diffs.csv: blend_dds_nz_fit - blend_holddd_nz_fit, input averaged, step 1, the 8 cases", unit=" dB", key="task36.averaged.step1.blend_minus_ctrl",
      note=f"all differences negative (Blend-N leads Ctrl): {bool((tbc.a_minus_b_db < 0).all())}")
second_bound(T36diff("averaged", "blend_dds_nz_fit", "blend_holddd_nz_fit"), "task36_arrays.npz (blend_dds_nz_fit - blend_holddd_nz_fit, averaged, full precision)", tab=T36tab("averaged", "blend_dds_nz_fit", "blend_holddd_nz_fit"))
rt_c = ct[ct.name == "RTC3"]
rt_g = Pq("model_gain_fit", "model", "step1", U1)
rt_g = rt_g[rt_g.name == "RTC3"]
rt_b = bc4[bc4.name == "RTC3"]
rng("R3-09", "On RTC3, Ctrl gains 1.41 to 3.22~dB", "1.41", "3.22", rt_c.a_minus_b_db, rt_c.attrs["src"] + ", RTC3, 4 cases", " dB")
rng("R3-10", "and Gain alone 2.04 to 2.30~dB", "2.04", "2.30", rt_g.a_minus_b_db, rt_g.attrs["src"] + ", RTC3, 4 cases", " dB")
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
add("R3-19", "chosen on only 16 noisy samples, it is still better than WiFo-2 one step ahead in 26 of its 28 cases and tied in two", "count", "26 better, 2 tied of 28", f"{c16['better']} better, {c16['tied']} tied of {len(n16)}; n16 in the unit meta: {sorted(set(META_DF[META_DF.group.isin(U1)].n16))}",
    n16.attrs["src"], (c16["better"], c16["tied"]) == (26, 2) and len(n16) == 28 and set(META_DF.n16) == {16} and count_row("blend_dds_nz16 - model", "step1", "wifo2_all(u1_*)") == c16, "numbers as in version 6.5; the sentence was shortened")
# item G3: Blend-N against VP on the 18 WiFo sets with WiFo-2; second computation from the per-sample errors of the unit files (the pair is in no stored file)
_g3 = []
for u in UNITS[UNITS.group == U3B].itertuples():
    v = unit_verdicts(u.unit, "blend_dds_nz_fit", "ar_vp")["step1"]
    _g3.append((u.set, v[0], v[3]))
_g3w, _g3t, _g3b = ({s for s, _, vd in _g3 if vd == k} for k in ("worse", "tied", "better"))
_pt = {s: pooled(U3B, s, "ar_vp", "step1") - pooled(U3B, s, "blend_dds_nz_fit", "step1") for s in W18}
_vp_lower = sorted((s for s, d in _pt.items() if d < 0), key=lambda x: int(x[1:]))
add("R3-G3", "Blend-N is not always best one step ahead. With WiFo-2, VP alone is better on D7 and D16 and tied on D17.", "set names", "VP better than Blend-N on D7, D16; tied on D17 (WiFo-2, 18 sets, step 1)",
    f"Blend-N minus VP, step 1, u3b_s20_r50, recomputed from the unit files (the bootstrap routine reproduces the stored ar_vp - model rows: {BOOT_OK}): worse (VP better) on {sorted(_g3w, key=lambda x: int(x[1:]))}, tied on {sorted(_g3t, key=lambda x: int(x[1:]))}, better on {len(_g3b)} sets; "
    f"sets where the pooled NMSE of VP is below that of Blend-N: {_vp_lower}; {keyfmt('nmse.step1.blend_vs_ar_vp.with_wifo2.18sets')}",
    "kaggle/task25_outputs.zip (per-sample e1.blend_dds_nz_fit and e1.ar_vp of the 18 units of u3b_s20_r50, bootstrap of task15b_core); task27_distribution.csv (pooled NMSE); results/task37_numbers.csv",
    BOOT_OK and _g3w == {"D7", "D16"} and _g3t == {"D17"} and len(_g3b) == 15 and k_counts("nmse.step1.blend_vs_ar_vp.with_wifo2.18sets") == {"better": 15, "tied": 1, "worse": 2}
    and "D17" in _vp_lower and {"D7", "D16"} <= set(_vp_lower), "'better' in the key = Blend-N better than VP (15 sets); the text speaks from the side of VP", "recomputed (new in 7.0, item G3)")
# item G4: Blend-N against the blend with ar_ext (joint AR, order chosen on clean futures up to L_h - 1)
ext_sel = ext[ext.selected == 1].set_index("unit")
ext_max = ext.groupby("unit").order_p.max()
is_vp = {u: bool(ext_sel.loc[u, "order_p"] == ext_max[u]) for u in ext_sel.index}
Lh_of = {u.unit: META[u.unit]["L"] for u in UNITS.itertuples()}
max_is_Lm1 = all(ext_max[u] == Lh_of[u] - 1 for u in ext_max.index)
cells46 = [u for u in UNITS.itertuples() if u.group in U1 + [U3]]
n_vp46 = sum(is_vp[u.unit] for u in cells46)
d_ve = pairs[(pairs.method_a == "ar_vp") & (pairs.method_b == "ar_ext") & (pairs.statistic == "step1")].set_index("unit")
vp_gap = float(d_ve[[is_vp[u] for u in d_ve.index]].a_minus_b_db.abs().max())
n_sel_per_unit = ext.groupby("unit").selected.sum()
add("R3-G4a", "whose order, up to $L_h-1$, is chosen on clean futures (VP itself in 32 of the 46 set--setting pairs)", "count", "32 of 46 set-setting pairs",
    f"kaggle_task25_ext_orders.csv: the selected order is the largest candidate order in {n_vp46} of {len(cells46)} set-setting pairs (units of u1_* and u3_s20_r50) and in {sum(is_vp.values())} of {len(is_vp)} units; the largest candidate order is L_h - 1 in every unit: {max_is_Lm1}; "
    f"exactly one order selected per unit: {bool((n_sel_per_unit == 1).all())}; where it is the largest, ar_ext equals ar_vp up to the numerical difference of the two solvers (largest |ar_vp - ar_ext| in task27_pairs.csv, step 1: {vp_gap:.4f} dB; tolerance 5e-4 dB); {keyfmt('ext.order_is_the_largest.set_setting_pairs')}",
    "kaggle_task25_ext_orders.csv (order_p, selected); task27_pairs.csv (ar_vp - ar_ext); unit meta L; results/task37_numbers.csv",
    n_vp46 == 32 and len(cells46) == 46 and max_is_Lm1 and bool((n_sel_per_unit == 1).all()) and vp_gap < 5.0e-4 and kv("ext.order_is_the_largest.set_setting_pairs") == "32 of 46",
    "'chosen on clean futures': the order is selected by the overall error ratio on the clean futures of the selection half (task25_core, kaggle_task25_ext_orders.csv selection_score_overall_ratio); the weights of the blend are fitted on noisy futures like every blend", "recomputed (new in 7.0, item G4)")
be = {k: Pq("blend_dds_nz_fit", "blend_ext_fit", "step1", gs) for k, gs in (("u3", [U3]), ("u3b", [U3B]), ("20", U1_20), ("10", U1_10))}
bev = {k: vcount(v) for k, v in be.items()}
add("R3-G4b", "is better than Blend-N on nine of the 18 WiFo sets", "count", "9 of 18 sets (with WiFo and with WiFo-2)",
    f"Blend-N minus blend_ext_fit, step 1: worse (blend_ext better) on {bev['u3']['worse']} of {len(be['u3'])} sets with WiFo ({bev['u3']['better']} better, {bev['u3']['tied']} tied) and on {bev['u3b']['worse']} of {len(be['u3b'])} with WiFo-2 ({bev['u3b']['better']} better, {bev['u3b']['tied']} tied); "
    f"{keyfmt('nmse.step1.blend_vs_blend_ext.with_wifo.18sets')}; {keyfmt('nmse.step1.blend_vs_blend_ext.with_wifo2.18sets')}", be["u3"].attrs["src"] + " ; " + be["u3b"].attrs["src"],
    bev["u3"]["worse"] == 9 and bev["u3b"]["worse"] == 9 and k_counts("nmse.step1.blend_vs_blend_ext.with_wifo.18sets")["worse"] == 9 and k_counts("nmse.step1.blend_vs_blend_ext.with_wifo2.18sets")["worse"] == 9
    and count_row("blend_dds_nz_fit - blend_ext_fit", "step1", U3) == bev["u3"] and count_row("blend_dds_nz_fit - blend_ext_fit", "step1", U3B) == bev["u3b"],
    "the text does not say with which model; both give nine", "recomputed (new in 7.0, item G4)")
add("R3-G4c", "and in five of the 14 cases at 20~dB", "count", "5 of 14 cases",
    f"Blend-N minus blend_ext_fit, step 1, 14 cases at 20 dB: worse {bev['20']['worse']} ({bev['20']['better']} better, {bev['20']['tied']} tied); {keyfmt('nmse.step1.blend_vs_blend_ext.wifo2_sets.20dB')}", be["20"].attrs["src"],
    bev["20"]["worse"] == 5 and len(be["20"]) == 14 and k_counts("nmse.step1.blend_vs_blend_ext.wifo2_sets.20dB")["worse"] == 5 and count_row("blend_dds_nz_fit - blend_ext_fit", "step1", "wifo2_snr20") == bev["20"], "", "recomputed (new in 7.0, item G4)")
add("R3-G4d", "and in none at 10~dB", "count", "0 of 14 cases",
    f"Blend-N minus blend_ext_fit, step 1, 14 cases at 10 dB: worse {bev['10']['worse']} ({bev['10']['better']} better, {bev['10']['tied']} tied); {keyfmt('nmse.step1.blend_vs_blend_ext.wifo2_sets.10dB')}", be["10"].attrs["src"],
    bev["10"]["worse"] == 0 and len(be["10"]) == 14 and k_counts("nmse.step1.blend_vs_blend_ext.wifo2_sets.10dB")["worse"] == 0 and count_row("blend_dds_nz_fit - blend_ext_fit", "step1", "wifo2_snr10") == bev["10"], "", "recomputed (new in 7.0, item G4)")

# =============================================================================================== SECTION IV-D
# Version 7.0: RMC8 and RMC9 (single-antenna links stored as four identical antennas) are left out of every rate claim: five multi-antenna sets, 20 cases.
def perc(group, s, m, users):
    r = rate[(rate.group == group) & (rate.set == s) & (rate.users == users) & (rate.gamma_db == 10)]
    mm_ = r[r.method == m].iloc[0]
    return float(mm_.rate_loss_step1), float(mm_.rate_perfect_step1)


def rs1(group, s, m, users):
    """Second source of the same numbers: step 1 of kaggle_task25_rate_steps.csv (rate_loss_10db, rate_perfect_10db)."""
    r = rsteps[(rsteps.group == group) & (rsteps.set == s) & (rsteps.users == users) & (rsteps.method == m) & (rsteps.step == 1)]
    return float(r.rate_loss_10db.iloc[0]), float(r.rate_perfect_10db.iloc[0])


def vl(group, s, users, gamma=10):
    """Rate loss at step 1 of ar_vp (task34_vp_rate.csv)."""
    r = vrate[(vrate.group == group) & (vrate.set == s) & (vrate.users == users) & (vrate.gamma_db == gamma) & (vrate.method == "ar_vp")]
    return float(r.rate_loss_step1.iloc[0])


def Vq(a, b, groups, gamma=10, stat="step1", sets=None):
    """Rate-pair rows of task34_vp_rate_diffs.csv (VP against another method) at the cell's largest user count."""
    m = vdiff[(vdiff.method_a == a) & (vdiff.method_b == b) & (vdiff.statistic == stat) & (vdiff.gamma_db == gamma) & vdiff.group.isin(groups)].copy()
    m = m[[u == UMAX[(g, s)] for u, g, s in zip(m.users, m.group, m.set)]]
    if sets is not None:
        m = m[m.set.isin(sets)]
    m["a_minus_b_db"] = m.a_minus_b
    m["name"] = [nm(g, s) for g, s in zip(m.group, m.set)]
    m["case"] = [case(g, s) for g, s in zip(m.group, m.set)]
    m.attrs["src"] = f"task34_vp_rate_diffs.csv: {a} - {b}, {stat}, gamma {gamma} dB, largest user count of the cell, groups {sorted(set(m.group))}, {len(m)} rows"
    return m


def RqU(a, b, groups, gamma, users, sets):
    """Rate-pair rows of kaggle_task25_rate_diffs.csv at an explicit user count U (all given sets, also those whose largest count is U)."""
    m = rdiffs[(rdiffs.method_a == a) & (rdiffs.method_b == b) & (rdiffs.statistic == "step1") & (rdiffs.gamma_db == gamma) & (rdiffs.users == users) & rdiffs.group.isin(groups) & rdiffs.set.isin(sets)].copy()
    m["a_minus_b_db"] = m.a_minus_b
    m["name"] = [nm(g, s) for g, s in zip(m.group, m.set)]
    m["case"] = [case(g, s) for g, s in zip(m.group, m.set)]
    m.attrs["src"] = f"kaggle_task25_rate_diffs.csv: {a} - {b}, step1, gamma {gamma} dB, U = {users}, groups {sorted(set(m.group))}, {len(m)} rows"
    return m


MULTI = [s for s in PAPER if s not in _MEAS_REPO]          # repository names of the five multi-antenna WiFo-2 sets
Us = {s: UMAX[("u1_s20_r50", s)] for s in PAPER}
MULTI_NAMES = [PAPER[s] for s in MULTI]
_ncase = lambda m: len(m[m.set.isin(MULTI)])
rb_all = Rq("blend_dds_nz_fit", "model", "step1", U1)
rb = rb_all[rb_all.set.isin(MULTI)]
crb = vcount(rb)
rbc_all = Rq("blend_dds_nz_fit", "blend_holddd_nz_fit", "step1", U1)
rbc = rbc_all[rbc_all.set.isin(MULTI)]
add("R4-01", "The five multi-antenna WiFo-2 sets give 20 cases", "count", "5 sets, 20 cases",
    f"sets of the seven without four identical antennas (task36_antenna_copies.csv lists {sorted(ID_SETS)}): {MULTI_NAMES}; cases = {len(set(rb.set))} sets x {len(rb) // max(1, len(set(rb.set)))} settings = {len(rb)} rate-pair rows (Blend-N - WiFo-2, gamma 10 dB, largest U); "
    f"{keyfmt('rate.multi_antenna_wifo2_sets')}", "kaggle_task25_rate_diffs.csv; task36_antenna_copies.csv; results/task37_numbers.csv",
    len(MULTI) == 5 and len(rb) == 20 and set(PAPER[s] for s in MULTI) == {"RTC3", "DEC3", "QC17", "QC18", "QC19"} and kv("rate.multi_antenna_wifo2_sets") == "RTC3;DEC3;QC17;QC18;QC19" and ID_OK,
    "the primary user counts are " + " ".join(f"{PAPER[s]} U={Us[s]}" for s in MULTI), "recomputed (new in 7.0, item H1)")
share = {PAPER[s]: perc("u1_s20_r50", s, "model", Us[s]) for s in MULTI}
share2 = {PAPER[s]: rs1("u1_s20_r50", s, "model", Us[s]) for s in MULTI}
rng("R4-02", "At 20~dB and $L_f=8$, WiFo-2 loses 3.1 to 13.0\\% of the perfect-CSI rate", "3.1", "13.0", [100 * a / b for a, b in share.values()],
    "kaggle_task25_rate.csv: u1_s20_r50, gamma 10 dB, largest user count, rate_loss_step1 / rate_perfect_step1 of model, the 5 multi-antenna sets", " %", key="rate.s20_r50.wifo2_loss_percent_of_perfect")
second_range([100 * a / b for a, b in share2.values()], "kaggle_task25_rate_steps.csv (step 1, rate_loss_10db / rate_perfect_10db)")


def reduction(group, s, m, users, fn=perc):
    a = fn(group, s, "model", users)[0]
    b = fn(group, s, m, users)[0]
    return 100 * (a - b) / a


red_b = {PAPER[s]: reduction("u1_s20_r50", s, "blend_dds_nz_fit", Us[s]) for s in MULTI}
red_c = {PAPER[s]: reduction("u1_s20_r50", s, "blend_holddd_nz_fit", Us[s]) for s in MULTI}
red_b2 = {PAPER[s]: reduction("u1_s20_r50", s, "blend_dds_nz_fit", Us[s], rs1) for s in MULTI}
red_c2 = {PAPER[s]: reduction("u1_s20_r50", s, "blend_holddd_nz_fit", Us[s], rs1) for s in MULTI}
add("R4-03", "Blend-N lowers this loss on all five sets", "count", "5 of 5", f"{sum(v > 0 for v in red_b.values())} of {len(red_b)} sets have a lower loss", "kaggle_task25_rate.csv (rate_loss_step1, model and blend_dds_nz_fit)",
    all(v > 0 for v in red_b.values()) and len(red_b) == 5, "")
rng("R4-04", "by 40 to 82\\%", "40", "82", list(red_b.values()), "kaggle_task25_rate.csv: (model - blend_dds_nz_fit) / model, step 1, gamma 10 dB, u1_s20_r50, 5 sets", " %", key="rate.s20_r50.blend_lowers_wifo2_loss_by_percent")
second_range(list(red_b2.values()), "kaggle_task25_rate_steps.csv (step 1)")
rng("R4-06", "and Ctrl by 1 to 28\\%", "1", "28", list(red_c.values()), "kaggle_task25_rate.csv: (model - blend_holddd_nz_fit) / model, step 1, gamma 10 dB, u1_s20_r50, 5 sets", unit=" %",
    note=f"Ctrl lowers the loss on all five sets: {all(v > 0 for v in red_c.values())}", key="rate.s20_r50.ctrl_lowers_wifo2_loss_by_percent")
second_range(list(red_c2.values()), "kaggle_task25_rate_steps.csv (step 1)")
if not all(v > 0 for v in red_c.values()):
    ROWS[-1]["match"] = "mismatch"
# item H4: Blend-N against WiFo-2 and against Ctrl in all 20 cases, also at gamma 0 and 20 dB and with U = 2
H4 = {}
for lab, g_, u_ in (("g10_Umax", 10, "max"), ("g0_Umax", 0, "max"), ("g20_Umax", 20, "max"), ("g10_U2", 10, 2)):
    for nm_, other in (("blend_vs_wifo2", "model"), ("blend_vs_ctrl", "blend_holddd_nz_fit")):
        if u_ == "max":
            d_ = Rq("blend_dds_nz_fit", other, "step1", U1, gamma=g_)
            d_ = d_[d_.set.isin(MULTI)]
        else:
            d_ = RqU("blend_dds_nz_fit", other, U1, g_, u_, MULTI)
        H4[(nm_, lab)] = d_
_h4ok = all(vcount(d_)["better"] == 20 and len(d_) == 20 for d_ in H4.values()) and all(k_counts(f"rate.step1.{nm_}.{lab}") == {"better": 20, "tied": 0, "worse": 0} for (nm_, lab) in H4)
add("R4-07", "Blend-N lowers the one-step loss of WiFo-2 and loses less rate than Ctrl in all 20 cases", "count", "20 of 20 (against WiFo-2) and 20 of 20 (against Ctrl), gamma 10 dB, largest U",
    f"verdict better against WiFo-2: {vcount(H4[('blend_vs_wifo2', 'g10_Umax')])['better']} of {len(H4[('blend_vs_wifo2', 'g10_Umax')])}; against Ctrl: {vcount(H4[('blend_vs_ctrl', 'g10_Umax')])['better']} of {len(H4[('blend_vs_ctrl', 'g10_Umax')])}; "
    f"{keyfmt('rate.step1.blend_vs_wifo2.g10_Umax')}; {keyfmt('rate.step1.blend_vs_ctrl.g10_Umax')}", H4[("blend_vs_wifo2", "g10_Umax")].attrs["src"] + " ; " + H4[("blend_vs_ctrl", "g10_Umax")].attrs["src"],
    vcount(H4[("blend_vs_wifo2", "g10_Umax")])["better"] == 20 and vcount(H4[("blend_vs_ctrl", "g10_Umax")])["better"] == 20 and len(H4[("blend_vs_wifo2", "g10_Umax")]) == 20 and _h4ok, "", "recomputed (new in 7.0, item H4)")
add("R4-14", "also at $\\gamma=0$ and 20~dB and with $U=2$", "count", "20 of 20 at gamma 0, at gamma 20, and with U = 2, against WiFo-2 and against Ctrl",
    "; ".join(f"{lab}: against WiFo-2 {vcount(H4[('blend_vs_wifo2', lab)])['better']} of {len(H4[('blend_vs_wifo2', lab)])}, against Ctrl {vcount(H4[('blend_vs_ctrl', lab)])['better']} of {len(H4[('blend_vs_ctrl', lab)])}" for lab in ("g0_Umax", "g20_Umax", "g10_U2"))
    + "; equal to the KEYs rate.step1.blend_vs_wifo2.* and rate.step1.blend_vs_ctrl.* (g0_Umax, g20_Umax, g10_U2: 20 better, 0 tied, 0 worse each)", "kaggle_task25_rate_diffs.csv: blend_dds_nz_fit - model and - blend_holddd_nz_fit, step1, gamma 0 and 20 (largest U) and U = 2 (gamma 10)",
    _h4ok, "U = 2 rows exist for all five sets (the sets with four antennas have U = 2 as their largest count)", "recomputed (new in 7.0, item H4)")
# item H5 (as in 6.5): the 18 WiFo sets
_red18 = {g_: {s_: reduction(g_, s_, "blend_dds_nz_fit", UMAX[(g_, s_)]) for s_ in W18} for g_ in (U3, U3B)}
_rd18 = {g_: Rq("blend_dds_nz_fit", "model", "step1", [g_]) for g_ in (U3, U3B)}
add("R4-11", "On the 18 WiFo sets it lowers the one-step loss on every set", "count", "18 of 18 (WiFo) and 18 of 18 (WiFo-2)",
    f"point reduction positive on {sum(v > 0 for v in _red18[U3].values())} of 18 (WiFo) and {sum(v > 0 for v in _red18[U3B].values())} of 18 (WiFo-2); verdict better {vcount(_rd18[U3])['better']} of {len(_rd18[U3])} (WiFo), {vcount(_rd18[U3B])['better']} of {len(_rd18[U3B])} (WiFo-2)",
    _rd18[U3].attrs["src"] + " ; " + _rd18[U3B].attrs["src"], all(v > 0 for g_ in (U3, U3B) for v in _red18[g_].values()) and all(vcount(_rd18[g_])["better"] == 18 for g_ in (U3, U3B)), "")
for gid, gname, lo, hi in (("a", U3, "36", "72"), ("b", U3B, "23", "85")):
    rng(f"R4-12{gid}", (f"by 36 to 72\\% for WiFo" if gid == "a" else "by 23 to 85\\% for WiFo-2"), lo, hi, list(_red18[gname].values()), f"kaggle_task25_rate.csv: (model - blend_dds_nz_fit) / model, step 1, gamma 10 dB, {gname}, 18 sets", " %",
        key=("rate.18sets.blend_lowers_wifo_loss_by_percent" if gid == "a" else "rate.18sets.blend_lowers_wifo2_loss_by_percent"))
    second_range([reduction(gname, s_, "blend_dds_nz_fit", UMAX[(gname, s_)], rs1) for s_ in W18], "kaggle_task25_rate_steps.csv (step 1)")
# item H6: AR-N against WiFo-2 at 20 dB
an_all = Rq("ar_dds", "model", "step1", U1_20)
an_r = an_all[an_all.set.isin(MULTI)]
can = vcount(an_r)
count("R4-13", "AR-N alone loses less rate than WiFo-2 in all 10 cases at 20~dB", 10, can["better"], 10, len(an_r), an_r.attrs["src"] + " (ar_dds = AR-N; ar_dds_nz is identical in 78/78 units)",
      note=f"verdicts {can}; the 10 cases = the five sets x two horizons at 20 dB", key="rate.step1.arn_vs_wifo2.20dB", key_verdict="better")
# item H7: VP against WiFo-2 in rate (task34_vp_rate_diffs.csv), with a check on the raw rate losses of task34_vp_rate.csv and kaggle_task25_rate.csv
vp20, vp10 = Vq("ar_vp", "model", U1_20, sets=MULTI), Vq("ar_vp", "model", U1_10, sets=MULTI)
cvp20, cvp10 = vcount(vp20), vcount(vp10)
_raw_lower = {c: vl(g, s, UMAX[(g, s)]) < perc(g, s, "model", UMAX[(g, s)])[0] for c, g, s in zip(vp20.case, vp20.group, vp20.set)}
add("R4-15", "VP alone loses less in six of them (QC17, QC19, DEC3)", "count + set names", "6 of the 10 cases at 20 dB; the sets QC17, QC19, DEC3",
    f"verdict better {cvp20['better']}, tied {cvp20['tied']}, worse {cvp20['worse']} of {len(vp20)}; better cases {sorted(vp20[vp20.verdict == 'better'].case)}; the raw loss of VP (task34_vp_rate.csv) is below that of WiFo-2 in {sum(_raw_lower.values())} cases, "
    f"the same cases as the verdict better: {set(c for c, v in _raw_lower.items() if v) == set(vp20[vp20.verdict == 'better'].case)}; {keyfmt('rate.step1.ar_vp_vs_wifo2.20dB')}", vp20.attrs["src"],
    cvp20["better"] == 6 and len(vp20) == 10 and set(vp20[vp20.verdict == "better"].name) == {"QC17", "QC19", "DEC3"} and k_counts("rate.step1.ar_vp_vs_wifo2.20dB") == cvp20, "", "recomputed (new in 7.0, item H7)")
add("R4-15b", "and in none at 10~dB", "count", "0 of the 10 cases at 10 dB", f"VP minus WiFo-2 in rate, 10 dB: better {cvp10['better']}, tied {cvp10['tied']}, worse {cvp10['worse']} of {len(vp10)}; {keyfmt('rate.step1.ar_vp_vs_wifo2.10dB')}", vp10.attrs["src"],
    cvp10["better"] == 0 and len(vp10) == 10 and k_counts("rate.step1.ar_vp_vs_wifo2.10dB") == cvp10, "", "recomputed (new in 7.0, item H7)", nth=1)
# item H8: the 18 WiFo sets
vw, vw2 = Vq("ar_vp", "model", [U3]), Vq("ar_vp", "model", [U3B])
cvw, cvw2 = vcount(vw), vcount(vw2)
add("R4-15c", "on the 18 WiFo sets it loses less than WiFo on 14 and less than WiFo-2 on 13", "count", "14 of 18 (WiFo) and 13 of 18 (WiFo-2)",
    f"VP minus the model in rate, 18 sets: WiFo better {cvw['better']}, tied {cvw['tied']}, worse {cvw['worse']} of {len(vw)}; WiFo-2 better {cvw2['better']}, tied {cvw2['tied']}, worse {cvw2['worse']} of {len(vw2)}; "
    f"{keyfmt('rate.step1.ar_vp_vs_wifo.18sets')}; {keyfmt('rate.step1.ar_vp_vs_wifo2.18sets')}", vw.attrs["src"] + " ; " + vw2.attrs["src"],
    cvw["better"] == 14 and cvw2["better"] == 13 and len(vw) == len(vw2) == 18 and k_counts("rate.step1.ar_vp_vs_wifo.18sets") == cvw and k_counts("rate.step1.ar_vp_vs_wifo2.18sets") == cvw2, "", "recomputed (new in 7.0, item H8)")
# item H9: VP against AR-N in rate
va, va18 = Vq("ar_vp", "ar_dds", U1, sets=MULTI), Vq("ar_vp", "ar_dds", [U3])
cva, cva18 = vcount(va), vcount(va18)
n_worse = cva["worse"] + cva18["worse"]
_vp_over = [vl(g, s, UMAX[(g, s)]) / perc(g, s, "ar_dds", UMAX[(g, s)])[0] for g, s in zip(va.group, va.set)]
_vp_over2 = [vl(g, s, UMAX[(g, s)]) / rs1(g, s, "ar_dds", UMAX[(g, s)])[0] for g, s in zip(va.group, va.set)]
add("R4-16a", "VP loses more rate than AR-N in 33 of the 38 set--setting pairs", "count", "33 of 38 set-setting pairs",
    f"VP minus AR-N in rate, step 1, gamma 10 dB, largest U: the 20 WiFo-2 cases {cva['better']} better, {cva['tied']} tied, {cva['worse']} worse; the 18 WiFo sets {cva18['better']} better, {cva18['tied']} tied, {cva18['worse']} worse; VP worse in {n_worse} of {len(va) + len(va18)}; "
    f"{keyfmt('rate.step1.ar_vp_vs_arn.pairs_worse')}", va.attrs["src"] + " ; " + va18.attrs["src"] + " (ar_dds = AR-N)",
    n_worse == 33 and len(va) + len(va18) == 38 and kv("rate.step1.ar_vp_vs_arn.pairs_worse") == "33 of 38", "'pairs' = the 20 WiFo-2 cases plus the 18 WiFo sets (VP and AR-N do not depend on the model)", "recomputed (new in 7.0, item H9)")
rng("R4-16b", "on the WiFo-2 sets 1.3 to 4.9 times as much", "1.3", "4.9", _vp_over, "task34_vp_rate.csv (ar_vp) / kaggle_task25_rate.csv (ar_dds): rate_loss_step1, gamma 10 dB, largest U, the 20 WiFo-2 cases", unit=" times",
    key="rate.step1.ar_vp_loss_over_arn_loss.wifo2_sets", note=f"ratio of the two losses; all above 1: {all(x > 1 for x in _vp_over)}")
second_range(_vp_over2, "task34_vp_rate.csv / kaggle_task25_rate_steps.csv (step 1)")
# item H10
nm20 = Pq("ar_vp", "ar_dds_nz", "step1", U1_20)
nm20 = nm20[nm20.set.isin(MULTI)]
cn20 = vcount(nm20)
count("R4-16c", "although at 20~dB it is better there in one-step NMSE in three of the 10 cases", 3, cn20["better"], 10, len(nm20), nm20.attrs["src"],
      note=f"VP minus AR-N in NMSE (ar_vp against ar_dds_nz, step 1, 20 dB, the five multi-antenna sets, both horizons): {cn20['better']} better, {cn20['tied']} tied, {cn20['worse']} worse; the text says 'better', which is the verdict (the point value of VP is below that of AR-N in {int((nm20.a_minus_b_db < 0).sum())} cases, two of them tied); 'there' = on the WiFo-2 sets (changed in 7.1)",
      key="nmse.step1.ar_vp_vs_arn.wifo2_multi_antenna.20dB", key_verdict="better")
if (cn20["better"], cn20["tied"], cn20["worse"]) != (3, 2, 5) or k_counts("nmse.step1.ar_vp_vs_arn.wifo2_multi_antenna.20dB") != cn20:
    ROWS[-1]["match"] = "mismatch"
# item H11: SGCS
sg_v = vsgcs[(vsgcs.method == "ar_vp") & vsgcs.group.isin(U1) & vsgcs.set.isin(MULTI)]
sg_a = sgcs[(sgcs.method == "ar_dds") & sgcs.group.isin(U1) & sgcs.set.isin(MULTI)]
sg_m = sg_v.merge(sg_a, on=["group", "set", "step_0_is_the_mean_over_steps"], suffixes=("_vp", "_arn"))
sg1, sg0 = sg_m[sg_m.step_0_is_the_mean_over_steps == 1], sg_m[sg_m.step_0_is_the_mean_over_steps == 0]
n_sg1 = int((sg1.sgcs_mean_over_test_half_vp < sg1.sgcs_mean_over_test_half_arn).sum())
add("R4-16d", "its squared generalized cosine similarity (SGCS) with the true channel is lower in all 20", "count", "20 of 20 cases (step 1)",
    f"step 1: SGCS of VP below that of AR-N in {n_sg1} of {len(sg1)} cases; mean over the steps: {int((sg0.sgcs_mean_over_test_half_vp < sg0.sgcs_mean_over_test_half_arn).sum())} of {len(sg0)}; {keyfmt('sgcs.step1.ar_vp_below_arn.wifo2_multi_antenna')}",
    "task34_vp_sgcs.csv (ar_vp); kaggle_task25_sgcs.csv (ar_dds = AR-N); the five multi-antenna sets, 4 settings", n_sg1 == 20 and len(sg1) == 20 and kv("sgcs.step1.ar_vp_below_arn.wifo2_multi_antenna") == "20 of 20",
    "the sentence follows 'One step ahead'; over the mean of the steps VP is below AR-N in fewer cases (see value_from_files)", "recomputed (new in 7.0, item H11)")
# item H12: DEC3
dec = {"hold": perc("u1_s20_r50", "O1drone", "hold", 4)[0], "model": perc("u1_s20_r50", "O1drone", "model", 4)[0]}
dec2 = {"hold": rs1("u1_s20_r50", "O1drone", "hold", 4)[0], "model": rs1("u1_s20_r50", "O1drone", "model", 4)[0]}
nm_diff = pooled("u1_s20_r50", "O1drone", "hold", "step1") - pooled("u1_s20_r50", "O1drone", "model", "step1")
_st = steps[(steps.unit == "u1_O1drone_s20_r50") & (steps.step == 1)].set_index("method").nmse_db
nm_diff2 = float(_st["hold"] - _st["model"])
add("R4-17a", "on DEC3 hold loses less rate than WiFo-2 at step~1 although its NMSE is 11.6~dB higher", "value", "hold rate loss < WiFo-2; 11.6 dB",
    f"rate loss at step 1 (U = 4, gamma 10): hold {dec['hold']:.4f}, WiFo-2 {dec['model']:.4f} (kaggle_task25_rate_steps.csv: {dec2['hold']:.4f}, {dec2['model']:.4f}); NMSE hold minus WiFo-2 at step 1: {nm_diff:.4f} dB -> {fmt(nm_diff, 1)} "
    f"(kaggle_task25_steps.csv: {nm_diff2:.4f} -> {fmt(nm_diff2, 1)}); {keyfmt('nmse.step1.hold_minus_wifo2.DEC3.s20_r50')}; {keyfmt('rate.step1.wifo2_vs_hold.DEC3.s20_r50')}",
    "kaggle_task25_rate.csv; kaggle_task25_rate_steps.csv; task27_distribution.csv; kaggle_task25_steps.csv (u1_s20_r50, O1drone); results/task37_numbers.csv",
    dec["hold"] < dec["model"] and dec2["hold"] < dec2["model"] and fmt(nm_diff, 1) == "11.6" and fmt(nm_diff2, 1) == "11.6" and fmt(float(kv("nmse.step1.hold_minus_wifo2.DEC3.s20_r50")), 1) == "11.6"
    and k_counts("rate.step1.wifo2_vs_hold.DEC3.s20_r50")["worse"] == 1, "")
sg = lambda m: float(sgcs[(sgcs.group == "u1_s20_r50") & (sgcs.set == "O1drone") & (sgcs.method == m) & (sgcs.step_0_is_the_mean_over_steps == 1)].sgcs_mean_over_test_half.iloc[0])
add("R4-17", "SGCS 0.977, against 0.964 for WiFo-2", "value", "0.977 (hold); 0.964 (WiFo-2)", f"step 1: hold {sg('hold'):.6f}, WiFo-2 {sg('model'):.6f}; {keyfmt('sgcs.step1.hold.DEC3.s20_r50')}; {keyfmt('sgcs.step1.model.DEC3.s20_r50')}",
    "kaggle_task25_sgcs.csv: u1_s20_r50, O1drone, step 1, methods hold and model; results/task37_numbers.csv", fmt(sg("hold"), 3) == "0.977" and fmt(sg("model"), 3) == "0.964" and kv("sgcs.step1.hold.DEC3.s20_r50") == "0.977" and kv("sgcs.step1.model.DEC3.s20_r50") == "0.964", "")
_hold_lin = 10 ** (pooled("u1_s20_r50", "O1drone", "hold", "step1") / 10)
_left = (1 - sg("hold")) / _hold_lin
add("R4-17b", "its error is mostly a complex gain common to the antennas, which matters little for precoding", "interpretation",
    "most of the error energy of hold on DEC3 is a common complex gain of the antenna vector, and it matters little for the precoder (high SGCS, less rate loss than WiFo-2)",
    f"SGCS is invariant to a common complex factor on the predicted channel vector (all antennas); 1 - SGCS of hold = {1 - sg('hold'):.4f} is the share of the channel power left after the best common complex gain, against the step-1 NMSE of hold {_hold_lin:.4f} (linear): "
    f"about {100 * _left:.0f}% of the error energy would remain after such a gain (the rest, {100 * (1 - _left):.0f}%, is a common complex gain); precoding quality: SGCS of hold {sg('hold'):.3f} against {sg('model'):.3f} for WiFo-2, "
    f"rate loss at step 1 of hold {dec['hold']:.4f} against {dec['model']:.4f} for WiFo-2 (row R4-17a)", "kaggle_task25_sgcs.csv; task27_distribution.csv (hold step 1); kaggle_task25_rate_steps.csv",
    "match (interpretation)" if (_left < 0.5 and sg("hold") > sg("model") and dec["hold"] < dec["model"]) else "mismatch",
    "'complex gain' is what the SGCS is invariant to (a complex scalar per sample and subcarrier, common to the antennas; gate G21 of task25_core.py), so the decomposition is per subcarrier and antenna-common; it is approximate (SGCS is a mean over samples and subcarriers, the NMSE a pooled ratio); "
    "the new wording does not say 'phase', which the SGCS cannot separate from the amplitude; 'matters little for precoding' is read from the two numbers of the sentence (hold has the higher SGCS and the lower rate loss than WiFo-2 although its NMSE is 11.6 dB higher), "
    "not from a separate experiment", "recomputed (changed in 7.1; interpretation)")

# =============================================================================================== CONCLUSION AND LIMITATIONS
add("CON-01", "at 20~dB it beats WiFo on 16 of its 18 test sets and WiFo-2 on 14 of those sets and on four of its own seven", "count", "16 of 18; 14 of those; 4 of its 7", f"{c3['better']} of 18; {c3b['better']} of 18; {c1a['better']} of 7 (r25: {c1b['better']} of 7)",
    vp_m20.attrs["src"] + " ; " + vp_m3b.attrs["src"], (c3["better"], c3b["better"], c1a["better"]) == (16, 14, 4), "", "recomputed")
add("CON-02", "lowers the one-step error in 26 of 28 cases and the rate loss in all 20 multi-antenna cases", "count", "26 of 28 (error); 20 of 20 (rate, multi-antenna cases)",
    f"error: {bc['better']} better, {bc['tied']} tied of {len(bn1)}; rate loss (Blend-N minus WiFo-2, gamma 10 dB, largest U, the five multi-antenna sets): {crb['better']} better of {len(rb)}; {keyfmt('rate.step1.blend_vs_wifo2.g10_Umax')}",
    bn1.attrs["src"] + " ; " + rb.attrs["src"], bc["better"] == 26 and crb["better"] == 20 and len(rb) == 20 and k_counts("rate.step1.blend_vs_wifo2.g10_Umax")["better"] == 20, "", "recomputed")
_bc16 = vcount(bc4s)
add("CON-03", "the AR part contributes mainly on the QuaDRiGa and DeepMIMO sets; on the measured sets a denoised hold does almost as well", "qualitative", "AR part contributes mainly on the QuaDRiGa sets (QC17-QC19 and the 18 WiFo sets) and on DEC3 (DeepMIMO); on RMC8 and RMC9 Ctrl is almost as good as Blend-N",
    f"Blend-N better than Ctrl in {_bc16['better']} of {len(bc4s)} cases on DEC3 and QC17-QC19 (by 0.56 to 7.82 dB) and on the 18 WiFo sets (QuaDRiGa) in {sum(b for g, st, o, b, n_ in combos if o == 'blend_holddd_nz_fit')} of {sum(n_ for g, st, o, b, n_ in combos if o == 'blend_holddd_nz_fit')} set comparisons (18 sets x step 1 and overall x WiFo and WiFo-2, row R3-14); tied with Ctrl on RTC3 ({cbt['tied']} of {len(rt_b)}); on the two measured sets Blend-N leads Ctrl by {bcm.a_minus_b_db.abs().min():.2f} to {bcm.a_minus_b_db.abs().max():.2f} dB "
    f"(Blend-N better than Ctrl in {vcount(bcm)['better']} of {len(bcm)} measured cases: the AR part still adds a little there; with the copies averaged at most {max(abs(x) for x in T36diff('averaged', 'blend_dds_nz_fit', 'blend_holddd_nz_fit')):.2f} dB); Ctrl reaches {_share.min():.0f} to {_share.max():.0f}% of the step-1 gain of Blend-N over WiFo-2 on the measured sets (row R3-08e)",
    "rows R3-05, R3-05b, R3-08, R3-08d, R3-08e, R3-13, R3-14", "match (qualitative)" if (_bc16["better"] == 16 and cbt["tied"] == 4 and bool((bcm.a_minus_b_db < 0).all()) and vcount(bcm)["better"] == 8
                                                                                       and all(b == 18 and n_ == 18 for g, st, o, b, n_ in combos if o == "blend_holddd_nz_fit")) else "mismatch",
    "'mainly on the QuaDRiGa and DeepMIMO sets' summarises 16 of 16 better on DEC3 and QC17-QC19 (by 0.56 to 7.82 dB) and 18 of 18 on each of the 4 comparisons with Ctrl on the 18 WiFo sets (row R3-14), against 8 of 8 better on the two measured sets by only 0.02 to 0.18 dB; "
    "'QuaDRiGa' = QC17-QC19 and the WiFo sets D1-D18 (generated with QuaDRiGa, Section II), 'DeepMIMO' = DEC3; RTC3 (ray tracing, Sionna) is named in neither, and there Blend-N is tied with Ctrl in 4 of 4 cases, so the AR part adds nothing on it: the new wording no longer counts RTC3 among the sets where the AR part contributes; "
    "'almost as well' = the measured-set lead of Blend-N over Ctrl is 0.02 to 0.18 dB (changed in 7.2)", "recomputed (changed in 7.2)")
ar10 = Pq("ar_dds_nz", "model", "step1", U1_10)
ar10v = Pq("ar_dds_nz", "ar_vp", "step1", U1_10)
c_ar10, c_ar10v = vcount(ar10), vcount(ar10v)
add("CON-04", "the models are mostly ahead over the full horizon. WiFo-2 is also mostly ahead at 10~dB, where a noise-aware variant closes the gap only in part", "qualitative",
    "models mostly ahead of VP over the full horizon; WiFo-2 mostly ahead at 10 dB; AR-N closes the 10 dB gap only in part",
    f"full horizon, VP worse than the model: WiFo {ov[U3]['worse']} of 18, WiFo-2 on the WiFo sets {ov[U3B]['worse']} of 18, WiFo-2 on its 28 cases {vcount(ovu)['worse']} of 28; 10 dB step 1, VP vs WiFo-2 {s10['better']}/{s10['tied']}/{s10['worse']} of 14; "
    f"AR-N vs VP {c_ar10v['better']}/{c_ar10v['tied']}/{c_ar10v['worse']} (better/tied/worse), AR-N vs WiFo-2 {c_ar10['better']}/{c_ar10['tied']}/{c_ar10['worse']}",
    "task27_pairs.csv and kaggle_task25_diffs.csv (ar_vp - model, ar_dds - model, ar_vp - ar_dds_nz; read from ar_dds where identical)", vcount(ovu)["worse"] == 23 and s10["worse"] == 11 and c_ar10["worse"] == 8 and c_ar10v["better"] == 13,
    "AR-N is better than VP in 13 of 14 cases at 10 dB but still worse than WiFo-2 in 8 of 14: the gap is closed in part", "recomputed")
add("CON-06", "That lead is mostly gone within a few steps", "qualitative", "VP's one-step lead over the models is mostly gone within a few steps (item E3, I1)",
    f"number of the 18 sets on which VP has the lower NMSE, steps 1 to 8: WiFo {LW[:8]}, WiFo-2 {LW2[:8]}; at step 4: {LW[3]} and {LW2[3]} of 18 (at most one in six); WiFo from step 6 on: {LW[5:]}; WiFo-2 still leads VP's count of {LW2[7]} at step 8 and {LW2[8]} of 9 sets at step 9",
    "kaggle_task25_steps.csv (rows R1-18b, R1-18c)", "match (qualitative)" if (LW[3] <= 3 and LW2[3] <= 3 and LW[2] < LW[0] / 4 and LW2[2] < LW2[0] / 2 and all(v == 0 for v in LW[5:])) else "mismatch",
    "rule used: 'mostly gone' = VP has the lower NMSE on at most one set in six (3 of 18) from step 4 on, for both models; with WiFo-2, VP still has the lower NMSE on two of the 18 sets at steps 6 to 8 (the word 'mostly' covers these), against 14 at step 1", "recomputed (changed in 7.1)")
add("CON-07", "In multi-user rate that variant, not VP, is the stronger classical reference", "qualitative", "AR-N loses less rate than VP (and than WiFo-2 at 20 dB); VP does not",
    f"VP loses more rate than AR-N in {n_worse} of {len(va) + len(va18)} set-setting pairs (20 WiFo-2 cases and 18 WiFo sets); AR-N loses less rate than WiFo-2 in {can['better']} of {len(an_r)} cases at 20 dB, VP in {cvp20['better']} of {len(vp20)}",
    "rows R4-13, R4-15, R4-16a", "match (qualitative)" if (n_worse == 33 and can["better"] == 10 and cvp20["better"] == 6) else "mismatch", "'that variant' = AR-N, the noise-aware AR of the previous sentence", "recomputed (new in 7.0, items I2, H9)")
ar_m = Pq("ar_dds_nz", "model", "step1", U1)
ar_m = ar_m[ar_m.name.isin(MEASURED)]
ar_mo = Pq("ar_dds_nz", "model", "overall", U1)
ar_mo = ar_mo[ar_mo.name.isin(MEASURED)]
add("CON-05", "and ahead in every case on the two measured sets", "qualitative", "WiFo-2 is ahead of VP (and of AR-N) in every case on the two measured sets",
    f"WiFo-2 vs VP (8 cases): VP worse in {mc['worse']} at step 1 and {mco['worse']} overall; WiFo-2 vs AR-N: AR-N worse in {vcount(ar_m)['worse']} of {len(ar_m)} at step 1 and {vcount(ar_mo)['worse']} of {len(ar_mo)} overall",
    meas.attrs["src"] + " ; " + ar_m.attrs["src"], mc["worse"] == 8 and mco["worse"] == 8 and vcount(ar_m)["worse"] == 8 and vcount(ar_mo)["worse"] == 8,
    "the subject is WiFo-2 (previous sentence of the paragraph: 'WiFo-2 is also mostly ahead at 10 dB')", "recomputed")
external("COD-01", "The code and the per-sample results are available at \\url{https://github.com/Sakshamraina07/ECE-Letter}", "code and per-sample results are available at https://github.com/Sakshamraina07/ECE-Letter",
         "task28_text_checks_v7_3.csv rows C08, C08a (URL string); the pushed repository holds version 6.5 (commit 2ec6707c633aa1dee50815b38d45833a7236abe9, pushed in Task 33); the commits of versions 7.0, 7.1, 7.2 and 7.3 are local and are pushed only on the user's word",
         "statement about a repository; the URL string is checked in the static checks, the contents of the repository (code, per-sample results) are checked in the release folder, not in results/", "carried from version 6.5")
external("LIM-01", "Only two of the 25 sets are measured", "two of 25 sets are measured (RMC8, RMC9)", "header of final_text_from_planning_v6.tex (naming map); count of sets in kaggle_task25_cells.csv: "
         f"{len(set(cells.set))} distinct set names in the 78 units (18 WiFo sets + 7 WiFo-2 sets)", "'measured' is external", "carried from version 5.1 (CON-06)")
add("LIM-01b", "both single-antenna line-of-sight links at walking speed, so no measured multi-antenna channel is tested", "external + count", "RMC8 and RMC9 are single-antenna links; line of sight and walking speed",
    f"single-antenna: task36_antenna_copies.csv {ID_SETS}: 4 antennas, all samples have four identical antennas ({int(t36c.samples_with_identical_antennas.sum())} of {int(t36c.samples.sum())} samples); unit meta A = 4 for these units: {sorted(set(META_DF[META_DF.set.isin(_MEAS_REPO)].A))}; {keyfmt('task36.identical_antennas')}",
    "task36_antenna_copies.csv; results/task37_numbers.csv; description of the two measurement sets (line of sight, walking speed) is external: v7_0_changes.txt item I5", "external (not in results/)",
    "only the clause 'single-antenna' is checked in results/ (identical antennas in 2,000 of 2,000 samples of both files, laptop check task37_copies_range_check.py); 'line-of-sight' and 'walking speed' are not in any results file", "new in 7.0 (item I5)")
add("LIM-02", "AR-N was run with orders up to $L_h/2$ only", "design", "orders up to L_h/2", f"largest candidate order = L_h/2 in all 78 units: {mx}", "unit meta grid (zip)", mx, "", "recomputed")
_ns = set(META_DF.noise_seed) if "noise_seed" in META_DF else set()
_nm = set(META_DF.noise_mode) if "noise_mode" in META_DF else set()
add("LIM-02b", "and one noise realization is used", "design", "one noise draw (seed 20261207) in all 78 units",
    f"noise_seed in the unit meta of the 78 units: {sorted(_ns)}; noise_mode: {sorted(_nm)}; the noise of a unit is one standard-normal draw per tensor entry (task15b_core.noisy_stream)", "unit meta (zip), task15b_core.noisy_stream",
    _ns == {20261207} and len(META_DF) == 78, "one seed means one realization per unit; no repetition with other seeds is in results/", "recomputed (new in 7.0, item I5)")
external("LIM-03", "The WiFo-2 model tested is the largest released one", "Base-Dense is the largest released checkpoint", "version 5.1 audit row CON-07", "statement about the release", "carried from version 5.1 (CON-07)")
external("LIM-04", "D1--D16 favour WiFo", "D1-D16 are test splits of WiFo's pretraining configurations", "version 5.1 audit row DAT-05", "statement about the pretraining data", "carried from version 5.1")
external("LIM-05", "The blend needs a few noisy samples from the target configuration", "16 noisy samples suffice (R3-19)", "see R3-19", "statement of design", "recomputed")
add("ACK-01", "it also ran three CPU-only computations: the rate of VP, its truncated variant and the measured sets with averaged copies", "count + design", "three computations (Tasks 34, 38, 36), CPU only",
    "environment notes of the three runs: " + "; ".join(f"{n}: {l}" for n, l in ((f, [x for x in open(os.path.join(R, f), encoding='utf-8').read().splitlines() if x.startswith('cpu cores')][0]) for f in ('task34_environment.txt', 'task38_environment.txt', 'task36_environment.txt')))
    + "; the three run logs and output files exist: " + str(all(os.path.exists(os.path.join(R, f)) for f in ('task34_run.log', 'task36_run.log', 'task38_run.log', 'task34_vp_rate.csv', 'task36_nmse.csv', 'task38_nmse.csv'))),
    "results/task34_environment.txt, task36_environment.txt, task38_environment.txt (title lines: planning chat's cloud workspace)",
    all("no GPU" in open(os.path.join(R, f), encoding="utf-8").read() for f in ("task34_environment.txt", "task36_environment.txt", "task38_environment.txt")),
    "that Claude, not the authors, ran them is stated in the three environment notes ('planning chat's cloud workspace') and in v7_0_changes.txt item I6; the rest of the Acknowledgment (use of Claude for planning, code and text) is a statement about the work, not a number", "recomputed (new in 7.0, item I6)")

# =============================================================================================== CAPTIONS
add("CAP-01", "WiFo and WiFo-2 on the 18 WiFo test sets: step-1 NMSE (dB) on the test half, 20~dB observation noise, history and horizon of equal length", "count / design", "18 sets; 20 dB; L_h = L_f",
    f"{len(set(cells[cells.group == U3].set))} sets in u3 and u3b; snr {sorted(set(META_DF[META_DF.group.isin([U3, U3B])].snr_db))}; L = fut in all 36 cells: {bool((META_DF[META_DF.group.isin([U3, U3B])].L == META_DF[META_DF.group.isin([U3, U3B])].fut).all())}",
    "kaggle_task25_cells.csv; unit meta", set(META_DF[META_DF.group.isin([U3, U3B])].snr_db) == {20.0} and bool((META_DF[META_DF.group.isin([U3, U3B])].L == META_DF[META_DF.group.isin([U3, U3B])].fut).all()), "", "carried from version 5.1 (CAP-03, CAP-04)")
add("CAP-02", "WiFo-2 on its seven zero-shot time-domain test sets, 8 observed and 8 predicted samples", "count", "7 sets; 8 observed, 8 predicted", f"u1_s20_r50: L {sorted(set(META_DF[META_DF.group == 'u1_s20_r50'].L))}, fut {sorted(set(META_DF[META_DF.group == 'u1_s20_r50'].fut))}, 7 sets",
    "unit meta", set(META_DF[META_DF.group.isin(['u1_s20_r50', 'u1_s10_r50'])].L) == {8} and set(META_DF[META_DF.group.isin(['u1_s20_r50', 'u1_s10_r50'])].fut) == {8}, "", "carried from version 5.1 (CAP-05, CAP-07)")
add("CAP-03", "multi-user rate loss one step ahead (bit/s/Hz per user, $\\gamma=10$~dB, 20~dB observation noise)", "design", "gamma 10 dB, 20 dB", "Table II rate columns: u1_s20_r50, gamma 10, step 1, largest user count (see CAP-05)", "task27_table_wifo2_v6_values.csv", "match (design)", "the rate columns of Table II are checked cell by cell in CAP-05; the VP rate comes from task34_vp_rate.csv", "carried from version 5.1 (CAP-06)")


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
# Table II (version 7.0: 17 value columns after the set name, no source column; '--' for RMC8 and RMC9 in the rate block; VP, AR-N, WiFo-2, Ctrl, Blend-N rate columns)
tII = tex_cells(os.path.join(P, "table_wifo2_v6.tex"))
rst = rd("task34_vp_rate_steps.csv")


def rate_step1_steps(s_, m_, users):
    """Second source of the rate-loss cells: step 1 of the per-step files (task34_vp_rate_steps.csv for VP, kaggle_task25_rate_steps.csv for the others)."""
    if m_ == "ar_vp":
        r_ = rst[(rst.group == "u1_s20_r50") & (rst.set == s_) & (rst.users == users) & (rst.gamma_db == 10) & (rst.method == "ar_vp") & (rst.step == 1)]
        return float(r_.rate_loss.iloc[0])
    return rs1("u1_s20_r50", s_, m_, users)[0]


bad_II, bold_bad_II, bad_II2, dash_bad, n_II = 0, 0, 0, 0, 0
for name, s_ in ((PAPER[k], k) for k in PAPER):
    spec = [("u1_s20_r50", "step1", m) for m in ("hold", "ar_vp", "ar_dds_nz", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")] + [("u1_s20_r50", "overall", m) for m in ("ar_vp", "model", "blend_dds_nz_fit")] \
        + [("u1_s10_r50", "step1", m) for m in ("ar_dds_nz", "model", "blend_dds_nz_fit")]
    vals = [pooled(g, s_, m, st) for g, st, m in spec]
    exp = [rnd2(v, 2) for v in vals]
    rate_m = ("ar_vp", "ar_dds", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit")
    if s_ in _MEAS_REPO:
        exp += ["--"] * 5
        exp2 = ["--"] * 5
    else:
        exp += [fmt(vl("u1_s20_r50", s_, Us[s_]), 3)] + [fmt(perc("u1_s20_r50", s_, m_, Us[s_])[0], 3) for m_ in rate_m[1:]]
        exp2 = [fmt(rate_step1_steps(s_, m_, Us[s_]), 3) for m_ in rate_m]
    got = [c[0] for c in tII[name]]
    bold = [c[1] for c in tII[name]]
    b1 = min((1, 2, 3), key=lambda i: vals[i])                      # VP, AR-N, WiFo-2 in the 20 dB step-1 block
    b2 = min((6, 7), key=lambda i: vals[i])                         # VP, WiFo-2 in the full-horizon block
    b3 = min((9, 10), key=lambda i: vals[i])                        # AR-N, WiFo-2 in the 10 dB block
    expb = [i in (b1, b2, b3) for i in range(17)]
    n_II += 17
    bad_II += sum(e != g for e, g in zip(exp, got)) + abs(len(exp) - len(got))
    bad_II2 += sum(e != g for e, g in zip(exp[12:], exp2)) if s_ not in _MEAS_REPO else 0
    bold_bad_II += sum(b != e for b, e in zip(bold, expb)) + abs(len(bold) - len(expb))
    dash_bad += sum((g == "--") != (s_ in _MEAS_REPO) for g in got[12:])
rate_nodash = all(all(c[0] != "--" for c in tII[PAPER[k]][12:]) for k in MULTI)
add("CAP-05", "Lowest value among the single predictors (VP, AR-N, WiFo-2) of each NMSE group in bold", "design", "bold = lowest single predictor shown in each NMSE group; cells as in the files",
    f"Table II: {n_II} printed cells (7 sets x 17 value columns) compared with the rounded values of task27_distribution.csv and kaggle_task25_rate.csv / task34_vp_rate.csv, {bad_II} differ; the 25 rate cells of the five multi-antenna sets compared with the per-step files "
    f"(task34_vp_rate_steps.csv, kaggle_task25_rate_steps.csv): {bad_II2} differ; bold flag differs in {bold_bad_II} of {n_II}; '--' in the rate block exactly for RMC8 and RMC9: {dash_bad == 0}",
    "paper/table_wifo2_v6.tex against task27_distribution.csv, kaggle_task25_rate.csv, task34_vp_rate.csv (and the two per-step rate files)", bad_II == 0 and bold_bad_II == 0 and bad_II2 == 0 and dash_bad == 0 and rate_nodash,
    "bold: the lowest of VP, AR-N, WiFo-2 in the 20 dB step-1 block, of VP and WiFo-2 in the full-horizon block, of AR-N and WiFo-2 in the 10 dB block; Hold, Ctrl, Blend-N and the rate block carry no bold", "recomputed (Table II is new in 7.0)")
add("CAP-08", "RMC8 and RMC9 are single-antenna measurements stored as four identical antennas, so no multi-user rate is given for them.", "count + design", "RMC8 and RMC9: four identical antennas; no rate for them",
    f"task36_antenna_copies.csv: {sorted(ID_SETS)}, {int(t36c.samples_with_identical_antennas.sum())} of {int(t36c.samples.sum())} samples with four identical antennas ({ID_OK}); Table II rate cells of RMC8 and RMC9 are '--': "
    f"{all(c[0] == '--' for n in ('RMC8', 'RMC9') for c in tII[n][12:])}; the rate cells of the other five sets are numbers: {rate_nodash}; {keyfmt('task36.identical_antennas')}",
    "task36_antenna_copies.csv; paper/table_wifo2_v6.tex; results/task37_numbers.csv", ID_OK and all(c[0] == "--" for n in ("RMC8", "RMC9") for c in tII[n][12:]) and rate_nodash and kv("task36.identical_antennas") is not None,
    "'single-antenna' is inferred from four bit-identical antennas (the WiFo-2 release stores the link that way); the physical measurement set-up is external", "recomputed (new in 7.0, item H14)")
_core = open("task25_core.py", encoding="utf-8").read()
add("CAP-04b", "Blend-N combines AR-N with WiFo-2.", "design", "Blend-N = blend_dds_nz_fit = weighted combination of AR-N (ar_dds_nz) and the model (WiFo-2 in the u3b group)",
    "task25_core.py: " + ("'wb[\"fit_dds_nz\"], bb[\"blend_dds_nz_fit\"] = blend_with(st_dds[(lab_nz, pd_nz)], com, n_sel)' present" if 'bb["blend_dds_nz_fit"] = blend_with(st_dds[(lab_nz, pd_nz)], com, n_sel)' in _core else "line NOT found")
    + "; blend_with fits the weight of the predictor of its first argument against the second predictor of com (the model); Table I column Blend-N = blend_dds_nz_fit in group u3b_s20_r50 (compared cell by cell in CAP-04)",
    "task25_core.py (blend_with, blend_dds_nz_fit); paper/table_wifo_v6.tex", 'bb["blend_dds_nz_fit"] = blend_with(st_dds[(lab_nz, pd_nz)], com, n_sel)' in _core and 'st_dds[(lab_nz, pd_nz)]' in _core and bad_I == 0,
    "design statement checked in the code; 'AR-N' is the noise-aware AR with a dds-chosen order (ar_dds_nz)", "recomputed (new in 7.0, item D3)")
fg = pd.read_csv(os.path.join(R, "task27_fig_gap_vs_hold_values.csv"))
add("CAP-06", "WiFo and WiFo-2 on the 18 WiFo sets and WiFo-2 on its seven sets. Below zero, VP is better.", "count", "18 + 18 + 7 points at 20 dB with L_h = L_f; negative = VP better",
    f"{len(fg)} points: {fg.groupby('series').size().to_dict()}; groups {sorted(set(fg.group))}; sign check: vp_minus_model_db = vp - model on all points: {bool((abs(fg.vp_minus_model_db - (fg.vp_step1_db - fg.model_step1_db)) < 1.1e-4).all())}",
    "task27_fig_gap_vs_hold_values.csv", len(fg) == 43 and set(fg.group) == {U3, U3B, "u1_s20_r50"} and bool((abs(fg.vp_minus_model_db - (fg.vp_step1_db - fg.model_step1_db)) < 1.1e-4).all()), "", "recomputed")
fp = pd.read_csv(os.path.join(R, "task27_fig_per_step_values.csv"))
_bad_fp, _n_fp = 0, 0
for r_ in fp.itertuples():
    unit_ = f"u1_{r_.set_repository}_s20_r50"
    if r_.quantity == "nmse_db":
        v_ = steps[(steps.unit == unit_) & (steps.method == r_.method) & (steps.step == r_.step)].nmse_db
    elif r_.method == "ar_vp":
        v_ = rst[(rst.unit == unit_) & (rst.users == r_.users) & (rst.gamma_db == 10) & (rst.method == "ar_vp") & (rst.step == r_.step)].rate_loss
    else:
        v_ = rsteps[(rsteps.unit == unit_) & (rsteps.users == r_.users) & (rsteps.method == r_.method) & (rsteps.step == r_.step)].rate_loss_10db
    _n_fp += 1
    _bad_fp += not (len(v_) == 1 and abs(float(v_.iloc[0]) - float(r_.value)) < 1.1e-4)
_vp_in_rate = sorted(set(fp[(fp.quantity != "nmse_db")].method))
add("CAP-07", "Per prediction step with WiFo-2 at 20~dB, $L_h=L_f=8$: NMSE on a measured set (RMC8) and a simulated set (QC17), top, and multi-user rate loss per user on DEC3 and QC17, bottom.", "design",
    "WiFo-2, 20 dB, (8, 8); top RMC8 (measured) and QC17 (simulated) NMSE; bottom rate loss on DEC3 and QC17",
    f"panels {sorted(set(fp.panel))}; groups {sorted(set(fp.group))} (20 dB, ratio 0.5 = L_h = L_f = 8); {_n_fp} plotted values compared with kaggle_task25_steps.csv, kaggle_task25_rate_steps.csv and task34_vp_rate_steps.csv: {_bad_fp} differ; "
    f"rate panels: methods {_vp_in_rate}, users {sorted(set(fp[fp.quantity != 'nmse_db'].users))} (the largest count of both sets: {Us['O1drone']}, {Us['D17']}); the figure file itself was looked at (task27_figures.py output), not parsed",
    "task27_fig_per_step_values.csv; kaggle_task25_steps.csv; kaggle_task25_rate_steps.csv; task34_vp_rate_steps.csv", set(fp.panel) == {"RMC8", "QC17", "DEC3"} and set(fp.group) == {"u1_s20_r50"} and _bad_fp == 0 and set(fp[fp.quantity != "nmse_db"].users) == {4.0}
    and Us["O1drone"] == 4 and Us["D17"] == 4 and "ar_vp" in _vp_in_rate and len(fp) == 176, "'measured' / 'simulated' are external; the rate panels show gamma = 10 dB (CAP-03)", "recomputed (new caption in 7.0)")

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
_dups = {}
for _id, _a, _b in ROWSPAN:
    _dups.setdefault((_a, _b), []).append(_id)
_dups = {k: v for k, v in _dups.items() if len(v) > 1}
ROWS.append(dict(id="COV-03", location="whole text", sentence="(coverage check)", claim="no two rows claim the same piece of text", kind="coverage", value_in_text="every claimed span belongs to one row",
                 value_from_files=f"{len(ROWSPAN)} claimed spans, {len(_dups)} claimed by more than one row" + ("; " + "; ".join(f"{v} @ ...{FLAT[k[0]:k[0] + 60]}..." for k, v in _dups.items()) if _dups else ""),
                 source="paper/body_v6.tex", match="match" if not _dups else "mismatch", origin="recomputed",
                 note="a repeated sentence of the text gets one row per occurrence (nth); rows of a setting (SET-01 to SET-04) cover every occurrence of a phrase and are not counted here"))
if MISSING:
    for sn, k in MISSING:
        print("MISSING SNIPPET:", repr(sn), k)
    stop(f"{len(MISSING)} snippet(s) not found in the text")

# ----------------------------------------------------------------------------- item 3: the four statements
ST = []
# (a) E2: VP ties or loses to a model one step ahead only on the four sets where hold does best
ST.append(["a", "VP ties or loses to a model one step ahead only on the four sets where hold does best (D3, D8, D12, D15; Fig. 1)", "true" if a_ok else "false",
           "sets where VP is not better than WiFo or than WiFo-2 at step 1: " + "; ".join(f"{s_} (hold {holds[s_]:.2f}; vs WiFo {dict((r[0], r[2]) for r in rows_a)[s_]}, vs WiFo-2 {dict((r[0], r[3]) for r in rows_a)[s_]})" for s_ in sorted(notbest, key=lambda x: int(x[1:])))
           + f". The other {len(others)} sets: VP better than both; their hold step-1 NMSE lies between {min(holds[s_] for s_ in others):.2f} and {max(holds[s_] for s_ in others):.2f} dB. "
           + f"The four lowest hold step-1 NMSE: {sorted(low4_steps, key=lambda x: int(x[1:]))}; the fifth lowest, {hold_steps.set.iloc[4]}, is {gap5:.2f} dB above the fourth.",
           "task27_pairs.csv (ar_vp - model, step1, u3 and u3b); task27_distribution.csv and kaggle_task25_steps.csv (hold step1, u3)"])
# (b)
tied_b = bn1[bn1.verdict == "tied"]
ST.append(["b", "the two ties of Blend-N against WiFo-2 at step 1 are RTC3 with 4 predicted samples", "true" if (len(tied_b) == 2 and all(n.startswith("RTC3") and n.endswith("h4") for n in tied_b.case)) else "false",
           f"Blend-N minus WiFo-2, step 1, 28 u1 cases: better {bc['better']}, tied {bc['tied']}, worse {bc['worse']}; tied cases: {sorted(tied_b.case)} (h4 = L_f 4, h8 = L_f 8); differences {[round(float(v), 4) for v in tied_b.a_minus_b_db]}",
           bn1.attrs["src"]])
# (c) rate: VP against WiFo-2 on the five multi-antenna sets (replaces the statements (c) and (d) of version 6.5, which concerned all seven sets)
ST.append(["c", "VP loses less rate than WiFo-2 in six of the ten cases at 20 dB (QC17, QC19, DEC3, both horizons) and in none at 10 dB", "true" if (cvp20["better"] == 6 and cvp10["better"] == 0 and set(vp20[vp20.verdict == "better"].name) == {"QC17", "QC19", "DEC3"}) else "false",
           f"VP minus WiFo-2, rate loss at step 1, gamma 10 dB, largest user count, the five multi-antenna sets: 20 dB better {cvp20['better']}, tied {cvp20['tied']}, worse {cvp20['worse']} (better cases {sorted(vp20[vp20.verdict == 'better'].case)}); "
           f"10 dB better {cvp10['better']}, tied {cvp10['tied']}, worse {cvp10['worse']}", vp20.attrs["src"] + " ; " + vp10.attrs["src"]])
# (d)
ST.append(["d", "AR-N loses less rate than WiFo-2 in all ten cases at 20 dB, and VP loses more rate than AR-N in 33 of the 38 set-setting pairs", "true" if (can["better"] == 10 and n_worse == 33) else "false",
           f"AR-N (ar_dds) minus WiFo-2, rate loss at step 1, gamma 10 dB, largest user count, the five multi-antenna sets at 20 dB: better {can['better']}, tied {can['tied']}, worse {can['worse']}; "
           f"VP minus AR-N: {cva['better']} better, {cva['tied']} tied, {cva['worse']} worse on the 20 WiFo-2 cases, {cva18['better']} / {cva18['tied']} / {cva18['worse']} on the 18 WiFo sets", an_r.attrs["src"] + " ; " + va.attrs["src"]])

# ----------------------------------------------------------------------------- write
HEAD_ = ["id", "location", "sentence", "claim", "kind", "value_in_text", "value_from_files", "source", "match", "origin", "note", "change_vs_v7_2"]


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
        r["change_vs_v7_2"] = "new row"
        continue
    o = prev.loc[r["id"]]
    r["change_vs_v7_2"] = ("sentence changed" if re.sub(r"\s+", " ", str(o.sentence)) != re.sub(r"\s+", " ", r["sentence"]) else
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
print(f"\nAUDIT rows: {len(ROWS)}; by match: {dict(cnt)}; change vs v7.2: {dict(Counter(r['change_vs_v7_2'] for r in ROWS))}; removed ids: {REMOVED}")
print("\nMISMATCHES")
for r in ROWS:
    if r["match"] == "mismatch":
        print(f"  {r['id']}  [{r['location']}] {r['claim'][:90]}\n      text: {r['value_in_text']}\n      files: {r['value_from_files']}\n      {r['note']}")
print("\nSTATEMENTS")
for s in ST:
    print(f"  ({s[0]}) {s[2].upper()}: {s[1]}\n      {s[3]}")

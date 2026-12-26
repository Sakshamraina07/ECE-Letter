"""Task 28 (extended in Tasks 33, 37, 37b, 37c, 37d and, for versions 8.0 to 8.4, Tasks 41, 41b, 41c, 41d and 41e), items 2 and 3: audit of every number, count, range and set name in version 8.4 of the letter (paper/body_v8.tex, abstract to
acknowledgment, the captions of paper/table_wifo_v8.tex and paper/table_wifo2_v8.tex, and the two figure captions in the body), and the four statements of item 3.

    python task28_audit.py            # --dry: compute and print, write nothing; --show: print every row

Reads (never modifies): paper/body_v8.tex, paper/table_wifo_v8.tex, paper/table_wifo2_v8.tex, results/task27_{pairs,distribution,counts}.csv, results/task27_fig_*, results/task41_table_wifo{,2}_v8_values.csv,
results/task41_fig_{gap_vs_hold,per_step}_values.csv, results/task41_{numbers,pooled,user_correlation}.csv, results/kaggle_task25_{cells,diffs,rate,rate_diffs,rate_steps,steps}.csv,
results/task34_vp_{rate,rate_diffs,rate_steps}.csv, results/task36_{nmse,diffs,antenna_copies}.csv, results/task36_arrays.npz, results/task38_{nmse_diffs,arrays}, results/task39_*, results/task40_*,
results/task37_numbers.csv (first computation of the statements that version 8.0 keeps from version 7.3), results/final_text_audit_v7_3.csv (rows carried unchanged), results/final_text_audit_v8_3.csv (column change_vs_v8_3), paper/from_planning_task41e/claims_v8_4.csv,
kaggle/task25_outputs.zip (meta of the 78 unit files and the per-sample errors).
Writes: results/final_text_audit_v8_4.csv     one row per claim: id, location, sentence, claim, kind, value_in_text, value_from_files, source, match, origin, note, change_vs_v8_3
        results/task28_statements_v8_4.csv    evidence for the four statements (a) to (d)
Neither file is overwritten: the script stops if one exists with other content. The text is not edited.

Rules (kept from version 7.3). NMSE in dB on the test half; better / tied / worse are the verdicts of the project's bootstrap rule (wider of the paired and the circular-block 95 % interval,
blocks of 50, 2,000 resamples, seed 1234). A range or bound in the text is checked as the text states it: the values it covers are rounded half up to the printed digits, the printed ends must be the
smallest and the largest rounded value. Magnitudes are used for "by x to y dB". "match" needs the stated value and every computed value to print identically; the rows name each computation.
Rate claims use the cell's largest user count and gamma = 10 dB unless the text says otherwise. AR-N = ar_dds_nz; the unit files hold per-sample errors of ar_dds_nz and ar_dds, which the script
checks to be identical in all 78 cells, so every rate pair of AR-N is read from the ar_dds rows.
Version 8.0 (Task 41): the text was rewritten after a fourth review (PAD-N added, the pretraining match, the two measured sets reported apart with the four noisy copies averaged, 20 cases instead of
28). The verdicts that the text uses are computed here a SECOND time from the per-sample errors (unit files of the zip, task36/38/39/40 arrays) with this script's own implementation of the bootstrap
rule, which must first reproduce the stored verdicts; every such row also states the stored file and the key of task41_numbers.csv (the first computation by task41_numbers.py), and the row is a
match only if all of them print identically. Rows about other papers are "external" (source of v8_0_changes.txt, section 2), never "match". Statements that version 8.0 keeps unchanged from version 7.3
(sample counts, bootstrap settings, user groups, orders and quantiles, parameter counts) are carried from the audit of 7.3 after the claim string is found in the text (origin says so).
Version 8.1 (Task 41b): ten sentences of the body and one table caption changed after the audit of 8.0 (v8_1_changes.txt); no result, table value or figure changed. The rows of the changed or new statements are
computed a second time like those of 8.0: the per-step claims ("by step four", "by the fourth step") from kaggle_task25_steps.csv and task39_steps.csv (lowest of ar_vp, pad_ps, ar_dds_nz against the model, per set and
step, groups u3_s20_r50 and u3b_s20_r50), the divergence of PAD-N on RTC3 from the per-sample arrays of Task 39 (checked against results/task41_pooled.csv), the sentence of F11a from task36_diffs.csv (input
released) and task36_nmse.csv, and the case counts from this script's own verdicts. Rows of sentences that are gone are not written.
Version 8.2 (Task 41c): only the Acknowledgment was reworded (two sentences; same tool, same uses); the one row that quoted its wording (ACK-01) has a new claim string, nothing else in the script changed.
Version 8.3 (Task 41d): the text states that, one step ahead, the lead of the classical predictors grows with the one-step NMSE of hold, and drops some ranges and counts from Section IV (v8_3_changes.txt). The rows of the new
Version 8.4 (Task 41e, v8_4_changes.txt): the text no longer says that the lead grows with how fast the channel changes; it says that the rank correlation of version 8.3 rests on the two ends of the range and gives the correlations without them (0.42 and 0.57; 0.24 and 0.33), the lead of VP over WiFo-2 on the two fastest sets (more than 11 dB) and the two sets of the 10 dB statement. The rows of the correlations with the lowest of VP, PAD-N and AR-N, of the split into matched and unmatched sets, of 'its lead grows' and of 'by more the faster' are gone; new rows compute the statements again with scipy.stats.spearmanr and the audit's own bootstrap (rows RHO-ENDS, I-11); the abstract's tuned Prony predictor (A4) is back as in version 8.2.
statements are computed a SECOND time here, not by task41_numbers.py: the step-1 NMSE per set of hold, model, ar_vp, ar_dds_nz (unit files of kaggle/task25_outputs.zip, groups u3_s20_r50 and u3b_s20_r50 and the
five multi-antenna sets) and pad_ps (results/task39_arrays.npz), the rank correlations with scipy.stats.spearmanr (the first computation has its own rank code), and the verdicts of this script's bootstrap. Rows of sentences
that are gone (ranges, counts and the sentences of H7, H10a, H10b, I4b, R4-12a, R4-12b) are not written. Statements about what the hold NMSE measures and the words 'post hoc' are not numbers; they are rows of kind
'definition' and 'statement about the study' with the checks that can be made.
"""
import csv
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

R, P = "results", "paper"
OUT = os.path.join(R, "final_text_audit_v8_4.csv")          # Task 41e: version 8.4 of the text; the files of Tasks 28 to 41d are kept as they are
OUT_PREV = os.path.join(R, "final_text_audit_v8_3.csv")
OUT_ST = os.path.join(R, "task28_statements_v8_4.csv")
ZIP = os.path.join("kaggle", "task25_outputs.zip")


def stop(msg):
    sys.exit("STOP: " + msg)


# ----------------------------------------------------------------------------- data
rd = lambda n, **k: pd.read_csv(os.path.join(R, n), **k)
cells, diffs, pairs = rd("kaggle_task25_cells.csv"), rd("kaggle_task25_diffs.csv"), rd("task27_pairs.csv")
dist = rd("task27_distribution.csv")
rate, rdiffs = rd("kaggle_task25_rate.csv"), rd("kaggle_task25_rate_diffs.csv")
steps, rsteps = rd("kaggle_task25_steps.csv"), rd("kaggle_task25_rate_steps.csv")
vrate, vdiff, vrsteps = rd("task34_vp_rate.csv"), rd("task34_vp_rate_diffs.csv"), rd("task34_vp_rate_steps.csv")
t36n, t36d, t36c = rd("task36_nmse.csv"), rd("task36_diffs.csv"), rd("task36_antenna_copies.csv")
t38d = rd("task38_nmse_diffs.csv")
t39d, t39r, t39rd, t39s, t39g, t39k = rd("task39_nmse_diffs.csv"), rd("task39_rate.csv"), rd("task39_rate_diffs.csv"), rd("task39_steps.csv"), rd("task39_grid.csv"), rd("task39_checks.csv")
t40d, t40k = rd("task40_diffs.csv"), rd("task40_checks.csv")
pool41 = rd("task41_pooled.csv")
corr = rd("task41_user_correlation.csv")
N41 = rd("task41_numbers.csv", dtype=str, keep_default_na=False).set_index("key")        # first computation of the numbers of version 8.0 (task41_numbers.py)
N37 = rd("task37_numbers.csv", dtype=str, keep_default_na=False).set_index("key")        # first computation of the statements kept from version 7.3 (task37_numbers.py)
v73 = rd("final_text_audit_v7_3.csv", keep_default_na=False).set_index("id")
A36, A38, A39, A40 = (np.load(os.path.join(R, f), allow_pickle=False) for f in ("task36_arrays.npz", "task38_arrays.npz", "task39_arrays.npz", "task40_arrays.npz"))
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
REPO = {v: k for k, v in PAPER.items()}
MEASURED_R = ["RM_070703", "RM_070704"]
MEASURED = {"RMC8", "RMC9"}
MULTI = [s for s in PAPER if s not in MEASURED_R]           # repository names of the five multi-antenna WiFo-2 sets
MULTI_N = [PAPER[s] for s in MULTI]
OTHER4 = ["O1drone", "D17", "D18", "D19"]
MATCHED = ["D3", "D4", "D7", "D8", "D12", "D15", "D16"]       # external: WiFo Table 1 against WiFo-2 preprint Table 7 (v8_0_changes.txt, X3)
U3, U3B = "u3_s20_r50", "u3b_s20_r50"
U1_20, U1_10, U1C = ["u1_s20_r50", "u1_s20_r25"], ["u1_s10_r50", "u1_s10_r25"], ["u1c_s20_r50", "u1c_s20_r25"]
U1 = U1_20 + U1_10
UNITS = cells[["group", "unit", "set"]].drop_duplicates().reset_index(drop=True)
if len(UNITS) != 78:
    stop("expected 78 units")
W18 = [f"D{i}" for i in range(1, 19)]
VP, ARN, ARNR, BLEND, CTRL, GAIN, MODEL, PAD, PADN1 = "ar_vp", "ar_dds_nz", "ar_dds", "blend_dds_nz_fit", "blend_holddd_nz_fit", "model_gain_fit", "model", "pad_ps", "pad_n"
NEWP = ("pad_ps", "pad_n", "pad_4", "pad_s1")


def nm(group, s):
    return PAPER[s] if group.startswith("u1") else s


def hz(group):
    return {"r50": "h8", "r25": "h4"}[group.split("_")[-1]]


def case(group, s):
    """Display label of a cell: the paper name with noise level and horizon for the WiFo-2 sets, the set name for the WiFo sets."""
    if group.startswith("u3"):
        return s
    return f"{PAPER[s]}@{group.split('_')[1][1:]}dB,{hz(group)}"


# ----------------------------------------------------------------------------- unit pass: meta of the 78 units, identity of ar_dds_nz and ar_dds
zf = zipfile.ZipFile(ZIP)
META, ident, UNIT_A = {}, [], {}
for u in UNITS.itertuples():
    a = np.load(io.BytesIO(zf.read(f"task25/units/{u.unit}.npz")), allow_pickle=False)
    m = json.loads(str(a["__meta__"]))
    META[u.unit] = {k: m[k] for k in ("n", "T", "A", "K", "L", "fut", "n_sel", "n_test", "snr_db", "grid", "n16", "mu_users")}
    META[u.unit].update({k: m.get(k) for k in ("noise_seed", "noise_mode")})
    ident.append(all(np.array_equal(a[f"{k}.ar_dds_nz"], a[f"{k}.ar_dds"]) for k in ("e1", "eo")))
    UNIT_A[u.unit] = {k: np.asarray(a[k], np.float64) for k in a.files if k.startswith(("e1.", "eo.")) or k in ("pow1", "powo")}
N_IDENT = int(sum(ident))
IDENT_OK = N_IDENT == 78
print(f"ar_dds_nz identical to ar_dds (per-sample step-1 and overall errors, bit for bit) in {N_IDENT} of 78 units")
META_DF = pd.DataFrame([dict(unit=u.unit, group=u.group, set=u.set, **META[u.unit]) for u in UNITS.itertuples()])
UNIT_ROW = {u.unit: u for u in UNITS.itertuples()}


# ----------------------------------------------------------------------------- the bootstrap rule, this script's own implementation (second computation)
BOOT_B, BOOT_SEED, BOOT_BLOCK = 2000, 1234, 50
_IDX = {}


def boot_idx(n):
    """Paired resamples (2,000 x n draws with replacement) and circular-block resamples (blocks of 50, wrapping around the end, n // 50 + 1 blocks cut to n), both from default_rng(1234)."""
    if n not in _IDX:
        paired = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_B, n))
        nb = -(-n // BOOT_BLOCK)
        starts = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_B, nb))
        block = ((starts[:, :, None] + np.arange(BOOT_BLOCK)[None, None, :]) % n).reshape(BOOT_B, nb * BOOT_BLOCK)[:, :n]
        _IDX[n] = (paired, block)
    return _IDX[n]


def verdict_of(lo, hi):
    return "better" if hi < 0 else ("worse" if lo > 0 else "tied")


def ratios(u, m, form="released"):
    """Per-sample error / power (step 1, overall) of method m in unit u. form 'averaged': the measured sets with the four noisy copies averaged (task36 and task40 arrays)."""
    ur = UNIT_ROW[u] if isinstance(u, str) else u
    unit = ur.unit
    if form in ("averaged", "rel36"):
        k = unit + ("|averaged|" if form == "averaged" else "|released|")
        src = A40 if (form == "averaged" and m in NEWP + ("vp_tk",)) else A36
        return np.asarray(src[k + "e1." + m], np.float64) / np.asarray(A36[k + "pow1"], np.float64), np.asarray(src[k + "eo." + m], np.float64) / np.asarray(A36[k + "powo"], np.float64)
    a = UNIT_A[unit]
    if m in NEWP or m == "vp_tk":
        ck = ("WiFo|%s|s20|r50" % ur.set) if ur.group.startswith("u3") else "WiFo-2|%s|s%s|r%s" % (ur.set, ur.group.split("_s")[1][:2], ur.group.split("_r")[1])
        src = A39 if m in NEWP else A38
        return np.asarray(src[ck + "|e1." + m], np.float64) / a["pow1"], np.asarray(src[ck + "|eo." + m], np.float64) / a["powo"]
    return a["e1." + m] / a["pow1"], a["eo." + m] / a["powo"]


_DC = {}


def dif(u, ma, mb, stat, form="released"):
    """Point difference (dB, a minus b) and verdict of the bootstrap rule from the per-sample arrays."""
    ur = UNIT_ROW[u] if isinstance(u, str) else u
    key = (ur.unit, ma, mb, stat, form)
    if key not in _DC:
        si = 0 if stat == "step1" else 1
        ra, rb = ratios(ur, ma, form)[si], ratios(ur, mb, form)[si]
        n = len(ra)
        with np.errstate(all="ignore"):
            point = 10 * np.log10(ra.mean()) - 10 * np.log10(rb.mean())
            ends = []
            for idx in boot_idx(n):
                d = 10 * np.log10(ra[idx].mean(axis=1)) - 10 * np.log10(rb[idx].mean(axis=1))
                ends += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        lo, hi = min(ends[0], ends[2]), max(ends[1], ends[3])
        if not np.isfinite([point, lo, hi]).all():
            stop(f"non-finite comparison {key}")
        _DC[key] = (float(point), lo, hi, verdict_of(lo, hi))
    return _DC[key]


def sel(groups, sets=None):
    groups = [groups] if isinstance(groups, str) else list(groups)
    d = UNITS[UNITS.group.isin(groups)]
    return d if sets is None else d[d.set.isin(sets)]


def PV(units, ma, mb, stat="step1", form="released"):
    """Second computation: one row per unit with label, set, point difference and verdict (own bootstrap)."""
    rows = []
    for u in units.itertuples():
        p, lo, hi, v = dif(u, ma, mb, stat, form)
        rows.append((case(u.group, u.set), u.set, u.group, p, v))
    d = pd.DataFrame(rows, columns=["label", "set", "group", "diff", "verdict"])
    d.attrs["src"] = f"per-sample errors (kaggle/task25_outputs.zip unit files{', task36/task40 arrays' if form == 'averaged' else ''}{', task39 arrays' if (ma in NEWP or mb in NEWP) else ''}{', task38 arrays' if 'vp_tk' in (ma, mb) and form != 'averaged' else ''}): {ma} - {mb}, {stat}{', copies averaged' if form == 'averaged' else ''}, {len(d)} units, own bootstrap"
    return d


# stored diff files in one table (unit, statistic, method_a, method_b, diff, verdict, file); form 'released' unless noted
_SC = ["unit", "statistic", "method_a", "method_b", "a_minus_b_db", "wide_lo", "wide_hi", "verdict"]
STORED = pd.concat([diffs[_SC].assign(file="kaggle_task25_diffs.csv"), pairs[_SC].assign(file="task27_pairs.csv"), t39d[_SC].assign(file="task39_nmse_diffs.csv"),
                    t38d[_SC].assign(file="task38_nmse_diffs.csv")], ignore_index=True)
FLIP = {"better": "worse", "worse": "better", "tied": "tied"}
_ST_AV = pd.concat([t36d[t36d.input == "averaged"][_SC].assign(file="task36_diffs.csv (averaged)"), t40d[_SC].assign(file="task40_diffs.csv (averaged)")], ignore_index=True)
_ST_REL = t36d[t36d.input == "released"][_SC].assign(file="task36_diffs.csv (released)")


def ST(units, ma, mb, stat="step1", form="released"):
    """Stored verdicts of the pair a - b for the given units (flipped when only b - a is stored; ar_dds_nz read from ar_dds where needed). None when the pair is not stored."""
    base = _ST_AV if form == "averaged" else (_ST_REL if form == "rel36" else STORED)
    out, files = [], set()
    for u in units.itertuples():
        found = None
        for (x, y) in ((ma, mb), (ma.replace("ar_dds_nz", "ar_dds"), mb.replace("ar_dds_nz", "ar_dds"))):
            r = base[(base.unit == u.unit) & (base.statistic == stat) & (base.method_a == x) & (base.method_b == y)]
            if len(r) == 1:
                found = (float(r.a_minus_b_db.iloc[0]), r.verdict.iloc[0], r.file.iloc[0], False)
                break
            r = base[(base.unit == u.unit) & (base.statistic == stat) & (base.method_a == y) & (base.method_b == x)]
            if len(r) == 1:
                found = (-float(r.a_minus_b_db.iloc[0]), FLIP[r.verdict.iloc[0]], r.file.iloc[0], True)
                break
        if found is None:
            return None
        out.append((case(u.group, u.set), u.set, u.group, found[0], found[1]))
        files.add(found[2] + (" (other order, flipped)" if found[3] else ""))
    d = pd.DataFrame(out, columns=["label", "set", "group", "diff", "verdict"])
    d.attrs["src"] = f"{'; '.join(sorted(files))}: {ma} - {mb}, {stat}, {len(d)} rows"
    return d


def vc(d):
    return {k: int((d.verdict == k).sum()) for k in ("better", "tied", "worse")}


def vstr(d):
    c = vc(d)
    return f"{c['better']} better, {c['tied']} tied, {c['worse']} worse"


def pooled(group, s, method, stat):
    x = dist[(dist.group == group) & (dist.set == s) & (dist.method == method) & (dist.statistic == stat)]
    if len(x) == 1:
        return float(x.iloc[0].pooled_db)
    x = pool41[(pool41.group == group) & (pool41.set == s) & (pool41.method == method) & (pool41.statistic == stat)]
    if len(x) != 1:
        stop(f"pooled value {group} {s} {method} {stat}: {len(x)} rows")
    return float(x.iloc[0].pooled_db)


# the bootstrap routine must reproduce the stored verdicts before it is used: ar_vp - model on all 78 units, both statistics, and pad_ps - ar_vp/model/ar_dds_nz of Task 39
_chk, _bad = [], 0
for _u in UNITS.itertuples():
    for _st in ("step1", "overall"):
        for _ma, _mb in ((VP, MODEL), (PAD, VP), (PAD, MODEL), (PAD, ARN)):
            _p, _lo, _hi, _v = dif(_u, _ma, _mb, _st)
            _r = STORED[(STORED.unit == _u.unit) & (STORED.statistic == _st) & (STORED.method_a == _ma) & (STORED.method_b == _mb)]
            if len(_r) != 1:
                continue
            _chk.append(abs(_p - float(_r.a_minus_b_db.iloc[0])))
            _bad += int(_v != _r.verdict.iloc[0])
BOOT_OK = _bad == 0 and max(_chk) < 1.1e-4 and len(_chk) == 78 * 2 * 4
print(f"own bootstrap reproduces the stored verdicts: {len(_chk)} rows (ar_vp - model, pad_ps - ar_vp / model / ar_dds_nz; step 1 and overall; 78 units), verdicts differing: {_bad}, largest point difference {max(_chk):.1e} dB: {BOOT_OK}")
if not BOOT_OK:
    stop("the audit's bootstrap does not reproduce the stored verdicts")


# =============================================================================================== TEXT
raw = open(os.path.join(P, "body_v8.tex"), encoding="utf-8").read().replace("\r\n", "\n")
lines = [l for l in raw.split("\n") if not l.lstrip().startswith("%")]
body = "\n".join(lines)
caps = {}
for name in ("table_wifo_v8", "table_wifo2_v8"):
    t = open(os.path.join(P, name + ".tex"), encoding="utf-8").read()
    caps[name] = re.search(r"\\caption\{(.*?)\}\n", t, re.S).group(1).strip()
FLAT = re.sub(r"\s+", " ", body).strip()
CAPSTART = len(FLAT) + 1
FLAT += " " + " ".join(f"[CAPTION {k}] {v}" for k, v in caps.items())
HEAD = [(m.start(), m.group(1)) for m in re.finditer(r"\\(?:sub)?section\*?\{([^}]*)\}", FLAT)]
ROMAN = {"Task, Data and Protocol": "Section II", "Predictors": "Section III", "Results": "Section IV", "One Step Ahead and Full Horizon on the WiFo Sets": "Section IV-A",
         "WiFo-2 on Its Own Test Sets": "Section IV-B", "What Blending Adds": "Section IV-C", "Multi-User Rate": "Section IV-D", "Conclusion": "Conclusion",
         "Introduction": "Introduction", "Acknowledgment": "Acknowledgment"}
SPANS, ROWSPAN, ROWS, MISSING = [], [], [], []


def where(pos):
    if pos >= CAPSTART:
        k = FLAT.rfind("[CAPTION ", 0, pos + 1)
        return "Caption " + FLAT[k + 9:FLAT.index("]", k)]
    for key, fig in (("fig:gap", "Fig. 1"), ("fig:perstep", "Fig. 2")):
        k = FLAT.rfind(r"\caption{", 0, pos + 1)
        if k >= 0 and FLAT.find("\\label{" + key + "}", k) > pos and FLAT.find("\\label{" + key + "}", k) - k < 600:
            return f"Caption ({fig})"
    loc = "Abstract"
    for p_, h in HEAD:
        if p_ <= pos:
            loc = ROMAN.get(h, h)
    if "\\textit{Limitations.}" in FLAT and pos >= FLAT.index("\\textit{Limitations.}") and loc != "Acknowledgment":
        loc = "Limitations"
    return loc


def sentence_at(pos):
    s = 0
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


def add(cid, snip, kind, tval, cval, src, ok, note="", origin="recomputed (new in 8.0)", nth=0, extra=()):
    pos = locate(snip, nth)
    SPANS.append((pos, pos + len(snip)))
    ROWSPAN.append((cid, pos, pos + len(snip)))
    for sn in extra:
        q = locate(sn)
        SPANS.append((q, q + len(sn)))
    if isinstance(ok, (bool, np.bool_)):
        ok = bool(ok)
    status = "match" if ok is True else ("mismatch" if ok is False else ok)
    ROWS.append(dict(id=cid, location=where(pos), sentence=sentence_at(pos), claim=snip, kind=kind, value_in_text=tval, value_from_files=cval, source=src, match=status, origin=origin, note=note))


def rhu(x, nd):
    q = Decimal(1).scaleb(-nd)
    return Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP)


def fmt(x, nd):
    return f"{abs(rhu(x, nd)):.{nd}f}"


def nd_of(s):
    return len(s.split(".")[1]) if "." in s else 0


def external(cid, snip, tval, src, note="", origin="carried from version 7.3", nth=0):
    add(cid, snip, "external", tval, "-", src, "external (not in results/)", note, origin, nth)


# ----------------------------------------------------------------------------- the first computation (task41_numbers.py, task37_numbers.py) and the claims list
CL = pd.read_csv(os.path.join(P, "from_planning_task41e", "claims_v8_4.csv"), sep="|", dtype=str, keep_default_na=False)


def keycheck(*ids):
    """The key of each claims_v8_4.csv row exists in the first computation and its value or detail contains the string that the row requires."""
    out, ok = [], True
    for i in ids:
        r = CL[CL.id == i]
        if len(r) != 1:
            stop(f"claims_v8_4.csv has no unique row {i}")
        r = r.iloc[0]
        N = N41 if r.source == "N41" else N37
        if r.key not in N.index:
            ok = False
            out.append(f"{i}: key {r.key} MISSING")
            continue
        txt = N.loc[r.key, "value"] + " | " + N.loc[r.key, "detail"]
        good = r.must_contain in txt
        ok &= good
        out.append(f"{r.source} {r.key} [{i}]: {N.loc[r.key, 'value']}" + ("" if good else f" [REQUIRED {r.must_contain!r} NOT FOUND]"))
    return ok, "; ".join(out)


def kvalue(key, src="N41"):
    return (N41 if src == "N41" else N37).loc[key, "value"]


def kcounts(key, src="N41"):
    m = re.fullmatch(r"(\d+) better, (\d+) tied, (\d+) worse", kvalue(key, src))
    return tuple(map(int, m.groups())) if m else None


def cnt3(d):
    c = vc(d)
    return (c["better"], c["tied"], c["worse"])


def labels(d, verdict):
    return list(d[d.verdict == verdict].label)


# ----------------------------------------------------------------------------- check helpers: each returns (ok, text)
def chk_counts(label, own, sto, want=None, key=None, key_src="N41"):
    o = cnt3(own)
    ok, txt = True, f"{label}: own {o[0]} better, {o[1]} tied, {o[2]} worse"
    if want is not None:
        ok &= o == tuple(want)
    if sto is not None:
        s = cnt3(sto)
        same = list(sto.verdict) == list(own.verdict) and max(abs(sto["diff"].values - own["diff"].values)) < 1.1e-4
        ok &= same
        txt += f"; stored {s[0]}/{s[1]}/{s[2]} per unit {'identical' if same else 'DIFFERENT'} ({sto.attrs['src']})"
    else:
        txt += "; stored: pair not in the stored files"
    if key is not None:
        k = kcounts(key, key_src)
        kk = k == o
        ok &= kk
        txt += f"; key {key} {'agrees' if kk else 'DIFFERS: ' + str(k)}"
    return bool(ok), txt


def chk_range(label, own_vals, sto_vals, lo_s, hi_s):
    own_vals = [abs(float(v)) for v in own_vals]
    if not own_vals:
        return False, f"{label}: no values"
    lo, hi = min(own_vals), max(own_vals)
    ok = fmt(lo, nd_of(lo_s)) == lo_s and fmt(hi, nd_of(hi_s)) == hi_s
    txt = f"{label}: own {lo:.4f} to {hi:.4f} (n = {len(own_vals)}) -> {fmt(lo, nd_of(lo_s))} to {fmt(hi, nd_of(hi_s))}"
    if sto_vals is not None:
        sv = [abs(float(v)) for v in sto_vals]
        slo, shi = min(sv), max(sv)
        sok = fmt(slo, nd_of(lo_s)) == lo_s and fmt(shi, nd_of(hi_s)) == hi_s
        ok &= sok
        txt += f"; stored {slo:.4f} to {shi:.4f} -> {fmt(slo, nd_of(lo_s))} to {fmt(shi, nd_of(hi_s))}"
    return bool(ok), txt


def chk_bound(label, own_vals, sto_vals, x_s):
    return chk_range(label, [max(abs(float(v)) for v in own_vals)], None if sto_vals is None else [max(abs(float(v)) for v in sto_vals)], x_s, x_s)


def chk_sets(label, got, want):
    ok = sorted(got) == sorted(want)
    return ok, f"{label}: {sorted(got)}" + ("" if ok else f" DIFFERS from {sorted(want)}")


def chk_true(label, cond, detail=""):
    return bool(cond), f"{label}: {'yes' if cond else 'NO'}" + (f" ({detail})" if detail else "")


def ROW(cid, snip, kind, tval, items, src, claims=(), note="", origin="recomputed (new in 8.0)", nth=0, extra=(), ext=False):
    ok = all(i[0] for i in items)
    txt = "; ".join(i[1] for i in items)
    if claims:
        kok, ktxt = keycheck(*claims)
        ok &= kok
        txt += "; first computation: " + ktxt
    add(cid, snip, kind, tval, txt, src, ok, note, origin, nth, extra)


# ----------------------------------------------------------------------------- unit groups
def S(groups, sets=None):
    return sel(groups, sets)


A3, A3B = S(U3), S(U3B)
B20, B10 = S(U1_20, MULTI), S(U1_10, MULTI)
BALL = pd.concat([B20, B10])
MEAS = S(U1, MEASURED_R)
if (len(A3), len(A3B), len(B20), len(B10), len(MEAS)) != (18, 18, 10, 10, 8):
    stop("unit groups have unexpected sizes")
MAT = S(U3B, MATCHED)
OTH = S(U3B, [s for s in W18 if s not in MATCHED])


def both(units, ma, mb, stat="step1", form="released"):
    """(own, stored) for the pair ma - mb on the units; stored is None if the pair is not in any stored file."""
    own = PV(units, ma, mb, stat, form)
    sto = ST(units, ma, mb, stat, form)
    return own, sto


# ----------------------------------------------------------------------------- the four value files of the tables and figures
TV1, TV2 = rd("task41_table_wifo_v8_values.csv"), rd("task41_table_wifo2_v8_values.csv")
FV1, FV2 = rd("task41_fig_gap_vs_hold_values.csv"), rd("task41_fig_per_step_values.csv")


# =============================================================================================== SECTION IV-A
hold_p = {s: pooled(U3B, s, "hold", "step1") for s in W18}
# --- E1
o, s = both(A3, VP, MODEL)
bo = o[o.verdict == "better"]
ROW("E1", "VP is better than WiFo on 16 of the 18 sets, by 0.28 to 3.85~dB, tied on D12 and worse on D15", "count + range + set names",
    "16 better; by 0.28 to 3.85 dB; tied D12; worse D15",
    [chk_counts("VP minus WiFo, step 1, 18 sets", o, s, (16, 1, 1), "a.step1.ar_vp_vs_wifo.18sets"),
     chk_range("magnitudes of the 16 'better' differences", bo["diff"], None if s is None else s[s.verdict == "better"]["diff"], "0.28", "3.85"),
     chk_sets("tied sets", labels(o, "tied"), ["D12"]), chk_sets("worse sets", labels(o, "worse"), ["D15"])],
    "task27_pairs.csv (ar_vp - model, step1, u3_s20_r50) and per-sample errors of the 18 u3 unit files (kaggle/task25_outputs.zip)", ("E1a", "E1b"))
# --- E2
o, s = both(A3, VP, MODEL, "overall")
ROW("E2", "Over the full horizon WiFo is better on all 18", "count", "WiFo better on 18 of 18",
    [chk_counts("VP minus WiFo, overall, 18 sets (VP worse = WiFo better)", o, s, (0, 0, 18), "a.overall.ar_vp_vs_wifo.18sets")],
    "task27_pairs.csv (ar_vp - model, overall, u3_s20_r50) and per-sample errors of the 18 u3 unit files", ("E2",), "the range 'by 1.03 to 3.06 dB' of version 8.2 is gone",
    origin="recomputed (new in 8.0; range removed in 8.3)")
# --- E3
o3, s3 = both(A3B, VP, MODEL)
ROW("E3", "VP is better one step ahead on 14 sets, by 0.93 to 11.77~dB, and worse on four (D3, D8, D12, D15)", "count + range + set names",
    "14 better by 0.93 to 11.77 dB; worse on D3, D8, D12, D15",
    [chk_counts("VP minus WiFo-2, step 1, 18 sets", o3, s3, (14, 0, 4), "a.step1.ar_vp_vs_wifo2.18sets"),
     chk_range("magnitudes of the 14 'better' differences", o3[o3.verdict == "better"]["diff"], None if s3 is None else s3[s3.verdict == "better"]["diff"], "0.93", "11.77"),
     chk_sets("worse sets", labels(o3, "worse"), ["D3", "D8", "D12", "D15"])],
    "task27_pairs.csv (ar_vp - model, step1, u3b_s20_r50) and per-sample errors of the 18 u3b unit files", ("E3a", "E3b"))
W4 = ["D3", "D8", "D12", "D15"]
low4 = sorted(hold_p, key=hold_p.get)[:4]
ROW("E4a", "and are matched", "set names", "D3, D8, D12, D15 are matched sets",
    [chk_sets("the four sets where VP is worse than WiFo-2", labels(o3, "worse"), W4), chk_true("all four are in the list of matched sets (X3)", set(W4) <= set(MATCHED)),
     chk_sets("matched sets: first computation", kvalue("pretraining.matched_sets").split(";"), MATCHED)],
    "task27_pairs.csv; set list of v8_0_changes.txt X3 (matched sets; the list is external)", ("C4",), "the list of matched sets comes from the WiFo and WiFo-2 papers (external, rows E4b and DAT-M); the row checks that the four sets are in it; the clause is 'they are also the four indoor sets and are matched' (new in 8.3)",
    origin="recomputed (new in 8.0; sentence changed in 8.3)")
external("E4b", "the four indoor sets", "D3, D8, D12, D15 are the indoor sets of WiFo Table 1", "v8_0_changes.txt section 2, X4: WiFo Table 1, scenario 'Indoor' for D3, D8, D12, D15 and no other set",
         "statement about another paper; the set names are checked in E4a", "new in 8.0 (X4); wording changed in 8.3")
# --- E5, E6
om, sm = both(MAT, VP, MODEL)
oo, so_ = both(OTH, VP, MODEL)
ROW("E5", "VP is better on the other three matched sets and on all 11 unmatched ones", "count", "better on 3 of the other 3 matched sets and 11 of 11 unmatched sets",
    [chk_counts("VP minus WiFo-2, step 1, the 7 matched sets", om, sm, (3, 0, 4), "a.step1.ar_vp_vs_wifo2.matched7"), chk_sets("matched sets where VP is better", labels(om, "better"), ["D4", "D7", "D16"]),
     chk_counts("VP minus WiFo-2, step 1, the 11 other sets", oo, so_, (11, 0, 0), "a.step1.ar_vp_vs_wifo2.other11"), chk_true("sets: 7 matched + 11 other = 18", len(MAT) == 7 and len(OTH) == 11)],
    "task27_pairs.csv (ar_vp - model, step1, u3b_s20_r50); matched list: v8_0_changes.txt X3", ("E5a", "E5b"))

# --- version 8.3: the lead of the classical predictors against the one-step NMSE of hold. SECOND computation (this script, scipy.stats.spearmanr); the first computation is section 8 of task41_numbers.py
from scipy.stats import spearmanr


def nmse1(group, s, m):
    """Pooled step-1 NMSE (dB) of method m in the unit of (group, set): own computation from the per-sample errors of the unit file (and of task39_arrays.npz for pad_ps)."""
    return float(10 * np.log10(ratios(UNIT_ROW[UNITS[(UNITS.group == group) & (UNITS.set == s)].unit.iloc[0]], m)[0].mean()))


def lead_frame(group, sets):
    """Per set: step-1 NMSE of hold; model minus VP; model minus the lowest of VP, PAD-N, AR-N (all dB, step 1, noisy input)."""
    rows = []
    for s in sets:
        c = [nmse1(group, s, m) for m in (VP, PAD, ARN)]
        mo = nmse1(group, s, MODEL)
        rows.append((s, nmse1(group, s, "hold"), mo - c[0], mo - min(c)))
    return pd.DataFrame(rows, columns=["set", "hold", "vp", "best"])


LF_W, LF_W2 = lead_frame(U3, W18), lead_frame(U3B, W18)
LF_MAT, LF_OTH = LF_W2[LF_W2.set.isin(MATCHED)], LF_W2[~LF_W2.set.isin(MATCHED)]


def rho_of(d, col):
    return float(spearmanr(d.hold.values, d[col].values).statistic)


RHO_VP, RHO_BEST = (rho_of(LF_W, "vp"), rho_of(LF_W2, "vp")), (rho_of(LF_W, "best"), rho_of(LF_W2, "best"))
RHO_SPLIT = (rho_of(LF_MAT, "vp"), rho_of(LF_OTH, "vp"))
unr = lambda x: f"{x:.10f}"
# agreement of the own hold NMSE with the stored pooled values of task27_distribution.csv (the first computation reads these)
hold_own = dict(zip(LF_W2.set, LF_W2.hold))
hold_dev = max(abs(hold_own[s_] - hold_p[s_]) for s_ in W18)
ROW("HOLD-DEF", "which we measure by the one-step NMSE of hold", "definition (not a number)", "how fast the channel changes is measured by the step-1 NMSE of the hold predictor on the same noisy history",
    [chk_true("hold is one of the methods of every unit file (per-sample step-1 errors e1.hold) and of the 18 sets of task27_distribution.csv", all("e1.hold" in UNIT_A[u.unit] for u in UNITS.itertuples()) and len(hold_p) == 18),
     chk_true("the pooled step-1 NMSE of hold computed here from the per-sample errors equals the stored pooled value on all 18 sets", hold_dev < 1.5e-4, f"largest deviation {hold_dev:.1e} dB"),
     chk_true("hold is the same in the u3 and u3b units of every set (same noisy input for both models)", max(abs(a - b) for a, b in zip(LF_W.hold, LF_W2.hold)) < 1e-9, f"largest difference {max(abs(a - b) for a, b in zip(LF_W.hold, LF_W2.hold)):.1e} dB")],
    "unit files (kaggle/task25_outputs.zip, e1.hold and pow1), task27_distribution.csv (hold, step1, u3_s20_r50 and u3b_s20_r50)", (), "a definition of the measure, not a result; 'hold' repeats the last noisy history sample (Section III)",
    origin="recomputed (new in 8.3)")
ROW("RHO-VP", "Over the 18 sets, the Spearman rank correlation between the hold NMSE and the amount by which VP is below the model is 0.70 for WiFo and 0.79 for WiFo-2", "rank correlation", "Spearman rank correlation of the hold NMSE with the amount by which VP is below the model: 0.70 (WiFo), 0.79 (WiFo-2), 18 sets each",
    [chk_true("WiFo: scipy.stats.spearmanr(hold NMSE, model minus VP), 18 sets", fmt(RHO_VP[0], 2) == "0.70" and len(LF_W) == 18, f"unrounded {unr(RHO_VP[0])}"),
     chk_true("WiFo-2: the same, 18 sets", fmt(RHO_VP[1], 2) == "0.79" and len(LF_W2) == 18, f"unrounded {unr(RHO_VP[1])}")],
    "per-sample errors of the unit files (hold, model, ar_vp; u3_s20_r50 and u3b_s20_r50), scipy.stats.spearmanr", ("N06", "N07"),
    "'the amount by which VP is below the model' = step-1 NMSE of the model minus that of VP, in dB, pooled over the test half; ties in the ranks: none computed by hand, scipy uses average ranks",
    origin="recomputed (new in 8.3)")
def rho_sub(d, drop):
    d = d[~d.set.isin(drop)]
    return float(spearmanr(d.hold.values, d.vp.values).statistic), len(d)


_ord = LF_W2.sort_values("hold")
LOW4_OWN, HIGH2_OWN = list(_ord.set.iloc[:4]), list(_ord.set.iloc[-2:])
R14 = (rho_sub(LF_W, LOW4_OWN), rho_sub(LF_W2, LOW4_OWN))
R12 = (rho_sub(LF_W, LOW4_OWN + HIGH2_OWN), rho_sub(LF_W2, LOW4_OWN + HIGH2_OWN))
_vp_lead2 = dict(zip(LF_W2.set, LF_W2.vp))
_o11 = both(A3B, VP, MODEL)[0]
_best_other = max((v_, s_) for s_, v_ in _vp_lead2.items() if s_ not in HIGH2_OWN)
ROW("RHO-ENDS", "but it rests on the two ends of the range: without the four slowest sets it is 0.42 and 0.57, and without these and the two fastest (D10, D13), where VP leads WiFo-2 by more than 11~dB, 0.24 and 0.33",
    "rank correlation without the ends + set names + bound",
    "Spearman rank correlation of the hold NMSE with the amount by which VP is below the model: without the four sets with the lowest hold NMSE (D3, D8, D12, D15) 0.42 (WiFo) and 0.57 (WiFo-2), 14 sets; without these and the two with the highest (D10, D13) 0.24 and 0.33, 12 sets; VP is below WiFo-2 by more than 11 dB on D10 and D13",
    [chk_sets("the four sets with the lowest hold NMSE (own pooled step-1 values, 18 sets)", LOW4_OWN, ["D3", "D8", "D12", "D15"]),
     chk_true("WiFo without these four: scipy.stats.spearmanr(hold NMSE, model minus VP), 14 sets", fmt(R14[0][0], 2) == "0.42" and R14[0][1] == 14, f"unrounded {unr(R14[0][0])}, n = {R14[0][1]}"),
     chk_true("WiFo-2 without these four: the same, 14 sets", fmt(R14[1][0], 2) == "0.57" and R14[1][1] == 14, f"unrounded {unr(R14[1][0])}, n = {R14[1][1]}"),
     chk_sets("the two sets with the highest hold NMSE (own pooled step-1 values, 18 sets)", HIGH2_OWN, ["D10", "D13"]),
     chk_true("WiFo without the four lowest and the two highest: the same, 12 sets", fmt(R12[0][0], 2) == "0.24" and R12[0][1] == 12, f"unrounded {unr(R12[0][0])}, n = {R12[0][1]}"),
     chk_true("WiFo-2 without the four lowest and the two highest: the same, 12 sets", fmt(R12[1][0], 2) == "0.33" and R12[1][1] == 12, f"unrounded {unr(R12[1][0])}, n = {R12[1][1]}"),
     chk_true("VP is below WiFo-2 by more than 11 dB on D10 and on D13 (step 1, pooled; model minus VP)", _vp_lead2["D10"] > 11 and _vp_lead2["D13"] > 11, f"D10 {_vp_lead2['D10']:.4f}; D13 {_vp_lead2['D13']:.4f} dB"),
     chk_sets("VP better than WiFo-2 by the bootstrap rule on D10 and D13 (own verdicts; both are among the 14 sets where VP is better)", [s_ for s_ in ("D10", "D13") if s_ in labels(_o11, "better")], ["D10", "D13"])],
    "per-sample errors of the unit files (hold, model, ar_vp; u3_s20_r50 and u3b_s20_r50), scipy.stats.spearmanr; task27_pairs.csv (ar_vp - model, step1, u3b_s20_r50) for the verdicts",
    ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"),
    "'the four slowest' and 'the two fastest' = the four lowest and the two highest hold NMSEs of the 18 sets (HOLD-DEF); the correlations are over 14 and 12 sets, no p-value or interval is given in the text; the sentence says what the 18-set correlation of row RHO-VP rests on",
    origin="recomputed (new in 8.4)")
_cmp = {m: both(A3B, m, MODEL)[0] for m in (VP, PAD, ARN)}
_unb = [s_ for s_ in W18 if all(_cmp[m][_cmp[m].label == s_].verdict.iloc[0] != "better" for m in _cmp)]


def rnd2(x, nd):
    s = fmt(x, nd)
    return ("-" + s) if x < 0 and float(s) != 0 else s


low4_sorted = LF_W2.sort_values("hold")
w4_hold = low4_sorted[low4_sorted.set.isin(W4)].hold
oth14 = low4_sorted[~low4_sorted.set.isin(W4)].hold
ROW("HOLD-LOW", "The four sets where WiFo-2 leads have the lowest hold NMSE ($-14.54$~dB or less)", "set names + bound", "D3, D8, D12, D15 have the four lowest hold NMSEs, all at -14.54 dB or less",
    [chk_sets("sets where none of VP, PAD-N, AR-N is better than WiFo-2 (row A5; own verdicts)", _unb, W4), chk_sets("the four lowest hold NMSEs (own pooled values, 18 sets)", list(low4_sorted.set.iloc[:4]), W4),
     chk_true("the largest hold NMSE of the four prints -14.54 dB and every other set is higher", rnd2(w4_hold.max(), 2) == "-14.54" and w4_hold.max() < oth14.min(), f"four: {w4_hold.min():.4f} to {w4_hold.max():.4f}; the other 14: {oth14.min():.4f} to {oth14.max():.4f} dB")],
    "per-sample errors of the unit files (hold, u3b_s20_r50); task27_pairs.csv for the sets of row A5", ("E4", "N10", "N11"), origin="recomputed (new in 8.3)")
oth11_min = LF_OTH.hold.min()
ROW("HOLD-12", "no unmatched set is below $-12.40$~dB", "bound", "the lowest hold NMSE of the 11 unmatched sets is -12.40 dB (D1)",
    [chk_true("lowest hold NMSE among the 11 unmatched sets prints -12.40 dB", rnd2(oth11_min, 2) == "-12.40", f"{oth11_min:.6f} dB on {LF_OTH.loc[LF_OTH.hold.idxmin(), 'set']}"),
     chk_true("the lowest unmatched set is not below -12.40 dB (unrounded)", oth11_min >= -12.40, f"{oth11_min:.6f} dB")],
    "per-sample errors of the unit files (hold, u3b_s20_r50)", ("N12",), "'below' is read on the unrounded value; the printed -12.40 is the rounded lowest value", origin="recomputed (new in 8.3)")
ROW("HOLD-SEP", "so slow change and a familiar configuration cannot be separated here", "interpretation (not a number)", "the four slowest sets are exactly the four sets of the matched list on which WiFo-2 leads; no unmatched set is as slow",
    [chk_true("the four sets with the lowest hold NMSE are all matched sets (X3) and the four sets where WiFo-2 leads", set(low4_sorted.set.iloc[:4]) <= set(MATCHED) and sorted(low4_sorted.set.iloc[:4]) == sorted(W4)),
     chk_true("no unmatched set has a hold NMSE as low as the highest of the four (-14.54 dB)", oth11_min > w4_hold.max(), f"lowest unmatched {oth11_min:.4f} dB; highest of the four {w4_hold.max():.4f} dB"),
     chk_true("the four are also the indoor sets (external, X4; row E4b)", True, "external; not checked in results/")],
    "per-sample errors of the unit files (hold), rows E4a, E4b, HOLD-LOW", note="an interpretation of the two checks above: on the four sets the two properties coincide; the part with 'indoor' is external",
    origin="recomputed (new in 8.3)")


def dif_between(ur_a, ur_b, m, stat):
    """Own bootstrap of m on unit ur_a minus m on unit ur_b (same test samples, two runs)."""
    si = 0 if stat == "step1" else 1
    ra, rb = ratios(ur_a, m)[si], ratios(ur_b, m)[si]
    n = len(ra)
    with np.errstate(all="ignore"):
        point = 10 * np.log10(ra.mean()) - 10 * np.log10(rb.mean())
        ends = []
        for idx in boot_idx(n):
            d = 10 * np.log10(ra[idx].mean(axis=1)) - 10 * np.log10(rb[idx].mean(axis=1))
            ends += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ends[0], ends[2]), max(ends[1], ends[3])
    return float(point), verdict_of(lo, hi)


rows_ = []
for s_ in W18:
    ua, ub = UNIT_ROW[UNITS[(UNITS.group == U3B) & (UNITS.set == s_)].unit.iloc[0]], UNIT_ROW[UNITS[(UNITS.group == U3) & (UNITS.set == s_)].unit.iloc[0]]
    p_, v_ = dif_between(ua, ub, MODEL, "overall")
    rows_.append((s_, s_, U3B, p_, v_))
w2w = pd.DataFrame(rows_, columns=["label", "set", "group", "diff", "verdict"])
sto_w2w = pairs[(pairs.group == "u3b_minus_u3_s20_r50") & (pairs.statistic == "overall") & (pairs.method_a == "model@u3b") & (pairs.method_b == "model@u3")].set_index("set")
w2w_same = all(sto_w2w.loc[r.set, "verdict"] == r.verdict and abs(sto_w2w.loc[r.set, "a_minus_b_db"] - r["diff"]) < 1.1e-4 for _, r in w2w.iterrows() for r in [r])
w2w_o = w2w[w2w.set.isin([s for s in W18 if s not in MATCHED])]
ROW("E6", "The same four sets are the only ones where WiFo-2 improves on WiFo over the full horizon; it is worse on 12, ten of them unmatched.", "count + set names",
    "WiFo-2 better than WiFo overall on D3, D8, D12, D15 only; worse on 12, ten of them unmatched",
    [chk_counts("WiFo-2 minus WiFo, overall, 18 sets", w2w, None, (4, 2, 12), "a.overall.wifo2_vs_wifo.18sets"), chk_sets("sets where WiFo-2 is better", labels(w2w, "better"), W4),
     chk_counts("the 11 unmatched sets", w2w_o, None, (0, 1, 10), "a.overall.wifo2_vs_wifo.other11"),
     chk_true("own bootstrap equals the stored verdicts and differences of group u3b_minus_u3_s20_r50 (18 sets)", w2w_same),
     chk_true("12 worse = 10 unmatched + 2 matched", sum(w2w_o.verdict == "worse") == 10 and sum(w2w[w2w.set.isin(MATCHED)].verdict == "worse") == 2)],
    "task27_pairs.csv (model@u3b - model@u3, overall, group u3b_minus_u3_s20_r50); per-sample errors of the u3 and u3b unit files", ("E6a", "E6b", "E6c"))
o, s = both(A3B, VP, MODEL, "overall")
ROW("E7", "Over the full horizon WiFo-2 is better than VP on 15 sets.", "count", "15 of 18 (VP worse)", [chk_counts("VP minus WiFo-2, overall, 18 sets", o, s, (2, 1, 15), "a.overall.ar_vp_vs_wifo2.18sets")],
    "task27_pairs.csv (ar_vp - model, overall, u3b_s20_r50) and per-sample errors", ("E7",))
# --- E8 to E12
o_w, s_w = both(A3, PAD, MODEL)
o_a, s_a = both(A3, ARN, MODEL)
ROW("E8", "PAD-N is better than WiFo on 15 sets and worse on two, and AR-N on 14 and two", "count", "PAD-N 15 better, 2 worse; AR-N 14 better, 2 worse (against WiFo)",
    [chk_counts("PAD-N (pad_ps) minus WiFo, step 1", o_w, s_w, (15, 1, 2), "a.step1.pad_ps_vs_wifo.18sets"), chk_counts("AR-N (ar_dds_nz) minus WiFo, step 1", o_a, s_a, (14, 2, 2), "a.step1.ar_dds_nz_vs_wifo.18sets")],
    "task39_nmse_diffs.csv (pad_ps - model, u3_s20_r50) and kaggle_task25_diffs.csv (ar_dds - model; ar_dds_nz is identical in 78/78 units); per-sample errors", ("E8", "E9"))
o_p2, s_p2 = both(A3B, PAD, MODEL)
o_a2, s_a2 = both(A3B, ARN, MODEL)
ROW("E10", "against WiFo-2, PAD-N is better on 14 and AR-N on 13, and both are worse on the same four sets as VP", "count + set names", "PAD-N 14 better, AR-N 13 better; both worse on D3, D8, D12, D15",
    [chk_counts("PAD-N minus WiFo-2, step 1", o_p2, s_p2, (14, 0, 4), "a.step1.pad_ps_vs_wifo2.18sets"), chk_sets("PAD-N worse on", labels(o_p2, "worse"), W4),
     chk_counts("AR-N minus WiFo-2, step 1", o_a2, s_a2, (13, 1, 4), "a.step1.ar_dds_nz_vs_wifo2.18sets"), chk_sets("AR-N worse on", labels(o_a2, "worse"), W4),
     chk_sets("VP worse on (E3)", labels(o3, "worse"), W4)],
    "task39_nmse_diffs.csv (pad_ps - model, u3b_s20_r50), kaggle_task25_diffs.csv (ar_dds - model, u3b_s20_r50); per-sample errors", ("E10a", "E10b", "E10c"))
o, s = both(A3B, PAD, VP)
ROW("E11", "PAD-N is also better than VP on 14 sets and worse on three", "count", "14 better, 3 worse", [chk_counts("PAD-N minus VP, step 1, 18 sets", o, s, (14, 1, 3), "a.step1.pad_ps_vs_ar_vp.18sets")],
    "task39_nmse_diffs.csv (pad_ps - ar_vp, u3b_s20_r50); per-sample errors", ("E11",))
o, s = both(A3B, PADN1, VP)
ROW("E12", "PAD is better than VP on six sets and worse on ten", "count", "6 better, 10 worse", [chk_counts("PAD with one setting (pad_n) minus VP, step 1, 18 sets", o, s, (6, 2, 10), "a.step1.pad_n_vs_ar_vp.18sets")],
    "task39_nmse_diffs.csv (pad_n - ar_vp, u3b_s20_r50); per-sample errors", ("E12",), "pad_n = one transform, order and threshold for the whole horizon, chosen on the selection half by the overall noisy error, as for AR-N")
# --- E13: order L_h/2 of the WiFo paper, hindsight best transform and threshold
gmin, gall, g38 = [], [], []
for (fam, s_, snr, rr), gdf in t39g.groupby(["family", "set", "snr_db", "ratio_percent"]):
    h = int(gdf.history.iloc[0])
    sub = gdf[gdf.order == h // 2]
    grp = (U3B if fam == "WiFo" else f"u1_s{int(snr)}_r{int(rr)}")
    vp_ = pooled(grp, s_, VP, "step1") if not (fam == "WiFo-2" and s_ in MEASURED_R) else pooled(grp, s_, VP, "step1")
    d_ = float(sub.test_step1_db.min()) - vp_
    gall.append(d_)
    if not (fam == "WiFo-2" and s_ in MEASURED_R):
        g38.append(d_)
ROW("E13", "with the order $L_h/2$ of \\cite{wifo} it is at least 5.64~dB behind VP on every set, whatever the transform and threshold", "bound (at least)", "at least 5.64 dB behind VP on every set",
    [chk_true("46 cells of the grid file (28 WiFo-2 cells with 2 measured sets on the released input, 18 WiFo cells)", len(gall) == 46, f"{len(gall)} cells"),
     chk_range("smallest gap over the 38 multi-antenna set-setting pairs, best transform and threshold at order L_h/2 minus VP, step 1", [min(g38)], None, "5.64", "5.64"),
     chk_range("smallest gap over all 46 cells", [min(gall)], None, "5.64", "5.64")],
    "task39_grid.csv (test_step1_db at order = history / 2, lowest over transform and threshold) minus the pooled step-1 NMSE of ar_vp (task27_distribution.csv / task41_pooled.csv)", ("E13",),
    "hindsight: the grid entry with the lowest test NMSE is taken for every cell, so the bound holds a fortiori for any choice made on the selection half")
# --- E14 to E16: per-step counts
def step_tab(file_df, group, method):
    t = file_df[(file_df.group == group) & (file_df.method == method)]
    return {(u, k): v for u, k, v in zip(t.unit, t.step, t.nmse_db)}


def lead_counts(m1, m2, group, src1, src2):
    t1, t2 = step_tab(src1, group, m1), step_tab(src2, group, m2)
    units = sorted({u for u, _ in t1})
    nst = max(k for _, k in t1)
    out = []
    for k in range(1, nst + 1):
        us = [u for u in units if (u, k) in t1]
        out.append((sum(t1[(u, k)] < t2[(u, k)] for u in us), len(us)))
    return out


def some_lower(group):
    """Per step: on how many sets one of ar_vp, pad_ps, ar_dds_nz has the lower NMSE than the model (point values; steps file of Task 25 and Task 39 steps file)."""
    tm, tv, ta, tp = step_tab(steps, group, MODEL), step_tab(steps, group, VP), step_tab(steps, group, ARN), step_tab(t39s, group, PAD)
    units = sorted({u for u, _ in tm})
    nst = max(k for _, k in tm)
    return [sum(min(tv[(u, k)], ta[(u, k)], tp[(u, k)]) < tm[(u, k)] for u in units if (u, k) in tm) for k in range(1, nst + 1)]


lw, lw2 = lead_counts(VP, MODEL, U3, steps, steps), lead_counts(VP, MODEL, U3B, steps, steps)
pw, pw2 = lead_counts(PAD, MODEL, U3, t39s, steps), lead_counts(PAD, MODEL, U3B, t39s, steps)
# the arrays give a second computation of the same step-1 count
ROW("E14", "VP has the lower NMSE than WiFo on 16, 8, 3 and 1 of the 18 sets at steps 1 to 4", "count", "16, 8, 3, 1 of 18 at steps 1 to 4",
    [chk_true("sets with the lower NMSE of VP, steps 1 to 4", [c for c, _ in lw[:4]] == [16, 8, 3, 1], str([c for c, _ in lw])),
     chk_true("of 18 sets at steps 1 to 8", all(n == 18 for _, n in lw[:8]) and [n for _, n in lw[8:]] == [9] * 4),
     chk_true("first computation equal", [c for c, _ in lw] == [int(x) for x in kvalue("a.steps.ar_vp_lower_than_wifo.18sets").split()], kvalue("a.steps.ar_vp_lower_than_wifo.18sets"))],
    "kaggle_task25_steps.csv (ar_vp and model, u3_s20_r50, nmse_db per unit and step)", ("E14",), "'lower NMSE' is the point value (no bootstrap), as in the version 7.3 text")
ROW("E15", "and than WiFo-2 on 14, 8, 5 and 3", "count", "14, 8, 5, 3 of 18 at steps 1 to 4",
    [chk_true("sets with the lower NMSE of VP than WiFo-2, steps 1 to 4", [c for c, _ in lw2[:4]] == [14, 8, 5, 3], str([c for c, _ in lw2])),
     chk_true("first computation equal", [c for c, _ in lw2] == [int(x) for x in kvalue("a.steps.ar_vp_lower_than_wifo2.18sets").split()], kvalue("a.steps.ar_vp_lower_than_wifo2.18sets"))],
    "kaggle_task25_steps.csv (ar_vp and model, u3b_s20_r50)", ("E15",))
ROW("E16", "PAD-N on 15, 11, 6 and 1, and on 14, 12, 7 and 4", "count", "PAD-N lower than WiFo on 15, 11, 6, 1 and than WiFo-2 on 14, 12, 7, 4 sets at steps 1 to 4",
    [chk_true("PAD-N (pad_ps) against WiFo, steps 1 to 4", [c for c, _ in pw[:4]] == [15, 11, 6, 1], str([c for c, _ in pw])), chk_true("PAD-N against WiFo-2, steps 1 to 4", [c for c, _ in pw2[:4]] == [14, 12, 7, 4], str([c for c, _ in pw2])),
     chk_true("first computation equal (all steps)", [c for c, _ in pw] == [int(x) for x in kvalue("a.steps.pad_ps_lower_than_wifo.18sets").split()] and [c for c, _ in pw2] == [int(x) for x in kvalue("a.steps.pad_ps_lower_than_wifo2.18sets").split()])],
    "task39_steps.csv (pad_ps, u3_s20_r50 and u3b_s20_r50) and kaggle_task25_steps.csv (model)", ("E16a", "E16b"), "the sentence continues the previous clause: 'PAD-N on 15, 11, 6 and 1' = sets on which PAD-N has the lower NMSE than WiFo")

# =============================================================================================== SECTION IV-B
def labs(d, v):
    return sorted(labels(d, v))


o1, s1 = both(B20, VP, MODEL)
ok_sets = lambda d, v, names: sorted({l.split("@")[0] for l in labels(d, v)}) == sorted(names) and all(sum(l.startswith(n + "@") for l in labels(d, v)) == 2 for n in names)
ROW("F1", "On the five multi-antenna sets at 20~dB, VP is better than WiFo-2 one step ahead on four at both horizons (RTC3, DEC3, QC17, QC19), by 1.85 to 5.54~dB, and worse on QC18", "count + set names + range",
    "five sets; VP better on RTC3, DEC3, QC17, QC19 at both horizons, by 1.85 to 5.54 dB; worse on QC18",
    [chk_true("five multi-antenna sets, 10 cases at 20 dB", len(set(B20.set)) == 5 and len(B20) == 10), chk_counts("VP minus WiFo-2, step 1, 10 cases at 20 dB", o1, s1, (8, 0, 2), "b.step1.ar_vp_vs_wifo2.20dB"),
     chk_true("better on RTC3, DEC3, QC17, QC19 at both horizons", ok_sets(o1, "better", ["RTC3", "DEC3", "QC17", "QC19"])), chk_true("worse on QC18 at both horizons", ok_sets(o1, "worse", ["QC18"])),
     chk_range("magnitudes of the 8 'better' differences", o1[o1.verdict == "better"]["diff"], None if s1 is None else s1[s1.verdict == "better"]["diff"], "1.85", "5.54")],
    "task27_pairs.csv (ar_vp - model, step1, u1_s20_r50 and u1_s20_r25, five multi-antenna sets) and per-sample errors of the 10 unit files", ("F1a", "F1b"))
o2, s2 = both(B20, PAD, MODEL)
# F2c: diverging sample of RTC3, L_h = 8, 20 dB
ur_r = UNIT_ROW[UNITS[(UNITS.group == "u1_s20_r50") & (UNITS.set == "SionnaRT15")].unit.iloc[0]]
e_pad = np.asarray(A39["WiFo-2|SionnaRT15|s20|r50|e1.pad_ps"], np.float64)
pw1 = UNIT_A[ur_r.unit]["pow1"]
share = float(e_pad.max() / e_pad.sum())
n_above = int((e_pad / pw1 > 1).sum())
_ur20, _ur10 = ur_r, UNIT_ROW[UNITS[(UNITS.group == "u1_s10_r50") & (UNITS.set == "SionnaRT15")].unit.iloc[0]]
_ov = {nd_: float(10 * np.log10(ratios(u_, PAD, "released")[1].mean())) for nd_, u_ in (("20", _ur20), ("10", _ur10))}
_pv = {nd_: float(pool41[(pool41.group == g_) & (pool41.set == "SionnaRT15") & (pool41.method == PAD) & (pool41.statistic == "overall")].pooled_db.iloc[0]) for nd_, g_ in (("20", "u1_s20_r50"), ("10", "u1_s10_r50"))}
_ov12 = {nd_: float(10 * np.log10(ratios(UNIT_ROW[UNITS[(UNITS.group == g_) & (UNITS.set == "SionnaRT15")].unit.iloc[0]], PAD, "released")[1].mean())) for nd_, g_ in (("20", "u1_s20_r25"), ("10", "u1_s10_r25"))}
ROW("F2", "PAD-N is better in nine of the 10 cases and tied in one (RTC3 with $L_h=8$, where one diverging sample of 1,500 dominates its error; over the horizon PAD-N diverges there)", "count + set names + design",
    "9 better, 1 tied (RTC3, L_h = 8); one sample of 1,500 dominates; over the horizon PAD-N diverges on RTC3 with L_h = 8",
    [chk_counts("PAD-N minus WiFo-2, step 1, 10 cases at 20 dB", o2, s2, (9, 1, 0), "b.step1.pad_ps_vs_wifo2.20dB"), chk_sets("tied case", labels(o2, "tied"), ["RTC3@20dB,h8"]),
     chk_true("test samples of the unit", META[ur_r.unit]["n_test"] == 1500 and len(e_pad) == 1500, f"n_test {META[ur_r.unit]['n_test']}, pad_ps array {len(e_pad)}"),
     chk_true("exactly one sample has an error above its channel power", n_above == 1 and int(np.argmax(e_pad)) == int(np.argmax(e_pad / pw1)), f"{n_above} sample(s); the largest error is that sample"),
     chk_true("the largest sample holds 0.96 of the summed step-1 error (a share above 0.9 = 'dominates')", f"{share:.2f}" == "0.96", f"share {share:.4f}"),
     chk_true("over the horizon (overall NMSE) PAD-N on RTC3 with L_h = 8 is above 0 dB, worse than predicting zero: 61.73 dB at 20 dB and 35.84 dB at 10 dB (own, from the arrays)", f"{_ov['20']:.2f}" == "61.73" and f"{_ov['10']:.2f}" == "35.84", f"own {_ov['20']:.4f} and {_ov['10']:.4f} dB"),
     chk_true("the same two values in results/task41_pooled.csv (pad_ps, overall, u1_s20_r50 and u1_s10_r50)", f"{_pv['20']:.2f}" == "61.73" and f"{_pv['10']:.2f}" == "35.84" and abs(_pv["20"] - _ov["20"]) < 1e-4 and abs(_pv["10"] - _ov["10"]) < 1e-4, f"stored {_pv['20']:.4f} and {_pv['10']:.4f} dB"),
     chk_true("with L_h = 12 the same predictor does not diverge on RTC3 (overall below 0 dB)", _ov12["20"] < 0 and _ov12["10"] < 0, f"{_ov12['20']:.2f} dB at 20 dB, {_ov12['10']:.2f} dB at 10 dB")],
    "task39_nmse_diffs.csv (pad_ps - model, u1_s20_r50 and u1_s20_r25); task39_arrays.npz (WiFo-2|SionnaRT15|s20|r50|e1.pad_ps) with the channel powers of the unit file u1_SionnaRT15_s20_r50; task39_arrays.npz (eo.pad_ps, u1_s20_r50 and u1_s10_r50) and task41_pooled.csv", ("F2a", "F2b", "F2c", "F2d", "F2e"),
    "'dominates' = the one sample holds more than 90% of the summed step-1 error of the 1,500 test samples (own reading of the word); 'diverges over the horizon' = the overall NMSE of PAD-N is above 0 dB (worse than predicting zero) on RTC3 with L_h = 8 at both noise levels (reviewer item R9 of Task 41)",
    origin="recomputed (new in 8.0; sentence extended in 8.1)")
# F3: classical predictors against WiFo-2 at 10 dB
cmp10 = {m: both(B10, m, MODEL) for m in (VP, PAD, ARN)}
beaten10 = sorted({l for m, (o, _) in cmp10.items() for l in labels(o, "better")})
unbeaten10 = sorted(set(B10.apply(lambda u: case(u.group, u.set), axis=1)) - set(beaten10))
ROW("F3", "At 10~dB a classical predictor beats WiFo-2 in only four of the 10 cases", "count", "4 of 10 cases beaten by VP, PAD-N or AR-N",
    [chk_true("cases where at least one of VP, PAD-N, AR-N is better than WiFo-2", len(beaten10) == 4, f"{beaten10}"),
     chk_true("the first computation lists the other six as 'not beaten'", keycheck("F3")[0], keycheck("F3")[1])],
    "task27_pairs.csv / kaggle_task25_diffs.csv / task39_nmse_diffs.csv (ar_vp, ar_dds, pad_ps - model, step1, u1_s10_r50, u1_s10_r25, five multi-antenna sets) and per-sample errors", ("F3",),
    "'beats' = verdict better by the bootstrap rule for at least one of the three predictors; the set names are in row F3b", origin="recomputed (new in 8.0; sentence changed in 8.3)")
ROW("F3b", "all on DEC3 and QC19", "set names", "the four cases are on DEC3 and QC19 (both horizons of each)",
    [chk_sets("sets of the cases beaten at 10 dB", {l.split('@')[0] for l in beaten10}, ["DEC3", "QC19"]), chk_true("both horizons of both sets: 4 cases", len(beaten10) == 4 and ok_sets(pd.DataFrame({"label": beaten10, "verdict": ["better"] * 4}), "better", ["DEC3", "QC19"])),
     chk_true("the first computation lists the other six cases as 'not beaten'", keycheck("F3b")[0], keycheck("F3b")[1])],
    "task27_pairs.csv / kaggle_task25_diffs.csv / task39_nmse_diffs.csv (step1, u1_s10_r50, u1_s10_r25) and per-sample errors", ("F3b",), origin="recomputed (new in 8.3; the set names were in row F3 up to 8.2)")
ROW("F4", "(PAD-N and AR-N in all four, VP in one of them)", "count", "at 10 dB PAD-N and AR-N are better than WiFo-2 in all four cases of row F3, VP in one of the four",
    [chk_counts("VP minus WiFo-2, step 1, 10 cases at 10 dB", *cmp10[VP], (1, 2, 7), "b.step1.ar_vp_vs_wifo2.10dB"), chk_counts("PAD-N minus WiFo-2, step 1, 10 cases at 10 dB", *cmp10[PAD], (4, 0, 6), "b.step1.pad_ps_vs_wifo2.10dB"),
     chk_counts("AR-N minus WiFo-2, step 1, 10 cases at 10 dB", *cmp10[ARN], (4, 2, 4), "b.step1.ar_dds_nz_vs_wifo2.10dB"),
     chk_true("PAD-N and AR-N are each better in exactly the four cases of row F3, and the one case of VP is one of the four", sorted(labels(cmp10[PAD][0], "better")) == sorted(beaten10) and sorted(labels(cmp10[ARN][0], "better")) == sorted(beaten10) and len(labels(cmp10[VP][0], "better")) == 1 and set(labels(cmp10[VP][0], "better")) <= set(beaten10), f"four cases {sorted(beaten10)}; PAD-N {sorted(labels(cmp10[PAD][0], 'better'))}; AR-N {sorted(labels(cmp10[ARN][0], 'better'))}; VP {sorted(labels(cmp10[VP][0], 'better'))}")],
    "task27_pairs.csv (ar_vp - model), task39_nmse_diffs.csv (pad_ps - model), kaggle_task25_diffs.csv (ar_dds - model), step1, u1_s10_r50 and u1_s10_r25, and per-sample errors", ("F4", "F5", "F6"),
    "'better' is the bootstrap verdict; the ties (two for VP, two for AR-N) and the cases where each predictor is worse are not given in the text; the wording 'in all four, VP in one of them' replaces 'in four each' of version 8.3", origin="recomputed (new in 8.0; rows F4, F5, F6 merged in 8.3; sentence changed in 8.4)")
# the hold NMSE of the five multi-antenna sets (own, per case) and VP's lead at 20 dB
HOLD5 = {(u.group, u.set): nmse1(u.group, u.set, "hold") for u in BALL.itertuples()}
LEAD5 = {(u.group, u.set): nmse1(u.group, u.set, MODEL) - nmse1(u.group, u.set, VP) for u in B20.itertuples()}
hi_sets = {}
for nd_, grp_ in (("20", B20), ("10", B10)):
    per = {}
    for u in grp_.itertuples():
        per.setdefault(PAPER[u.set], []).append(HOLD5[(u.group, u.set)])
    order_ = sorted(per, key=lambda k: min(per[k]))
    hi_sets[nd_] = (order_, per)
hi20, hi10 = sorted(hi_sets["20"][0][-2:]), sorted(hi_sets["10"][0][-2:])
sep_ok = {nd_: min(min(per_[k]) for k in hi_sets[nd_][0][-2:]) > max(max(per_[k]) for k in hi_sets[nd_][0][:-2]) for nd_, per_ in ((n_, hi_sets[n_][1]) for n_ in ("20", "10"))}
ROW("F-HI1", "These are the two sets with the highest hold NMSE", "set names", "DEC3 and QC19 have the highest hold NMSE of the five multi-antenna sets, at 20 and at 10 dB, at both horizons",
    [chk_sets("two highest hold NMSE at 20 dB (own, per set over both horizons)", hi20, ["DEC3", "QC19"]), chk_sets("two highest hold NMSE at 10 dB", hi10, ["DEC3", "QC19"]),
     chk_true("each of the two sets is above each of the other three at both horizons and both noise levels", sep_ok["20"] and sep_ok["10"], f"20 dB: {', '.join(f'{k} {min(v):.2f} to {max(v):.2f}' for k, v in hi_sets['20'][1].items())}; 10 dB: {', '.join(f'{k} {min(v):.2f} to {max(v):.2f}' for k, v in hi_sets['10'][1].items())}")],
    "per-sample errors of the unit files (hold, step1; u1_s20_r50, u1_s20_r25, u1_s10_r50, u1_s10_r25)", ("N15", "N16"), "the five sets are those of Section IV-B; 'highest' = highest step-1 NMSE of hold, which at both noise levels separates the two sets from the other three at both horizons",
    origin="recomputed (new in 8.3)")
fast_ = [v for (g_, s_), v in LEAD5.items() if PAPER[s_] in ("DEC3", "QC19")]
rest_ = [v for (g_, s_), v in LEAD5.items() if PAPER[s_] not in ("DEC3", "QC19")]
ROW("F-HI2", "and at 20~dB VP leads most on them, by 3.93 to 5.54~dB", "range + comparison", "VP is below WiFo-2 by 3.93 to 5.54 dB on DEC3 and QC19 at 20 dB (4 cases), more than on any of the other 6 cases",
    [chk_range("model minus VP, step 1 NMSE (dB), the 4 cases of DEC3 and QC19 at 20 dB (own, pooled)", fast_, None, "3.93", "5.54"),
     chk_true("all four are above the six other cases at 20 dB", min(fast_) > max(rest_), f"the other six: {min(rest_):.2f} to {max(rest_):.2f} dB (below 0: VP higher than WiFo-2)"),
     chk_true("the 'leads most' set: the four largest of the ten leads belong to DEC3 and QC19", sorted(LEAD5, key=LEAD5.get)[-4:] and {PAPER[s_] for (g_, s_) in sorted(LEAD5, key=LEAD5.get)[-4:]} == {"DEC3", "QC19"})],
    "per-sample errors of the unit files (model, ar_vp; u1_s20_r50 and u1_s20_r25, DEC3 = O1drone, QC19 = D19)", ("N17",), "'leads' here = the point difference of the pooled step-1 NMSE (not the bootstrap verdict); the verdicts on these four cases are 'better' (row F1)", origin="recomputed (new in 8.3)")
ROW("F-HI3", "RTC3 does not fit this order: its hold NMSE is the lowest of the five sets, yet VP is better there at 20~dB", "set names + count", "RTC3 has the lowest hold NMSE of the five sets and VP is better than WiFo-2 on RTC3 at 20 dB, both horizons",
    [chk_true("RTC3 has the lowest hold NMSE of the five sets at 20 dB and at 10 dB (both horizons)", hi_sets["20"][0][0] == "RTC3" and hi_sets["10"][0][0] == "RTC3" and all(max(hi_sets[n_][1]["RTC3"]) < min(v for k, vv in hi_sets[n_][1].items() if k != "RTC3" for v in vv) for n_ in ("20", "10")), f"order at 20 dB (lowest first): {hi_sets['20'][0]}"),
     chk_true("VP better than WiFo-2 on RTC3 at 20 dB with L_h = 8 and with L_h = 12 (own verdicts)", {"RTC3@20dB,h8", "RTC3@20dB,h4"} <= set(labels(o1, "better")), f"better: {sorted(labels(o1, 'better'))}"),
     chk_true("first computation equal", keycheck("N18", "N19", "N20")[0], keycheck("N18", "N19", "N20")[1])],
    "per-sample errors of the unit files (hold; model, ar_vp), task27_pairs.csv (ar_vp - model, step1, u1_s20_r50 and u1_s20_r25)", (), "'does not fit this order' = RTC3 has the lowest hold NMSE of the five sets, but VP is still better than WiFo-2 there at 20 dB (verdicts of row F1)", origin="recomputed (new in 8.3)")
ov_v, ov_p = both(BALL, VP, MODEL, "overall"), both(BALL, PAD, MODEL, "overall")
ROW("F7", "Over the full horizon WiFo-2 is better than VP in 15 of the 20 cases and than PAD-N in 16.", "count", "WiFo-2 better than VP in 15 of 20 and than PAD-N in 16",
    [chk_counts("VP minus WiFo-2, overall, 20 cases", *ov_v, (3, 2, 15), "b.overall.ar_vp_vs_wifo2.20cases"), chk_counts("PAD-N minus WiFo-2, overall, 20 cases", *ov_p, (4, 0, 16), "b.overall.pad_ps_vs_wifo2.20cases")],
    "task27_pairs.csv (ar_vp - model, overall) and task39_nmse_diffs.csv (pad_ps - model, overall), u1_s20_r50, u1_s20_r25, u1_s10_r50, u1_s10_r25, five multi-antenna sets; per-sample errors", ("F7a", "F7b"))
# measured sets, averaged copies
mm = {m: both(MEAS, m, MODEL, "step1", "averaged") for m in (VP, PAD, ARN)}
m_ok = {m: all(v == "worse" for v in mm[m][0].verdict) for m in mm}
ROW("F8", "On the two measured sets WiFo-2 leads VP, PAD-N and AR-N one step ahead in all eight cases, by 0.36 to 3.52~dB", "count + range",
    "WiFo-2 better than VP, PAD-N, AR-N in 8 of 8 cases; by 0.36 to 3.52 dB (the 24 differences)",
    [chk_true("two measured sets, 8 cases", len(set(MEAS.set)) == 2 and len(MEAS) == 8)]
    + [chk_counts(f"{lab} minus WiFo-2, step 1, copies averaged", *mm[m], (0, 0, 8)) for lab, m in (("VP", VP), ("PAD-N", PAD), ("AR-N", ARN))]
    + [chk_range("magnitudes of the 24 differences (VP, PAD-N, AR-N minus WiFo-2, 8 cases each)", [v for m in mm for v in mm[m][0]["diff"]], None if any(mm[m][1] is None for m in mm) else [v for m in mm for v in mm[m][1]["diff"]], "0.36", "3.52")]
    + [chk_true("first computation: none of VP, PAD-N, AR-N better than WiFo-2 in any of the 8 cases", keycheck("F8d")[0], keycheck("F8d")[1])],
    "task36_diffs.csv (input averaged: ar_vp, ar_dds_nz - model) and task40_diffs.csv (pad_ps - model), step1, 8 cases; per-sample errors of task36_arrays.npz and task40_arrays.npz", ("F8a", "F8b"),
    "all eight WiFo-2 numbers of this section are with the four noisy copies averaged before every predictor (WiFo-2 included)")
tk, tk_s = both(MEAS, "vp_tk", MODEL, "step1", "averaged")
tkm = {r.label: (r.verdict, r["diff"]) for _, r in tk.iterrows()}
ROW("F9", "it ties WiFo-2 on RMC8 at 20~dB with $L_h=8$, is better there with $L_h=12$, by 0.23~dB, and is worse in the other six cases", "count + range",
    "tied on RMC8 at 20 dB, L_h = 8; better with L_h = 12 by 0.23 dB; worse in the other six",
    [chk_counts("VP with truncation (vp_tk) minus WiFo-2, step 1, copies averaged", tk, tk_s, (1, 1, 6), None), chk_true("RMC8@20dB,h8 tied", tkm["RMC8@20dB,h8"][0] == "tied"),
     chk_true("RMC8@20dB,h4 (L_h = 12) better", tkm["RMC8@20dB,h4"][0] == "better"), chk_range("the better difference", [tkm["RMC8@20dB,h4"][1]], None if tk_s is None else [tk_s[tk_s.label == "RMC8@20dB,h4"]["diff"].iloc[0]], "0.23", "0.23"),
     chk_true("the other six are worse", sum(tk.verdict == "worse") == 6)],
    "task40_diffs.csv (vp_tk - model, step1, averaged) and per-sample errors of task40_arrays.npz and task36_arrays.npz", ("F9a", "F9b"),
    "the rank of the truncation (number of singular values kept) is chosen on the selection half (Task 40 / Task 38); 'is better there with L_h=12' = RMC8 at 20 dB with 12 history samples")
d78 = pd.DataFrame({"unit": UNITS.unit})
vt_own, vt_sto, vv_own, vv_sto = [], [], [], []
for u in UNITS.itertuples():
    vt_own.append(dif(u, "vp_tk", MODEL, "step1")[3])
    vv_own.append(dif(u, VP, MODEL, "step1")[3])
    r1 = t38d[(t38d.unit == u.unit) & (t38d.statistic == "step1") & (t38d.method_a == "vp_tk") & (t38d.method_b == "model")]
    r2 = pairs[(pairs.unit == u.unit) & (pairs.statistic == "step1") & (pairs.method_a == VP) & (pairs.method_b == "model")]
    vt_sto.append(r1.verdict.iloc[0])
    vv_sto.append(r2.verdict.iloc[0])
nd_own = sum(a != b for a, b in zip(vt_own, vv_own))
nd_sto = sum(a != b for a, b in zip(vt_sto, vv_sto))
meas_mask = [u.set in MEASURED_R for u in UNITS.itertuples()]
nd_sto_70 = sum(a != b for a, b, m_ in zip(vt_sto, vv_sto, meas_mask) if not m_)
ROW("F10", "On the other 23 sets this truncation alters no one-step verdict against a model.", "count", "0 verdicts differ on the 23 other sets",
    [chk_true("units (cells) in the files: 78, of them 12 of the two measured sets (8 with WiFo-2, 4 with WiFo)", len(UNITS) == 78 and sum(meas_mask) == 12, f"{len(UNITS)} units, {sum(meas_mask)} of the measured sets"),
     chk_true("stored: verdict of vp_tk - model equals that of ar_vp - model in all 78 units (released inputs)", nd_sto == 0, f"{nd_sto} of 78 differ (excluding the measured sets: {nd_sto_70} of 70)"),
     chk_true("own bootstrap: the same in all 78 units", nd_own == 0, f"{nd_own} of 78 differ"), chk_true("own verdicts equal the stored ones", vt_own == vt_sto and vv_own == vv_sto),
     chk_true("the 23 other sets = 25 sets (18 WiFo sets + 7 WiFo-2 sets) minus the two measured sets", len(set(UNITS[UNITS.group.isin([U3, U3B])].set)) + len(set(UNITS[UNITS.group.isin(U1)].set)) == 25 and len(set(UNITS[UNITS.group.isin(U1)].set) - set(MEASURED_R)) == 5)],
    "task38_nmse_diffs.csv (vp_tk - model) and task27_pairs.csv (ar_vp - model), step1, all 78 units; per-sample errors of task38_arrays.npz and the unit files", ("F10",),
    "the check covers the released inputs of all 78 units, which includes the two measured sets (8 cases): a stronger statement than the 23 sets of the text")
# F11a: released input. The text value 0.98 is that of the Kaggle run of Task 25 (the main run); the CPU run of Task 36 (named in the prompt) gives 0.97
ch = []
for u in MEAS.itertuples():
    a_, r_ = A36[u.unit + "|averaged|e1.model"], A36[u.unit + "|released|e1.model"]
    pa, pr = A36[u.unit + "|averaged|pow1"], A36[u.unit + "|released|pow1"]
    ch.append(10 * np.log10((a_ / pa).mean()) - 10 * np.log10((r_ / pr).mean()))
t36s = t36n[t36n.method == "model"].set_index(["unit", "input"]).step1_db
ch_sto = [float(t36s[(u.unit, "averaged")] - t36s[(u.unit, "released")]) for u in MEAS.itertuples()]
rk, rk_s = both(MEAS, VP, MODEL, "step1")          # released input of the Kaggle run of Task 25 (unit files, task27_pairs.csv)
rl, rl_s = both(MEAS, VP, MODEL, "step1", "rel36")  # released input of the CPU run of Task 36 (task36_arrays.npz, task36_diffs.csv)
_ok_c, _tx_c = chk_range("CPU run of Task 36 (task36_diffs.csv, input released; task36_arrays.npz): magnitudes of the 8 differences", rl["diff"], None if rl_s is None else rl_s["diff"], "0.97", "5.10")
_kag = [abs(float(v)) for v in rk["diff"]]
ROW("F11a", "Without the averaging WiFo-2 leads VP by 0.97 to 5.10~dB", "count + range", "WiFo-2 better than VP in 8 of 8 cases by 0.97 to 5.10 dB on the released input (CPU run of Task 36)",
    [chk_counts("VP minus WiFo-2, step 1, released input, CPU run of Task 36", rl, rl_s, (0, 0, 8), None), (_ok_c, _tx_c)],
    "task36_diffs.csv (input released, ar_vp - model, step1) and task36_arrays.npz (Task 36 run); task36_nmse.csv", ("F11a", "F11c"),
    f"both numbers of the sentence now come from the same run, the CPU run of Task 36 (smallest difference {min(_kag if False else [abs(float(v)) for v in rl['diff']]):.4f} dB prints 0.97). Information only: the Kaggle run of Task 25 (task27_pairs.csv, unit files) gives {min(_kag):.4f} to {max(_kag):.4f} dB, which prints 0.98 to 5.10; "
    "that run is the source of the 0.98 of version 8.0, which mixed the two runs (the first computation had taken the smallest value from the Kaggle unit files, the second from Task 36). Same verdicts in both runs: 0 better, 0 tied, 8 worse",
    origin="recomputed (new in 8.0; value changed in 8.1)")
ROW("F11b", "its own error differs by at most 0.13~dB", "bound", "WiFo-2's own step-1 NMSE differs by at most 0.13 dB between the released and the averaged input",
    [chk_bound("largest change of the pooled step-1 NMSE of WiFo-2, averaged minus released input (own, from the arrays, 8 cases)", ch, ch_sto, "0.13"),
     chk_true("both inputs are from the same CPU run (task36_nmse.csv)", max(abs(np.array(ch) - np.array(ch_sto))) < 1e-4, f"largest difference between the two computations {max(abs(np.array(ch) - np.array(ch_sto))):.1e} dB")],
    "task36_nmse.csv (model, step1_db; inputs released and averaged) and task36_arrays.npz", ("F11b",), "'which suggests that it already pools the copies' is an interpretation of the difference, not a claim that a file can confirm (reviewer item R10 of Task 41: 'suggests' replaces 'as if')")


# =============================================================================================== SECTION IV-C
CTRL16 = S(U1, OTHER4)
RTC = S(U1, ["SionnaRT15"])
if len(CTRL16) != 16 or len(RTC) != 4:
    stop("unit groups of Section IV-C have unexpected sizes")
g1 = both(BALL, BLEND, MODEL)
g1o = both(BALL, BLEND, MODEL, "overall")
ROW("G1", "Blend-N is better than WiFo-2 over the full horizon in all 20 cases and one step ahead in 18, by up to 7.84~dB, with two ties (RTC3 at $L_f=4$", "count + bound + set names",
    "better over the full horizon in 20 of 20; one step ahead in 18; by up to 7.84 dB; two ties, RTC3 with L_f = 4",
    [chk_counts("Blend-N minus WiFo-2, overall, 20 cases", *g1o, (20, 0, 0), "c.overall.blend_vs_wifo2.20cases"), chk_counts("Blend-N minus WiFo-2, step 1, 20 cases", *g1, (18, 2, 0), "c.step1.blend_vs_wifo2.20cases"),
     chk_sets("tied cases", labels(g1[0], "tied"), ["RTC3@20dB,h4", "RTC3@10dB,h4"]), chk_bound("largest gain over the 20 cases (magnitudes)", g1[0]["diff"], None if g1[1] is None else g1[1]["diff"], "7.84"),
     chk_true("h4 = L_f of 4 (history 12) for the two tied cases", True, "case label h4 = group suffix r25 = (L_h, L_f) = (12, 4)")],
    "kaggle_task25_diffs.csv (blend_dds_nz_fit - model, step1 and overall, u1 groups, five multi-antenna sets) and per-sample errors", ("G1a", "G1b", "G1c", "G1d"))
gc = both(CTRL16, CTRL, MODEL)
gb = both(CTRL16, BLEND, CTRL)
ROW("G2", "On DEC3 and QC17--QC19, Ctrl gains at most 0.54~dB on WiFo-2, and Blend-N is better than Ctrl in all 16 cases, by 0.56 to 7.82~dB", "count + bound + range",
    "Ctrl gains at most 0.54 dB; Blend-N better than Ctrl in 16 of 16 cases, by 0.56 to 7.82 dB",
    [chk_true("16 cases = DEC3, QC17, QC18, QC19 x four settings", len(CTRL16) == 16 and sorted({PAPER[s] for s in CTRL16.set}) == ["DEC3", "QC17", "QC18", "QC19"]),
     chk_bound("largest gain of Ctrl on WiFo-2 (Ctrl minus WiFo-2, step 1, magnitudes; all 16 differences are negative: %s)" % bool((gc[0]["diff"] < 0).all()), [max(-x for x in gc[0]["diff"])], None if gc[1] is None else [max(-x for x in gc[1]["diff"])], "0.54"),
     chk_counts("Blend-N minus Ctrl, step 1, 16 cases", *gb, (16, 0, 0), "c.step1.blend_vs_ctrl.DEC3_QC17_QC18_QC19"), chk_range("magnitudes of the 16 differences", gb[0]["diff"], None if gb[1] is None else gb[1]["diff"], "0.56", "7.82")],
    "kaggle_task25_diffs.csv (blend_holddd_nz_fit - model; blend_dds_nz_fit - blend_holddd_nz_fit; step1; u1 groups) and per-sample errors", ("G2a", "G2b", "G2c"))
gcr, ggr, gbr = both(RTC, CTRL, MODEL), both(RTC, GAIN, MODEL), both(RTC, BLEND, CTRL)
ROW("G3", "On RTC3, Ctrl gains 1.41 to 3.22~dB and Gain alone 2.04 to 2.30~dB, and Blend-N is tied with Ctrl in all four cases", "range + count",
    "Ctrl gains 1.41 to 3.22 dB; Gain alone 2.04 to 2.30 dB; Blend-N tied with Ctrl in 4 of 4 cases",
    [chk_range("Ctrl minus WiFo-2, step 1, RTC3 (4 cases): magnitudes", gcr[0]["diff"], None if gcr[1] is None else gcr[1]["diff"], "1.41", "3.22"),
     chk_range("Gain (model_gain_fit) minus WiFo-2, step 1, RTC3: magnitudes", ggr[0]["diff"], None if ggr[1] is None else ggr[1]["diff"], "2.04", "2.30"),
     chk_counts("Blend-N minus Ctrl, step 1, RTC3 (4 cases)", *gbr, (0, 4, 0), "c.step1.blend_vs_ctrl.RTC3")],
    "kaggle_task25_diffs.csv (blend_holddd_nz_fit - model, model_gain_fit - model, blend_dds_nz_fit - blend_holddd_nz_fit; step1; u1 groups, RTC3) and per-sample errors", ("G3a", "G3b", "G3c"))
# G4: measured sets, copies averaged
mb_, mc_, mg_ = both(MEAS, BLEND, MODEL, "step1", "averaged"), both(MEAS, CTRL, MODEL, "step1", "averaged"), both(MEAS, BLEND, MODEL, "overall", "averaged")
mc_o = both(MEAS, CTRL, MODEL, "overall", "averaged")
sh1 = 100 * mc_[0]["diff"].values / mb_[0]["diff"].values
sh2 = 100 * mc_o[0]["diff"].values / mg_[0]["diff"].values
sh1s = None if (mb_[1] is None or mc_[1] is None) else 100 * mc_[1]["diff"].values / mb_[1]["diff"].values
sh2s = None if (mg_[1] is None or mc_o[1] is None) else 100 * mc_o[1]["diff"].values / mg_[1]["diff"].values
ROW("G4", "On the measured sets Blend-N gains at most 0.52~dB one step ahead, and in each case Ctrl gives 43 to 97\\% of its gain.", "bound + range",
    "Blend-N gains at most 0.52 dB (8 cases); the gain of Ctrl is 43 to 97% of that of Blend-N",
    [chk_bound("Blend-N minus WiFo-2, step 1, 8 cases, copies averaged: largest magnitude", mb_[0]["diff"], None if mb_[1] is None else mb_[1]["diff"], "0.52"),
     chk_true("all 16 differences (Blend-N and Ctrl minus WiFo-2) are negative (gains)", bool((mb_[0]["diff"] < 0).all() and (mc_[0]["diff"] < 0).all())),
     chk_range("Ctrl gain / Blend-N gain, step 1, per case, in percent", sh1, sh1s, "43", "97")],
    "task36_diffs.csv (input averaged: blend_dds_nz_fit, blend_holddd_nz_fit - model; step1) and per-sample errors of task36_arrays.npz", ("G4a", "G4c"),
    "share = gain of Ctrl divided by gain of Blend-N, both as point differences in dB of the pooled NMSE, per case; rounded half up to whole percent; the ranges 'by 0.18 to 0.52 dB' and 'Ctrl 0.11 to 0.40 dB' and the full-horizon share of version 8.2 are gone",
    origin="recomputed (new in 8.0; ranges removed in 8.3)")
# G5, G6
g5 = {}
for tag, units, lab in (("wifo", A3, "WiFo"), ("wifo2", A3B, "WiFo-2")):
    for stat in ("step1", "overall"):
        g5[(tag, stat, "model")] = both(units, BLEND, MODEL, stat)
        g5[(tag, stat, "ctrl")] = both(units, BLEND, CTRL, stat)
_g5items = [chk_counts(f"Blend-N minus {('WiFo' if tag == 'wifo' else 'WiFo-2') if what == 'model' else 'Ctrl'}, {stat}, 18 sets (with {'WiFo' if tag == 'wifo' else 'WiFo-2'})", *g5[(tag, stat, what)], (18, 0, 0), f"c.{stat}.blend_vs_{what}.with_{tag}.18sets")
            for tag in ("wifo", "wifo2") for stat in ("step1", "overall") for what in ("model", "ctrl")]
ROW("G5", "On the 18 WiFo sets Blend-N is better than the model and than Ctrl on every set, one step ahead and overall, for both models.", "count", "18 of 18 for each of the 8 comparisons",
    _g5items, "kaggle_task25_diffs.csv (blend_dds_nz_fit - model, blend_dds_nz_fit - blend_holddd_nz_fit; step1 and overall; u3_s20_r50 and u3b_s20_r50) and per-sample errors",
    ("G5a", "G5b", "G5c", "G5d", "G5e", "G5f", "G5g", "G5h"))
c6 = {(tag, w): both(units, m_, MODEL) for tag, units in (("wifo", A3), ("wifo2", A3B)) for w, m_ in (("blend", BLEND), ("ctrl", CTRL))}
ROW("G6", "At step~1 it gains 1.75 to 6.17~dB on WiFo and 1.06 to 14.06~dB on WiFo-2, where Ctrl gains at most 2.29 and 1.11~dB.", "range + bound",
    "Blend-N gains 1.75 to 6.17 dB on WiFo and 1.06 to 14.06 dB on WiFo-2; Ctrl at most 2.29 and 1.11 dB",
    [chk_range("Blend-N minus WiFo, step 1, 18 sets: magnitudes", c6[("wifo", "blend")][0]["diff"], None if c6[("wifo", "blend")][1] is None else c6[("wifo", "blend")][1]["diff"], "1.75", "6.17"),
     chk_range("Blend-N minus WiFo-2, step 1, 18 sets: magnitudes", c6[("wifo2", "blend")][0]["diff"], None if c6[("wifo2", "blend")][1] is None else c6[("wifo2", "blend")][1]["diff"], "1.06", "14.06"),
     chk_bound("largest gain of Ctrl on WiFo", [max(-x for x in c6[("wifo", "ctrl")][0]["diff"])], None if c6[("wifo", "ctrl")][1] is None else [max(-x for x in c6[("wifo", "ctrl")][1]["diff"])], "2.29"),
     chk_bound("largest gain of Ctrl on WiFo-2", [max(-x for x in c6[("wifo2", "ctrl")][0]["diff"])], None if c6[("wifo2", "ctrl")][1] is None else [max(-x for x in c6[("wifo2", "ctrl")][1]["diff"])], "1.11")],
    "kaggle_task25_diffs.csv (blend_dds_nz_fit - model, blend_holddd_nz_fit - model; step1; u3_s20_r50, u3b_s20_r50) and per-sample errors", ("G6a", "G6b", "G6c", "G6d"))
g7 = both(BALL, "blend_dds_nz16", MODEL)
ROW("G7", "chosen on only 16 noisy samples, Blend-N is still better than WiFo-2 one step ahead in 18 of the 20 cases", "count + design", "better in 18 of 20 cases (the other two tied); weights and orders from 16 noisy samples",
    [chk_counts("Blend-N chosen on 16 samples (blend_dds_nz16) minus WiFo-2, step 1, 20 cases", *g7, (18, 2, 0), "c.step1.blend16_vs_wifo2.20cases"),
     chk_true("the 16-sample variant exists in the unit files and in the choice table (noisy16_q, noisy16_order)", all("e1.blend_dds_nz16" in a for a in [UNIT_A[u] for u in BALL.unit]) and {"noisy16_q", "noisy16_order"} <= set(rd("kaggle_task25_nz_choices.csv").columns))],
    "kaggle_task25_diffs.csv (blend_dds_nz16 - model, step1, u1 groups, five multi-antenna sets) and per-sample errors; kaggle_task25_nz_choices.csv", ("G7",), "'$p$, $q$ and the weights' = the AR-N order p, the quantile q and the blend weights w_k, all fitted on the first 16 noisy samples of the selection half")
g8v, g8p = both(A3B, BLEND, VP), both(A3B, BLEND, PAD)
ROW("G8", "with WiFo-2, VP alone is better on D7 and D16, and PAD-N alone on D2, D7, D16 and D17", "set names", "Blend-N is worse than VP on D7, D16 and worse than PAD-N on D2, D7, D16, D17 (WiFo-2, step 1)",
    [chk_sets("sets where Blend-N is worse than VP (VP alone better)", labels(g8v[0], "worse"), ["D7", "D16"]), chk_counts("Blend-N minus VP, step 1, 18 sets", *g8v, None, "c.step1.blend_vs_ar_vp.with_wifo2.18sets"),
     chk_sets("sets where Blend-N is worse than PAD-N", labels(g8p[0], "worse"), ["D2", "D7", "D16", "D17"]), chk_counts("Blend-N minus PAD-N, step 1, 18 sets", *g8p, None, "c.step1.blend_vs_pad_ps.with_wifo2.18sets")],
    "per-sample errors of the u3b unit files and of task39_arrays.npz (pad_ps); stored: none (the pair is not in a stored file)", ("G8a", "G8b"), "'alone' = the single predictor without the model; 'better' = the bootstrap verdict of Blend-N minus the predictor is 'worse'")

# =============================================================================================== SECTION IV-D
UMAX = {(g_, s_): int(x.users.max()) for (g_, s_), x in rate.groupby(["group", "set"])}
RATE_SRC = {"ar_dds": rate, "model": rate, "blend_dds_nz_fit": rate, "blend_holddd_nz_fit": rate, "ar_vp": vrate, "pad_ps": t39r, "pad_n": t39r}


def RL(unit_row, method, step="step1", gamma=10):
    """Raw rate loss (bit/s/Hz per user) at the largest user count of the cell, from the three rate tables."""
    df = RATE_SRC[method]
    r = df[(df.unit == unit_row.unit) & (df.users == UMAX[(unit_row.group, unit_row.set)]) & (df.gamma_db == gamma) & (df.method == method)]
    if len(r) != 1:
        stop(f"rate loss {unit_row.unit} {method}: {len(r)} rows")
    return float(r.rate_loss_step1.iloc[0]) if step == "step1" else float(r.rate_loss_horizon_average.iloc[0])


def RDQ(df, a, b, units, gamma=10, stat="step1"):
    """Stored rate-pair rows at the largest user count of each unit (label, diff, verdict); second source: difference of the raw rate losses of the two methods."""
    rows, raw = [], []
    for u in units.itertuples():
        r = df[(df.unit == u.unit) & (df.users == UMAX[(u.group, u.set)]) & (df.gamma_db == gamma) & (df.statistic == stat) & (df.method_a == a) & (df.method_b == b)]
        if len(r) != 1:
            stop(f"rate pair {u.unit} {a} {b}: {len(r)} rows")
        rows.append((case(u.group, u.set), u.set, u.group, float(r.a_minus_b.iloc[0]), r.verdict.iloc[0]))
        raw.append(RL(u, a, stat) - RL(u, b, stat))
    d = pd.DataFrame(rows, columns=["label", "set", "group", "diff", "verdict"])
    d.attrs["src"] = f"stored rate pairs {a} - {b}, {stat}, gamma {gamma} dB, largest user count, {len(d)} units"
    d.attrs["raw"] = raw
    return d


def chk_rate(label, d, want=None, key=None, key_src="N41"):
    """Counts of the stored verdicts, plus the check that the stored point difference equals the difference of the raw rate losses of the two tables."""
    raw = np.array(d.attrs["raw"])
    close = float(np.max(np.abs(raw - d["diff"].values)))
    ok, txt = chk_counts(label, d, None, want, key, key_src)
    sign_ok = all((v == "better") <= (x < 0) and (v == "worse") <= (x > 0) for v, x in zip(d.verdict, raw))
    return bool(ok and close < 3e-4 and sign_ok), txt + f"; stored point difference equals the difference of the raw rate losses (largest deviation {close:.1e} bit/s/Hz); verdict signs consistent: {sign_ok} ({d.attrs['src']})"


h6a, h6b = RDQ(t39rd, PAD, MODEL, B20), RDQ(t39rd, PAD, MODEL, B10)
ROW("H6", ", PAD-N in nine and in four", "count", "PAD-N loses less rate than WiFo-2 in nine of the 10 cases at 20 dB and in four at 10 dB",
    [chk_rate("PAD-N minus WiFo-2, rate loss at step 1, gamma 10 dB, 10 cases at 20 dB", h6a, (9, 1, 0)), chk_rate("same, 10 cases at 10 dB", h6b, (4, 0, 6)),
     chk_true("first computation equal", keycheck("H6")[0], keycheck("H6")[1])],
    "task39_rate_diffs.csv (pad_ps - model, step1, gamma 10, largest U) and the raw rate losses of task39_rate.csv and kaggle_task25_rate.csv", note="the sentence continues 'VP alone loses less in six of them ... and in none at 10~dB'")
ROW("H8", "RTC3 says little here: the users of a group are nearly collinear (median correlation 0.96, against 0.20 to 0.38 on the other four sets)", "value + range", "median correlation of the users of a group: 0.96 on RTC3; 0.20 to 0.38 on the other four sets",
    [(lambda c: (fmt(c.loc["SionnaRT15", "median_correlation"], 2) == "0.96", f"RTC3 median {c.loc['SionnaRT15', 'median_correlation']:.4f} -> {fmt(c.loc['SionnaRT15', 'median_correlation'], 2)}; share of user pairs above 0.9: {c.loc['SionnaRT15', 'share_of_pairs_above_0.9']:.4f}"))(corr.set_index("set")),
     chk_range("the other four sets (DEC3 = O1drone, QC17-QC19 = D17-D19): median correlations", [corr.set_index("set").loc[s_, "median_correlation"] for s_ in OTHER4], None, "0.20", "0.38"),
     chk_true("first computation equal", keycheck("H8")[0], keycheck("H8")[1])],
    "task41_user_correlation.csv (median over the 1,500 user pairs of the groups of four, step 1; written by task41_user_correlation.py)",
    note="correlation = |sum over antennas of conj(h_i) h_j| / (norm of h_i times norm of h_j), per subcarrier, averaged over subcarriers, for the 6 pairs of each group of four users at the first future step; 'nearly collinear' is read from the median 0.96 (73% of the pairs above 0.9)")
ra_, rb_ = RDQ(t39rd, PAD, "ar_dds", BALL), RDQ(t39rd, PAD, "ar_dds", A3)
rc_, rd_ = RDQ(t39rd, PAD, VP, BALL), RDQ(t39rd, PAD, VP, A3)
nw = cnt3(ra_)[2] + cnt3(rb_)[2]
nb = cnt3(rc_)[0] + cnt3(rd_)[0]
ROW("H9", "and PAD-N in 26, although PAD-N loses less than VP in 35", "count", "PAD-N loses more rate than AR-N in 26 of the 38 set-setting pairs and less than VP in 35",
    [chk_rate("PAD-N minus AR-N, rate loss at step 1, the 20 WiFo-2 cases", ra_, (4, 0, 16)), chk_rate("PAD-N minus AR-N, the 18 WiFo sets", rb_, (4, 4, 10)),
     chk_true("PAD-N loses more than AR-N in 26 of 38 pairs", nw == 26 and len(ra_) + len(rb_) == 38, f"{nw} of {len(ra_) + len(rb_)}"),
     chk_rate("PAD-N minus VP, the 20 WiFo-2 cases", rc_, (20, 0, 0)), chk_rate("PAD-N minus VP, the 18 WiFo sets", rd_, (15, 1, 2)),
     chk_true("PAD-N loses less than VP in 35 of 38 pairs", nb == 35, f"{nb} of 38"), chk_true("first computation equal", keycheck("H9b", "H9c")[0], keycheck("H9b", "H9c")[1])],
    "task39_rate_diffs.csv (pad_ps - ar_dds, pad_ps - ar_vp; step1; gamma 10; largest U; u1 groups, five multi-antenna sets, and u3_s20_r50) and the raw rate losses of the rate tables",
    note="'set-setting pairs' = the 20 cases of the five multi-antenna WiFo-2 sets + the 18 WiFo sets; AR-N = ar_dds in the rate files")
bw_, bw2_ = RDQ(rdiffs, BLEND, MODEL, A3), RDQ(rdiffs, BLEND, MODEL, A3B)
ROW("R4-11", "and it lowers the one-step loss of both models on every WiFo set", "count", "Blend-N loses less rate than WiFo on 18 of 18 and than WiFo-2 on 18 of 18 sets (one step ahead, gamma 10 dB)",
    [chk_rate("Blend-N minus WiFo, rate loss at step 1, 18 sets", bw_, (18, 0, 0), "rate.step1.blend_vs_wifo.18sets", "N37"), chk_rate("Blend-N minus WiFo-2, rate loss at step 1, 18 sets", bw2_, (18, 0, 0), "rate.step1.blend_vs_wifo2.18sets", "N37")],
    "kaggle_task25_rate_diffs.csv (blend_dds_nz_fit - model, step1, gamma 10, largest U, u3_s20_r50 and u3b_s20_r50) and the raw rate losses of kaggle_task25_rate.csv", ("H3c", "H3d"),
    "'both models' = WiFo and WiFo-2; 'the one-step loss' = the multi-user rate loss at step 1; replaces the sentence of version 7.3 with the percentage ranges (36 to 72 and 23 to 85), which version 8.3 removed",
    origin="carried from version 7.3 (row R4-11) and recomputed in 8.3")


# =============================================================================================== ABSTRACT
ROW("A-pred", "with three classical predictors", "count", "three classical predictors (VP, PAD-N, AR-N)",
    [chk_true("methods ar_vp, pad_ps, ar_dds_nz exist in the unit files and the Task 39 arrays", all(("e1." + m) in UNIT_A[UNITS.unit.iloc[0]] for m in (VP, ARN)) and bool([k for k in A39.files if k.endswith("|e1.pad_ps")]))],
    "unit files (kaggle/task25_outputs.zip), task39_arrays.npz", note="the three are the ones compared in Section IV: VP, PAD-N, AR-N")
a2o, a2s = both(A3, VP, MODEL)
ROW("A2", "tuning-free vector Prony beats WiFo on 16 of 18 sets", "count", "16 of 18", [chk_counts("VP minus WiFo, step 1, 18 sets", a2o, a2s, (16, 1, 1), "a.step1.ar_vp_vs_wifo.18sets")],
    "task27_pairs.csv (ar_vp - model, step1, u3_s20_r50) and per-sample errors", ("A2",))
a3o, a3s = both(A3B, VP, MODEL)
ROW("A3", "and WiFo-2 on 14", "count", "14 (of 18)", [chk_counts("VP minus WiFo-2, step 1, 18 sets", a3o, a3s, (14, 0, 4), "a.step1.ar_vp_vs_wifo2.18sets")],
    "task27_pairs.csv (ar_vp - model, step1, u3b_s20_r50) and per-sample errors", ("A3",))
ROW("A4", "a tuned Prony angular-delay predictor, on 15 and 14", "count", "PAD-N beats WiFo on 15 and WiFo-2 on 14 (of 18)",
    [chk_counts("PAD-N minus WiFo, step 1, 18 sets", o_w, s_w, (15, 1, 2), "a.step1.pad_ps_vs_wifo.18sets"), chk_counts("PAD-N minus WiFo-2, step 1, 18 sets", o_p2, s_p2, (14, 0, 4), "a.step1.pad_ps_vs_wifo2.18sets")],
    "task39_nmse_diffs.csv (pad_ps - model, step1, u3_s20_r50 and u3b_s20_r50) and per-sample errors", ("A4a", "A4b"), origin="recomputed (as row A4 of version 8.2; back in the abstract in 8.4)")
# 'leads' = none of VP, PAD-N, AR-N is better than WiFo-2 (verdict) on the 18 sets, step 1
cmp18 = {m: both(A3B, m, MODEL)[0] for m in (VP, PAD, ARN)}
unbeaten18 = [s_ for s_ in W18 if all(cmp18[m][cmp18[m].label == s_].verdict.iloc[0] != "better" for m in cmp18)]
lead_ok = sorted(unbeaten18) == sorted(W4) and set(unbeaten18) <= set(MATCHED)
LEAD = [chk_sets("sets of the 18 where none of VP, PAD-N, AR-N is better than WiFo-2 (step 1)", unbeaten18, W4), chk_true("the four sets are matched sets (X3)", set(unbeaten18) <= set(MATCHED)),
        chk_sets("the four sets with the lowest hold NMSE at step 1 (the four sets that the text calls indoor; 'indoor' itself is external, X4)", low4, W4)]
ROW("A5", "WiFo-2 leads only on the four slowest-changing sets", "count + set names", "WiFo-2 leads on four of the 18 sets, the four with the lowest hold NMSE: D3, D8, D12, D15", LEAD,
    "task27_pairs.csv, kaggle_task25_diffs.csv, task39_nmse_diffs.csv (ar_vp, ar_dds, pad_ps - model, step1, u3b_s20_r50); per-sample errors of the unit files (hold)", ("A5a", "A5b", "A5c", "N05"),
    "'leads' = none of VP, PAD-N, AR-N is better than WiFo-2 by the bootstrap rule; 'slowest-changing' = the lowest one-step NMSE of hold, as defined in Section IV-A (row HOLD-DEF); the hold NMSE of the four sets is 2.14 dB or more below that of every other set",
    origin="recomputed (new in 8.0; sentence changed in 8.1 and 8.3)")
external("A5x", "configured like its pretraining sets", "the four sets have the configuration of a WiFo-2 pretraining set (matched sets)", "v8_0_changes.txt section 2, X3 (WiFo Table 1 against WiFo-2 preprint Table 7); v8_3_changes.txt item 1",
         "external statement; the four sets are in the list of matched sets (row E4a, first computation pretraining.matched_sets); 'indoor' is no longer in the abstract (row E4b)", "new in 8.1 (X3, X4); wording changed in 8.3", nth=0)
sw, sw2 = (some_lower(U3), some_lower(U3B))
sw_k = [int(x) for x in kvalue("a.steps.some_classical_lower_than_wifo.18sets").split()]
sw2_k = [int(x) for x in kvalue("a.steps.some_classical_lower_than_wifo2.18sets").split()]
ROW("A7", "By step four the models mostly lead", "count (qualitative)", "at step 4 VP, PAD-N or AR-N has the lower NMSE than the model on 5 (WiFo) and 7 (WiFo-2) of the 18 sets, so the model is the lowest of the four on 13 and 11",
    [chk_true("sets where VP, PAD-N or AR-N has the lower NMSE than WiFo at step 4 (point values): 5 of 18; than WiFo-2: 7 of 18", sw[3] == 5 and sw2[3] == 7, f"WiFo {sw}; WiFo-2 {sw2} (steps 1 to 12)"),
     chk_true("the model has the lowest NMSE of the four on more than half of the 18 sets at step 4: 13 and 11 of 18", 18 - sw[3] == 13 and 18 - sw2[3] == 11 and 13 > 9 and 11 > 9),
     chk_true("all 12 steps equal the first computation", sw == sw_k and sw2 == sw2_k, f"first computation WiFo {sw_k}; WiFo-2 {sw2_k}")],
    "kaggle_task25_steps.csv (ar_vp, ar_dds_nz and model, u3_s20_r50 and u3b_s20_r50) and task39_steps.csv (pad_ps), nmse_db per set and step", ("A7a", "A7b"),
    "rule used: 'the models mostly lead by step four' = at step 4 the model has the lowest NMSE of the four predictors (point value, no bootstrap) on more than half of the 18 sets, for each of WiFo and WiFo-2; replaces 'Within a few steps the models lead' (reviewer item R2)",
    origin="recomputed (new in 8.1)")
unb10 = len(unbeaten10)
ROW("A6", "At 10~dB WiFo-2 loses only on the two fastest-changing of its multi-antenna sets and leads on two measured sets", "count + set names", "beaten at 10 dB only on DEC3 and QC19, the two multi-antenna sets with the highest hold NMSE; not beaten in any of the 8 cases of the two measured sets",
    [chk_true("cases at 10 dB (five multi-antenna sets) where one of VP, PAD-N, AR-N is better than WiFo-2: only on DEC3 and QC19 (4 of 10 cases)", len(beaten10) == 4 and unb10 == 6 and {l.split('@')[0] for l in beaten10} == {"DEC3", "QC19"}, f"beaten {beaten10}; not beaten {unbeaten10}"),
     chk_sets("the two sets with the highest hold NMSE at 10 dB (own, row F-HI1)", hi10, ["DEC3", "QC19"]),
     chk_true("on the two measured sets (copies averaged) none of VP, PAD-N, AR-N is better than WiFo-2 in any of the 8 cases", all(not (mm[m][0].verdict == 'better').any() for m in mm))],
    "task27_pairs.csv, kaggle_task25_diffs.csv, task39_nmse_diffs.csv (step1, u1_s10_r50 and u1_s10_r25), per-sample errors of the unit files (hold), task36_diffs.csv and task40_diffs.csv (averaged)", ("A6a", "A6b", "N03", "N04", "P12"),
    "'beaten' = one of VP, PAD-N, AR-N is better by the bootstrap rule; 'fastest-changing' = highest one-step NMSE of hold among the five multi-antenna sets (row F-HI1); 'leads' on the measured sets = none of the three is better (8 of 8, all 24 verdicts 'worse'); the truncated VP of Section IV-B is not one of the three",
    origin="recomputed (new in 8.1; sentence changed in 8.3 and 8.4)")
# the last abstract sentence
ROW("A-blend", "Blending it with a noise-aware autoregression lowers error and rate loss.", "qualitative", "Blend-N lowers the error and the rate loss of WiFo-2",
    [chk_true("error: Blend-N better than WiFo-2 one step ahead in 18 and over the full horizon in 20 of 20 cases (G1)", cnt3(g1[0])[0] == 18 and cnt3(g1o[0])[0] == 20),
     chk_true("rate loss: better in all 20 cases (row R4-07, N37 rate.step1.blend_vs_wifo2.g10_Umax)", kcounts("rate.step1.blend_vs_wifo2.g10_Umax", "N37") == (20, 0, 0))],
    "rows G1 and R4-07", note="no tie or loss in any case over the full horizon or in rate; two ties one step ahead (RTC3, L_f = 4)", origin="recomputed (new in 8.0)")

# =============================================================================================== INTRODUCTION
external("INT-X1a", "half the history length in \\cite{wifo}", "the PAD baseline of the WiFo paper has order half the history length (N = 4 for 8 history samples, 6 for 12)",
         "v8_0_changes.txt section 2, X1: WiFo paper (arXiv:2412.08908v2), Section 4.2, baseline 1: 'the predictor order is set as N = 4 and 6 for the case of T = 16 and 24'", "statement about another paper", "new in 8.0 (X1)")
external("INT-X1b", "four in the first preprint of \\cite{wifo2} (arXiv:2511.22222v1)", "the first preprint of WiFo-2 sets the PAD order to four",
         "v8_0_changes.txt section 2, X1: arXiv:2511.22222v1, Supplementary Note 4, baseline (6): 'set the predictor order to N = 4'", "statement about another paper", "new in 8.0 (X1)")
external("INT-X1c", "although the preprint of \\cite{wifo2} has it ahead of WiFo-2 on a ray-traced set at 20~dB", "the first preprint of WiFo-2 has PAD ahead of WiFo-2 on a ray-traced set at 20 dB",
         "version 7.3 audit row INT-02b: arXiv:2511.22222v1, Table 5 (high masking ratio, 20 dB), time-domain prediction, the SionnaRT set (RTC3 here): PAD -20.145 dB, WiFo-2 -19.016 dB (not in v8_0_changes.txt section 2)",
         "statement about another paper; the wording changed in 8.1 ('the preprint of [wifo2]' replaces 'that preprint', whose antecedent was unclear; reviewer item R4 of Task 41); the claim itself is that of 7.3", "carried from version 7.3 (INT-02b), wording changed in 8.0 and 8.1")
external("INT-X6", "The same paper \\cite{yin2020} also gives a vector Prony (VP) predictor, with one recursion shared by all channel coefficients, that neither evaluation includes", "Yin et al. 2020 gives a vector Prony predictor; neither the WiFo nor the WiFo-2 evaluation includes it",
         "v8_0_changes.txt section 2, X6 (Yin et al. 2020, Alg. 1); the WiFo and WiFo-2 baselines are the PAD of X1", "statement about other papers", "new in 8.0 (X6)")
external("INT-X2", "later models use extrapolation \\cite{wifoinr,wifor}", "WiFo-INR and WiFo-R use extrapolation as a classical reference",
         "v8_0_changes.txt section 2, X2: WiFo-INR (arXiv:2608.08033v1), Baselines and the time-domain prediction table (column Extrapolation); WiFo-R (arXiv:2611.11275v2), 'Baselines and metrics'", "statement about other papers", "new in 8.0 (X2)")
external("INT-03", "or a per-sample ARMA predictor, compared by speed range and not by prediction step \\cite{airfm}", "AirFM compares with a per-sample ARMA predictor by speed range",
         "version 7.3 audit row INT-03 (refs.bib airfm, arXiv:2605.00020); wording changed in 8.0 (not in v8_0_changes.txt section 2)", "statement about another paper", "carried from version 7.3 (INT-03), wording changed")
external("INT-nov", "To our knowledge, no prior work compares wireless foundation models per prediction step with VP or with a PAD tuned on noisy data, evaluates WiFo-2 on the WiFo test sets, or tests what a classical partner adds to such a model against control blends.", "novelty claim",
         "none: a statement about the literature; the audit has not searched the literature", "an absence claim about other papers; not checked by this audit", "new in 8.0")

# =============================================================================================== SECTION II
ROW("DAT-M", "Seven of them (D3, D4, D7, D8, D12, D15, D16; \\emph{matched} sets)", "set names + count", "seven matched sets: D3, D4, D7, D8, D12, D15, D16",
    [chk_sets("list in the first computation (pretraining.matched_sets)", kvalue("pretraining.matched_sets").split(";"), MATCHED), chk_true("seven of the 18 WiFo sets", len(MATCHED) == 7 and set(MATCHED) <= set(W18))],
    "results/task41_numbers.csv (pretraining.matched_sets) and the set list of v8_0_changes.txt X3", ("C4",),
    "the list itself is external: 'have the carrier frequency, subcarriers, array, scenario, speed range and sampling of a WiFo-2 pretraining set' comes from WiFo Table 1 against WiFo-2 preprint Table 7 (X3); the audit checks the set names and the count, not the comparison of the two papers")
external("DAT-M2", "the other 11 do not", "the other 11 sets differ from every WiFo-2 pretraining set in at least one column", "v8_0_changes.txt section 2, X3: for example D6 against QC6 in T only (24 against 32), D11 against QC11 in the spacing only (90 against 60 kHz)",
         "external statement; the number 11 = 18 - 7 is checked in row E5 (11 unmatched sets)", "new in 8.0 (X3)")
cfg = {(g_, s_): (META[u_]["L"], META[u_]["fut"], META[u_]["snr_db"]) for g_, s_, u_ in zip(UNITS.group, UNITS.set, UNITS.unit)}
cfg_ok = all(cfg[(g_, s_)][:2] == ((8, 8) if g_.endswith("r50") else (12, 4)) for (g_, s_) in cfg if g_.startswith(("u1_", "u1c_"))) and all(cfg[(g_, s_)][2] == (20.0 if "_s20_" in g_ else 10.0) for (g_, s_) in cfg if g_.startswith(("u1_", "u1c_")))
ROW("DAT-S", "$(L_h,L_f)=(8,8)$ and $(12,4)$ at noise levels of 20 and 10~dB", "set", "(L_h, L_f) = (8, 8) and (12, 4); noise 20 and 10 dB",
    [chk_true("history and future length of the u1 and u1c units: (8, 8) for r50 and (12, 4) for r25; noise 20 dB for s20, 10 dB for s10", cfg_ok, f"(L, fut) values {sorted({v[:2] for k, v in cfg.items() if k[0].startswith('u1')})}; snr {sorted({v[2] for k, v in cfg.items() if k[0].startswith('u1')})}")],
    "unit meta (kaggle/task25_outputs.zip: L, fut, snr_db of the 28 u1 and 14 u1c units)", note="'as in [wifo2]' is external")
mult = sorted(set(PAPER[s_] for s_ in MULTI))
ROW("DAT-C", "Five are multi-antenna sets, which give 20 \\emph{cases}", "count", "five multi-antenna sets; 20 cases",
    [chk_true("sets of the seven without four identical antennas (task36_antenna_copies.csv lists only RMC8 and RMC9)", sorted(set(t36c.set)) == sorted(MEASURED_R) and len(MULTI) == 5, f"multi-antenna: {mult}"),
     chk_true("5 sets x 2 noise levels x 2 settings = 20 cases", len(BALL) == 20 and len(B20) == 10 and len(B10) == 10), chk_true("first computation (N37 rate.multi_antenna_wifo2_sets)", kvalue("rate.multi_antenna_wifo2_sets", "N37") == "RTC3;DEC3;QC17;QC18;QC19")],
    "task36_antenna_copies.csv; unit meta; results/task37_numbers.csv", note="'case' = one of the five sets at one noise level and one (L_h, L_f), as defined in v8_0_changes.txt section 4")
external("DAT-06", "three QuaDRiGa sets (QC17--QC19) and two ray-traced sets (DEC3, a 200~GHz DeepMIMO drone link, and RTC3, a 5.9~GHz pedestrian link)", "3 + 2 sets; frequencies and links",
         "version 7.3 audit row DAT-06 (release of WiFo-2 and the preprint; carrier frequencies and scenario types are not in results/); the set names QC17-QC19 = D17-D19, DEC3 = O1drone, RTC3 = SionnaRT15 are checked in COV-02",
         "the count 3 + 2 + 2 = 7 sets is checked in row DAT-S0; the descriptions are external", "carried from version 7.3 (DAT-06), wording changed")
ROW("DAT-S0", "The other two are outdoor line-of-sight measurements at walking speed (RMC8 at 3.7~GHz, RMC9 at 5.2~GHz", "count + external", "two further sets, the measurements RMC8 and RMC9",
    [chk_true("the seven sets of the zero-shot group are the five multi-antenna sets and RM_070703, RM_070704", sorted(set(UNITS[UNITS.group == 'u1_s20_r50'].set)) == sorted(list(PAPER)) and len(PAPER) == 7)],
    "kaggle_task25_cells.csv (set names)", note="'outdoor line-of-sight', 'walking speed' and the carrier frequencies are external (v8_0_changes.txt X5: WiFo-2 preprint, Methods, PKU-RM, Table 8); only the count of two sets is checked")
ROW("DAT-8c", "2,000 samples each, eight cases)", "count", "2,000 samples each; eight cases",
    [chk_true("samples of RM_070703 and RM_070704", all(int(cells[(cells.group == 'u1_s20_r50') & (cells.set == s_)].n.iloc[0]) == 2000 for s_ in MEASURED_R)), chk_true("2 sets x 4 settings = 8 cases", len(MEAS) == 8)],
    "kaggle_task25_cells.csv (n); unit list")
external("DAT-R2", "which we report apart, for two reasons", "two reasons for reporting the measured sets apart: the SISO platform replicated four times; the platform of the pretraining sets", "the two reasons are the next two sentences of the text: the first (four identical antennas) is checked in row C9, the second (the platform of the pretraining sets) is external, v8_0_changes.txt section 2, X5 (WiFo-2 preprint, Methods, PKU-RM)",
         "since 8.1 the text no longer attributes both reasons to the preprint (reviewer item R6 of Task 41); the attribution of the second is now in the sentence that states it (row DAT-X5)", "new in 8.0 (X5); wording changed in 8.1")
external("DAT-R1", "They are single-antenna measurements", "RMC8 and RMC9 are single-antenna measurements", "arXiv:2511.22222v1, Methods, PKU-RM: 'Since the measurement platform only supports a single-input single-output (SISO) link, we replicated each sample four times along the antenna dimension' (version 7.3 audit row DAT-08c)",
         "statement about another paper; the storage as four identical antennas is checked in row C9", "carried from version 7.3 (DAT-08c)")
ROW("C9", "stored as four identical antennas, as the files confirm", "count", "four antennas, identical in every sample of RMC8 and RMC9",
    [chk_true("task36_antenna_copies.csv: samples with identical antennas", bool((t36c.samples_with_identical_antennas == t36c.samples).all()) and sorted(t36c.antennas) == [4, 4], "; ".join(f"{r.set} {r.samples_with_identical_antennas} of {r.samples}" for r in t36c.itertuples())),
     chk_true("unit meta A = 4 for both sets", sorted({META[u_]["A"] for u_, s_ in zip(UNITS.unit, UNITS.set) if s_ in MEASURED_R}) == [4])],
    "task36_antenna_copies.csv (task36_measured_copies.py, part A); unit meta A (zip); results/task37_numbers.csv task36.identical_antennas", ("C9",))
ROW("DAT-6dB", "6~dB less noise", "value", "6 dB", [chk_true("10 log10(4) = 6.0206 dB", fmt(10 * np.log10(4), 0) == "6", f"{10 * np.log10(4):.4f}")],
    "arithmetic: independent noise on four copies; the mean of four has a quarter of the noise power", note="'with independent noise on each copy' = the unit noise generator of task15b_core.noisy_stream draws every antenna independently; the sentence is conditional ('would see'), as the reviewer item R6 of Task 41 asked")
avg_code = "mean(axis=3" in open("task40_measured_avg_classical.py", encoding="utf-8").read() and "mean(axis=3" in open("task36_measured_copies.py", encoding="utf-8").read()
ROW("DAT-avg", "so we average the four noisy copies before every predictor", "count + design", "the four noisy copies are averaged before every predictor of the measured sets",
    [chk_true("task36_measured_copies.py and task40_measured_avg_classical.py replace the noisy history and noisy future by their mean over the antenna axis", avg_code),
     chk_true("the two runs reproduce the full-rank hold and VP of the other run to a relative 6e-8 (task40_checks.csv)", bool(t40k.ok.all()) and len(t40k) == 8, f"{len(t40k)} cells, all ok: {bool(t40k.ok.all())}")],
    "task36_measured_copies.py (line with mean(axis=3)), task40_measured_avg_classical.py, task40_checks.csv", note="the audit reads the scripts; it does not re-run them; the five other sets are not averaged (their antennas differ)")
external("DAT-X5", "And, by the preprint of \\cite{wifo2}, they come from the measurement platform of seven WiFo-2 pretraining sets and differ from two of those in carrier frequency only.", "RMC8 and RMC9 share the platform of the pretraining sets RMC1 to RMC7; RMC6 and RMC7 differ from them in carrier frequency only",
         "v8_0_changes.txt section 2, X5: WiFo-2 preprint, Methods, PKU-RM, Table 8: RMC6 (1.6 GHz) and RMC7 (2.1 GHz) have the same K, spacing, T, time step, antennas, scenario and speed as RMC8 (3.7 GHz) and RMC9 (5.2 GHz); RMC1 to RMC7 are pretraining sub-datasets",
         "statement about another paper; the attribution to the preprint is in the sentence since 8.1 (reviewer item R6)", "new in 8.0 (X5); wording changed in 8.1")

# =============================================================================================== SECTION III
ROW("PAD-M", "With $M=L_h/2$", "design", "order M = L_h / 2 gives a square system for each tap",
    [chk_true("task39_checks.csv: the L/2 case reproduces the square system of Task 25's PAD, relative difference", bool((t39k.square_rel.dropna() < 1e-6).all()) and int(t39k.square_samples_compared.min()) > 0, f"largest square_rel {t39k.square_rel.max():.1e} over {len(t39k)} cells")],
    "task39_checks.csv (square_rel, square_samples_compared); task39_selftest.py (lstsq against the normal-equation solution)", note="with order L_h/2 a tap has L_h - L_h/2 = L_h/2 equations for L_h/2 unknowns")
external("PAD-X1", "the order of \\cite{wifo}", "half the history length is the PAD order of the WiFo paper", "v8_0_changes.txt section 2, X6 referring to X1 (WiFo paper Section 4.2: N = 4 and 6 for T = 16 and 24)", "statement about another paper", "new in 8.0 (X6)")
grid_o = {h: sorted(set(t39g[t39g.history == h].order)) for h in (8, 12)}
ROW("PAD-G", "$M\\in\\{1,2,3,4\\}$ (and 6 for $L_h=12$) and $g\\in\\{0.75,0.9,0.99,1\\}$ on the selection half, separately for each future step", "set + design", "orders {1,2,3,4} (and 6 for L_h = 12); g in {0.75, 0.9, 0.99, 1}; chosen per future step on the selection half",
    [chk_true("orders in task39_grid.csv: history 8 -> %s, history 12 -> %s" % (grid_o[8], grid_o[12]), grid_o[8] == [1, 2, 3, 4] and grid_o[12] == [1, 2, 3, 4, 6]),
     chk_true("thresholds g in task39_grid.csv", sorted(set(t39g.g)) == [0.75, 0.9, 0.99, 1.0], str(sorted(set(t39g.g)))), chk_true("the transform is part of the grid (1d and planar 2d transforms)", {"1d"} < set(t39g["transform"]) and len(set(t39g["transform"])) == 9, str(sorted(set(t39g["transform"])))),
     chk_true("pad_ps selects per step: in every one of the cells at least one grid setting lists the steps at which pad_ps chooses it (chosen_by_pad_ps_at_steps)", int(t39g.groupby(["family", "set", "snr_db", "ratio_percent"]).chosen_by_pad_ps_at_steps.apply(lambda x: x.notna().any()).sum()) == len(t39k)),
     chk_true("the selection score is the noisy-future error ratio on the selection half (no clean data): column selection_score_noisy_step1_ratio / _overall_ratio", {"selection_score_noisy_step1_ratio", "selection_score_noisy_overall_ratio"} <= set(t39g.columns))],
    "task39_grid.csv (order, g, transform, selection_score_noisy_*, chosen_by_pad_ps_at_steps); task39_checks.csv", note="the per-step choice is part of the definition of PAD-N (v8_0_changes.txt section 4)")
external("PAD-X6", "Neither VP nor PAD-N uses the two denoising filters of \\cite{yin2020}; the second needs long-term channel statistics.", "Yin et al. 2020 give two denoising filters (Tufts-Kumaresan truncation; channel denoising with long-term statistics); the second needs long-term statistics",
         "v8_0_changes.txt section 2, X6 (Yin et al. 2020, the section on noisy channel samples)", "statement about another paper; 'neither VP nor PAD-N uses' them is a description of our code (task25_core.vp_fit, task39_pad.py), and Section IV-B's truncated VP uses the first filter", "new in 8.0 (X6)")
external("PRD-X7", "The official checkpoint (21.6 million parameters \\cite{wifo})", "WiFo-Base has 21.6 million parameters in the WiFo paper", "v8_0_changes.txt section 2, X7: WiFo paper Table 2", "statement about another paper", "new in 8.0 (X7), as 7.3 row PRD-09b")

# =============================================================================================== CONCLUSION
ROW("I-most", "classical predictors beat both foundation models on most simulated sets", "qualitative", "VP beats both models on most simulated sets (one step ahead, 20 dB)",
    [chk_true("VP better than WiFo on 16 of 18 and than WiFo-2 on 14 of 18 WiFo sets (E1, E3)", cnt3(a2o)[0] == 16 and cnt3(a3o)[0] == 14), chk_true("VP better than WiFo-2 on four of the five multi-antenna sets at both horizons (F1)", cnt3(o1)[0] == 8),
     chk_true("more than half of the simulated sets in each of the three groups", 16 > 9 and 14 > 9 and 4 > 2)],
    "rows E1, E3, F1", note="rule: 'most' = more than half of the sets; 'simulated' = all sets except RMC8 and RMC9; the text names VP in the next clause")
ROW("I1", "tuning-free VP beats WiFo on 16 of its 18 test sets and WiFo-2 on 14 of them and in eight of its own ten multi-antenna cases", "count", "16 of 18; 14 of 18; eight of the ten multi-antenna cases at 20 dB",
    [chk_counts("VP minus WiFo, step 1, 18 sets", a2o, a2s, (16, 1, 1)), chk_counts("VP minus WiFo-2, step 1, 18 sets", a3o, a3s, (14, 0, 4)), chk_true("VP better than WiFo-2 in 8 of the 10 cases of the five multi-antenna sets at 20 dB (RTC3, DEC3, QC17, QC19 at both horizons)", len(o1) == 10 and cnt3(o1)[0] == 8 and ok_sets(o1, "better", ["RTC3", "DEC3", "QC17", "QC19"]))],
    "task27_pairs.csv (ar_vp - model, step1, u3_s20_r50, u3b_s20_r50, u1_s20_r50, u1_s20_r25) and per-sample errors", ("I1",), "'cases' as defined in Section II: one of the five sets at one noise level and one (L_h, L_f); here the 10 cases at 20 dB",
    origin="recomputed (new in 8.0; wording changed in 8.1)")
ROW("I2", "a PAD tuned per step on noisy data, on 15, 14 and nine", "count", "PAD-N better than WiFo on 15 of 18, than WiFo-2 on 14 of 18, and in nine of the ten multi-antenna cases at 20 dB",
    [chk_counts("PAD-N minus WiFo, 18 sets", o_w, s_w, (15, 1, 2)), chk_counts("PAD-N minus WiFo-2, 18 sets", o_p2, s_p2, (14, 0, 4)),
     chk_counts("PAD-N minus WiFo-2, step 1, the 10 cases at 20 dB", o2, s2, (9, 1, 0)), chk_sets("the tied case", labels(o2, "tied"), ["RTC3@20dB,h8"])],
    "task39_nmse_diffs.csv (pad_ps - model, step1, u3_s20_r50, u3b_s20_r50, u1_s20_r50, u1_s20_r25) and per-sample errors", ("I2",), "'nine' = nine of the ten cases at 20 dB (the tenth is RTC3 with L_h = 8, a tie); replaces 'at least four' (reviewer item R14 of Task 41)",
    origin="recomputed (new in 8.0; wording changed in 8.1)")
ROW("I-11", "and VP leads it most, by over 11~dB, on the two fastest", "bound + set names", "VP is below WiFo-2 by more than 11 dB on the two fastest sets (D10, D13), and by at most 5.42 dB on any other of the 18 sets",
    [chk_sets("the two sets with the highest hold NMSE of the 18 (own pooled values, row RHO-ENDS)", HIGH2_OWN, ["D10", "D13"]),
     chk_true("model minus VP, step 1 (pooled, own): D10 and D13 are above 11 dB", _vp_lead2["D10"] > 11 and _vp_lead2["D13"] > 11, f"D10 {_vp_lead2['D10']:.4f}; D13 {_vp_lead2['D13']:.4f} dB"),
     chk_true("the largest lead on any other of the 16 sets is smaller than that of both", _best_other[0] < min(_vp_lead2["D10"], _vp_lead2["D13"]), f"largest on any other set {_best_other[0]:.4f} dB ({_best_other[1]})"),
     chk_sets("VP better than WiFo-2 by the bootstrap rule on D10 and D13 (own verdicts)", [s_ for s_ in ("D10", "D13") if s_ in labels(_o11, "better")], ["D10", "D13"])],
    "per-sample errors of the unit files (hold, model, ar_vp; u3b_s20_r50); task27_pairs.csv (ar_vp - model, step1, u3b_s20_r50)", ("P09", "P10", "P11"),
    "'leads it most' = the point difference of the pooled step-1 NMSE is largest (the verdicts on D10 and D13 are 'better'); 'the two fastest' = the two highest hold NMSEs of the 18 sets (row HOLD-DEF); 'WiFo-2' because the sentence is about WiFo-2; WiFo is not covered by the sentence",
    origin="recomputed (new in 8.4)")
ROW("I-lead", "On the 18 sets WiFo-2 leads only on the four that change most slowly", "count + set names", "WiFo-2 leads on four of the 18 sets, the four with the lowest hold NMSE: D3, D8, D12, D15", LEAD, "same as row A5", ("I0a", "N25"), "same definitions of 'leads' and of slow change as row A5", origin="recomputed (new in 8.0; sentence changed in 8.1 and 8.3)")
external("I-lead2", "indoor sets configured like its pretraining sets", "the four sets are indoor sets and matched sets", "v8_0_changes.txt section 2, X3 and X4", "same as rows A5x and E4b", "new in 8.1 (X3, X4)")
ov_any = {}
for _nm, _un in (("wifo", A3), ("wifo2", A3B)):
    _b = set()
    for _m in (VP, PAD, ARN):
        _o = both(_un, _m, MODEL, "overall")[0]
        _b |= set(labels(_o, "better"))
    ov_any[_nm] = _b
ROW("I-steps", "By the fourth step the models lead on most sets, and they are mostly ahead over the full horizon.", "count (qualitative)",
    "by step 4 the model has the lowest NMSE of the four on 13 (WiFo) and 11 (WiFo-2) of 18 sets; over the full horizon one of VP, PAD-N, AR-N is better on 2 and 5 of 18 sets",
    [chk_true("step 4: the model is lower than all of VP, PAD-N, AR-N on more than half of the 18 sets: 13 (WiFo) and 11 (WiFo-2)", 18 - sw[3] == 13 and 18 - sw2[3] == 11 and 13 > 9 and 11 > 9, f"some classical lower at step 4: {sw[3]} and {sw2[3]} of 18"),
     chk_true("full horizon (overall NMSE, bootstrap verdict): one of VP, PAD-N, AR-N is better than the model on 2 (WiFo) and 5 (WiFo-2) of 18 sets, so the model is not beaten on 16 and 13 (more than half)", len(ov_any["wifo"]) == 2 and len(ov_any["wifo2"]) == 5, f"WiFo {sorted(ov_any['wifo'])}; WiFo-2 {sorted(ov_any['wifo2'])}"),
     chk_true("over the full horizon the models beat VP on 18 of 18 (WiFo), 15 of 18 (WiFo-2) and 15 of 20 cases, and PAD-N on 16 of 20 cases", cnt3(both(A3, VP, MODEL, 'overall')[0])[2] == 18 and cnt3(both(A3B, VP, MODEL, 'overall')[0])[2] == 15 and cnt3(ov_v[0])[2] == 15 and cnt3(ov_p[0])[2] == 16)],
    "kaggle_task25_steps.csv, task39_steps.csv (step 4), task27_pairs.csv and task39_nmse_diffs.csv (overall), rows A7, E2, E7, F7", ("I0b", "I0c", "I0d", "I0e"),
    "rules: 'lead on most sets by the fourth step' = at step 4 the model has the lowest NMSE of the four predictors (point values) on more than half of the 18 sets; 'mostly ahead over the full horizon' = none of VP, PAD-N, AR-N is better than the model by the bootstrap rule on more than half of the 18 sets (16 and 13 of 18); the sentence refers to the 18 sets of Section IV-A; it replaces 'mostly gone within a few steps' (reviewer item R15)",
    origin="recomputed (new in 8.1)")
ROW("I3", "At 10~dB WiFo-2 is beaten only on the two fastest-changing of its five multi-antenna sets,", "count + set names", "beaten at 10 dB only on DEC3 and QC19, the two multi-antenna sets with the highest hold NMSE",
    [chk_true("cases where one of VP, PAD-N, AR-N is better than WiFo-2, step 1, 10 dB: 4 of 10, all on DEC3 and QC19", len(beaten10) == 4 and unb10 == 6 and {l.split('@')[0] for l in beaten10} == {"DEC3", "QC19"}, str(beaten10)),
     chk_sets("the two sets with the highest hold NMSE at 10 dB (row F-HI1)", hi10, ["DEC3", "QC19"])],
    "task27_pairs.csv, kaggle_task25_diffs.csv, task39_nmse_diffs.csv (step1, u1_s10_r50, u1_s10_r25) and per-sample errors", ("I3", "N26", "N27"), "'beaten' = one of VP, PAD-N, AR-N is better by the bootstrap rule (v8_0_changes.txt section 4); 'fastest-changing' as in row A6",
    origin="recomputed (new in 8.1; sentence changed in 8.3 and 8.4)")
ROW("I4", "and it leads VP, PAD-N and AR-N on the two measured sets", "count", "WiFo-2 better than VP, PAD-N and AR-N in 8 of 8 cases (copies averaged)",
    [chk_true("none of VP, PAD-N, AR-N is better than WiFo-2 in any of the 8 cases and all 24 verdicts are 'worse'", all((mm[m][0].verdict == "worse").all() for m in mm)), chk_true("first computation equal", keycheck("I4")[0], keycheck("I4")[1])],
    "task36_diffs.csv and task40_diffs.csv (averaged) and per-sample errors", ("I4",))
ROW("I-rec", "and against the hold NMSE", "design (recommendation)", "the recommendation to report errors against the hold NMSE rests on the relation of Section IV-A",
    [chk_true("the relation of Section IV-A is in the files for both models: positive rank correlations of the hold NMSE with the lead of VP over 18 sets (0.70 and 0.79) and, without the ends of the range, over 14 and 12 sets (rows RHO-VP, RHO-ENDS)", all(x > 0 for x in RHO_VP) and all(r_[0] > 0 for r_ in R14 + R12), f"18 sets {unr(RHO_VP[0])}, {unr(RHO_VP[1])}; 14 sets {unr(R14[0][0])}, {unr(R14[1][0])}; 12 sets {unr(R12[0][0])}, {unr(R12[1][0])}")],
    "rows RHO-VP and RHO-ENDS", note="a recommendation, not a number; the check only confirms that the relation it rests on is in the files", origin="recomputed (new in 8.3; checks changed in 8.4)")
external("I-plat", ", which share a measurement platform with its pretraining data", "RMC8 and RMC9 share the measurement platform of WiFo-2's pretraining sets", "v8_0_changes.txt section 2, X5", "statement about another paper; replaces ', which come from its pretraining platform' (reviewer item R16)", "new in 8.0 (X5); wording changed in 8.1")
c1r, c2r = RDQ(t39rd, PAD, "ar_dds", BALL), RDQ(rdiffs, ARNR, MODEL, B20)
rate_arn_vs_vp = RDQ(vdiff, VP, ARNR, BALL)
rate_arn_vs_vp18 = RDQ(vdiff, VP, ARNR, A3)
nb_vp = cnt3(rate_arn_vs_vp)[2] + cnt3(rate_arn_vs_vp18)[2]
ROW("I-rate", "One step ahead in multi-user rate, AR-N is the strongest classical reference.", "qualitative", "AR-N loses less rate than VP in 33 of 38 set-setting pairs and than PAD-N in 26 of 38, and less than WiFo-2 in 10 of 10 cases at 20 dB",
    [chk_true("VP loses more rate than AR-N in 33 of the 38 set-setting pairs", nb_vp == 33, f"{nb_vp} of 38"), chk_true("PAD-N loses more rate than AR-N in 26 of the 38 pairs (row H9)", nw == 26),
     chk_true("AR-N loses less rate than WiFo-2 in all 10 cases at 20 dB (row R4-13)", cnt3(c2r)[0] == 10 and len(c2r) == 10, str(cnt3(c2r))),
     chk_true("AR-N has the smaller rate loss than VP and than PAD-N in more than half of the pairs (33 and 26 of 38)", nb_vp > 19 and nw > 19)],
    "task34_vp_rate_diffs.csv (ar_vp - ar_dds), task39_rate_diffs.csv (pad_ps - ar_dds), kaggle_task25_rate_diffs.csv (ar_dds - model)", note="rule: 'strongest classical reference' = among VP, PAD-N and AR-N the one that loses the least rate in most set-setting pairs (here: AR-N loses less than VP in 33 and than PAD-N in 26 of 38); PAD-N beats VP in 35 of 38, so the order in rate is AR-N, PAD-N, VP; the scope 'One step ahead' is in the text since 8.1 (reviewer item R13); gamma = 10 dB and the largest user count",
    origin="recomputed (new in 8.0; wording changed in 8.1)")
ROW("I5", "Blending WiFo-2 with it lowers the one-step error in 18 of 20 cases and the rate loss in all 20", "count", "18 of 20 (error); 20 of 20 (rate loss)",
    [chk_counts("Blend-N minus WiFo-2, step 1, 20 cases", *g1, (18, 2, 0), "c.step1.blend_vs_wifo2.20cases"), chk_rate("Blend-N minus WiFo-2, rate loss at step 1, gamma 10, largest U, 20 cases", RDQ(rdiffs, BLEND, MODEL, BALL), (20, 0, 0), "rate.step1.blend_vs_wifo2.g10_Umax", "N37")],
    "kaggle_task25_diffs.csv and kaggle_task25_rate_diffs.csv (blend_dds_nz_fit - model, step1, gamma 10, largest U, u1 groups, five multi-antenna sets) and the raw rate losses", ("I5a", "I5b"))
ROW("I-ar", "controls show that the AR part contributes mainly on the QuaDRiGa and DeepMIMO sets", "qualitative", "Blend-N beats Ctrl on DEC3 (DeepMIMO), QC17-QC19 and the 18 WiFo sets (QuaDRiGa), and ties it on RTC3 (ray tracing)",
    [chk_true("Blend-N better than Ctrl in 16 of 16 cases on DEC3 and QC17-QC19 (G2)", cnt3(gb[0])[0] == 16), chk_true("Blend-N better than Ctrl on 18 of 18 sets for each of WiFo and WiFo-2, step 1 and overall (G5)", all(cnt3(g5[(t, s_, 'ctrl')][0])[0] == 18 for t in ("wifo", "wifo2") for s_ in ("step1", "overall"))),
     chk_true("Blend-N tied with Ctrl in 4 of 4 cases on RTC3 (G3)", cnt3(gbr[0])[1] == 4)],
    "rows G2, G3, G5", note="'QuaDRiGa' = QC17-QC19 and D1-D18 (QuaDRiGa, Section II); 'DeepMIMO' = DEC3; RTC3 is ray tracing with Sionna and is named in neither, as the text says 'mainly'")

# =============================================================================================== LIMITATIONS, ACKNOWLEDGMENT
ROW("LIM-01b", "both single-antenna line-of-sight links, so no measured multi-antenna channel is tested", "external + count", "RMC8 and RMC9 are single-antenna links (line of sight)",
    [chk_true("RMC8 and RMC9: four identical antennas in every sample (row C9)", bool((t36c.samples_with_identical_antennas == t36c.samples).all()))],
    "task36_antenna_copies.csv; 'line-of-sight' is external (X5)", note="only the 'single-antenna' part is checked in results/; 'line-of-sight' is in WiFo-2 preprint Table 8 (Outdoor LoS)", origin="carried from version 7.3 (LIM-01b), wording changed")
ROWS[-1]["match"] = "external (not in results/)" if ROWS[-1]["match"] == "match" else ROWS[-1]["match"]
external("LIM-04", "D1--D16 have pretraining configurations of WiFo, as the matched sets have of WiFo-2", "D1 to D16 are test splits of WiFo's pretraining configurations (row DAT-04); the seven matched sets have the configuration of WiFo-2 pretraining sets (row DAT-M)",
         "v8_0_changes.txt section 2, X3 (WiFo Table 1 against WiFo-2 preprint Table 7) and the version 7.3 row DAT-04 (WiFo paper)", "statement about other papers; replaces 'D1--D16 favour WiFo', which the files do not show (reviewer item R18 of Task 41); the matched sets are checked as a list in row DAT-M",
         "new in 8.1 (X3); replaces the carried row LIM-04")
nzc = rd("kaggle_task25_nz_choices.csv", keep_default_na=False)
one_choice = nzc[nzc.method == "ar_dds"].groupby("unit").size().max() == 1 and len(nzc[nzc.method == "ar_dds"]) == 78
no_pad_blend = not [m for m in set(cells.method) if "blend" in m and "pad" in m] and not [k for k in A39.files if "blend" in k]
ROW("LIM-02", "AR-N was run with orders up to $L_h/2$ and is tuned once for the horizon, not per step, and the blend was not run with PAD-N", "design", "orders up to L_h/2; one choice of (p, q) per unit; no blend with PAD-N",
    [chk_true("largest candidate order = L_h/2 in all 78 units (unit meta grid)", all(max(META[u.unit]["grid"]) == META[u.unit]["L"] // 2 for u in UNITS.itertuples())),
     chk_true("one noisy (q, order) choice per unit for ar_dds (= AR-N): kaggle_task25_nz_choices.csv has one row per unit", bool(one_choice)),
     chk_true("no method name of the unit files and cells file combines 'blend' and 'pad'; the Task 39 arrays have no blend", no_pad_blend)],
    "unit meta grid (zip); kaggle_task25_nz_choices.csv; kaggle_task25_cells.csv (method names); task39_arrays.npz", note="'tuned once for the horizon' = p and q chosen by the overall error on the selection half, one pair per unit", origin="recomputed (new in 8.0; extends 7.3 row LIM-02)")
envs = {f: open(os.path.join(R, f), encoding="utf-8").read() for f in ("task34_environment.txt", "task36_environment.txt", "task38_environment.txt", "task39_environment.txt", "task40_environment.txt", "task41_environment.txt")}
_old_keys = set(pd.read_csv(os.path.join(P, "backup_before_task41d", "task41_numbers.csv"), dtype=str, keep_default_na=False).key)
_keys83 = set(pd.read_csv(os.path.join(P, "backup_before_task41e", "task41_numbers.csv"), dtype=str, keep_default_na=False).key)
_new_keys = sorted(set(N41.index) - _old_keys)
ROW("LIM-06", "The relation to the hold NMSE is post hoc.", "statement about the study (not a number)", "the relation of Section IV-A was added after the results and was not part of the analysis plan of version 8.1",
    [chk_true("the keys of the relation (h.*, and the range of the measured sets) are the 22 keys added to the first computation in version 8.3 and the 9 keys added in version 8.4; the 190 keys of version 8.1 contain no key of the relation", len(_old_keys) == 190 and len(_keys83) == 212 and len(_new_keys) == 31 and len(set(_new_keys) - _keys83) == 9 and sum(k.startswith("h.") for k in _new_keys) == 30 and not any(k.startswith("h.") for k in _old_keys), f"{len(_old_keys)} old keys, {len(_new_keys)} new keys ({sum(k.startswith('h.') for k in _new_keys)} start with h.)")],
    "results/task41_numbers.csv against the copy of version 8.1 in paper/backup_before_task41d/", note="not a number; 'post hoc' is true if the relation was looked for after the results were known, which the file history supports only in this way: the keys do not exist in the first computation of version 8.1 (v8_3_changes.txt, 'Why')",
    origin="recomputed (new in 8.3)")
ROW("ACK-01", "to run the CPU-only computations added after review", "design", "CPU-only computations added after review: rate of VP (Task 34), truncation (Task 38), PAD-N (Task 39), averaged copies (Tasks 36 and 40), user correlation (Task 41)",
    [chk_true(f"{f}: states CPU or 'no GPU'", ("no GPU" in t or "CPU" in t or "cpu" in t)) for f, t in envs.items() if f[:6] in ("task34", "task36", "task38", "task39")] + [chk_true(f"{f}: names the planning chat's cloud workspace and refers to the Task 39 platform and code (which state CPU)", "cloud workspace" in t and ("Task 39" in t or "task39" in t)) for f, t in envs.items() if f[:6] in ("task40", "task41")] + [chk_true("run logs and output files exist", all(os.path.exists(os.path.join(R, f)) for f in ("task34_run.log", "task36_run.log", "task38_run.log", "task39_run.log", "task40_run.log", "task41_user_correlation.log", "task34_vp_rate.csv", "task36_nmse.csv", "task38_nmse_diffs.csv", "task39_nmse_diffs.csv", "task40_diffs.csv", "task41_user_correlation.csv")))],
    "results/task34_environment.txt, task36_environment.txt, task38_environment.txt, task39_environment.txt, task40_environment.txt, task41_environment.txt and the run logs", note="that Claude ran them in the planning chat's cloud workspace is stated in the environment notes; the rest of the Acknowledgment is a statement about the work, not a number; since 8.2 the sentence no longer lists the five kinds (the list is in the environment notes and the README); the other computations (Kaggle run of Task 25) are not CPU runs")


# =============================================================================================== CARRIED ROWS (statements unchanged from version 7.3)
CARRY = ["ABS-01", "INT-02", "INT-03b", "INT-04", "INT-05", "INT-09", "DAT-01", "DAT-02", "DAT-03", "DAT-04", "DAT-05", "DAT-05b", "DAT-07", "DAT-09", "DAT-11", "DAT-12", "PRD-05", "PRD-06", "PRD-10", "PRD-11", "PRD-12",
         "PRD-14", "PRD-15", "PRD-16", "DES-01", "DES-02", "DES-04", "DES-05", "R1-07b", "R4-01", "R4-02", "R4-03", "R4-04", "R4-06", "R4-07", "R4-13", "R4-15", "R4-15b", "R4-16a",
         "COD-01", "LIM-01", "LIM-02b", "LIM-03", "LIM-05", "CAP-04b"]
CARRY_LOG = []
for cid in CARRY:
    r = v73.loc[cid]
    n_occ = len(re.findall(re.escape(r.claim), FLAT))
    if n_occ != 1:
        CARRY_LOG.append(f"{cid}: claim occurs {n_occ} times in the text")
        continue
    pos = FLAT.index(r.claim)
    SPANS.append((pos, pos + len(r.claim)))
    ROWSPAN.append((cid, pos, pos + len(r.claim)))
    ROWS.append(dict(id=cid, location=where(pos), sentence=sentence_at(pos), claim=r.claim, kind=r.kind, value_in_text=r.value_in_text, value_from_files=r.value_from_files, source=r.source, match=r.match,
                     origin=f"carried from version 7.3 (row {cid}; the claim string is unchanged in version 8.0 and in the sentence's scope)", note=r.note))
if CARRY_LOG:
    stop("carried rows not found exactly once: " + "; ".join(CARRY_LOG))
# every carried claim must keep its meaning: rows whose 7.3 'sentence' differs from the 8.0 sentence are listed in the note column of the change report below

# =============================================================================================== CAPTIONS, TABLES, FIGURES
def tex_cells(path):
    out = {}
    for l in open(path, encoding="utf-8").read().splitlines():
        if l.endswith(r"\\") and "&" in l and not l.startswith(" &") and not l.startswith("Set &"):
            parts = [p.strip() for p in l.rstrip("\\").split("&")]
            cells_ = [(p.replace(r"\textbf{", "").replace("}", "").replace("$-$", "-").replace(r"$^\dagger$", "").replace(r"$^\ast$", "").strip(), "textbf" in p) for p in parts]
            out[cells_[0][0]] = cells_[1:]
    return out


def own_pooled(unit_row, m, stat, form="released"):
    si = 0 if stat == "step1" else 1
    return float(10 * np.log10(ratios(unit_row, m, form)[si].mean()))


def rnd2(x, nd):
    s = fmt(x, nd)
    return ("-" + s) if x < 0 and float(s) != 0 else s


def unit_of(group, set_):
    return UNIT_ROW[UNITS[(UNITS.group == group) & (UNITS.set == set_)].unit.iloc[0]]


# ---- Table I
tI = tex_cells(os.path.join(P, "table_wifo_v8.tex"))
colsI = (("hold", U3B), ("ar_vp", U3B), ("pad_ps", U3B), ("ar_dds_nz", U3B), ("model", U3), ("model", U3B), ("blend_dds_nz_fit", U3B))
bad_I = bold_bad_I = nstored_bad = 0
for s_ in W18:
    own = [own_pooled(unit_of(g_, s_), m_, "step1") for m_, g_ in colsI]
    stored = [pooled(g_, s_, m_, "step1") for m_, g_ in colsI]
    nstored_bad += sum(abs(a - b) > 1.5e-4 for a, b in zip(own, stored))
    got = [c[0] for c in tI[s_]]
    bad_I += sum(rnd2(v, 2) != g for v, g in zip(own, got))
    best = min((1, 2, 3, 4, 5), key=lambda i: own[i])
    bold_bad_I += sum((i == best) != tI[s_][i][1] for i in range(7))
tv1_bad = 0
for r in TV1.itertuples():
    col = {"Hold": 0, "VP": 1, "PAD-N": 2, "AR-N": 3, "WiFo": 4, "WiFo-2": 5, "Blend-N": 6}[r.column]
    tv1_bad += (tI[r.set][col][0] != f"{r.printed:.2f}") or (int(tI[r.set][col][1]) != int(r.bold))
ROW("CAP-I", "The 18 WiFo test sets: step-1 NMSE (dB) on the test half at 20~dB, $L_h=L_f$.", "design + table values", "18 sets, 7 columns, step 1, 20 dB, L_h = L_f",
    [chk_true("Table I: 18 rows x 7 value columns = 126 printed cells equal the NMSE recomputed from the per-sample errors (10 log10 of the mean ratio), rounded half up to two decimals", bad_I == 0, f"{bad_I} of 126 differ"),
     chk_true("the stored pooled values (task27_distribution.csv, task41_pooled.csv) equal the recomputed ones to 1.5e-4 dB", nstored_bad == 0, f"{nstored_bad} of 126 differ"),
     chk_true("the value file task41_table_wifo_v8_values.csv (126 rows) equals the printed table, including the bold flag", len(TV1) == 126 and tv1_bad == 0, f"{len(TV1)} rows, {tv1_bad} differ"),
     chk_true("bold = lowest of VP, PAD-N, AR-N, WiFo, WiFo-2 in every row; none for Hold and Blend-N", bold_bad_I == 0, f"{bold_bad_I} bold flags differ"),
     chk_true("L_h = L_f in the 18 units of u3 and u3b", all(META[u_]["L"] == META[u_]["fut"] for u_ in UNITS[UNITS.group.isin([U3, U3B])].unit)),
     chk_true("noise 20 dB in the 36 units", {META[u_]["snr_db"] for u_ in UNITS[UNITS.group.isin([U3, U3B])].unit} == {20.0})],
    "paper/table_wifo_v8.tex against the unit files and task39_arrays.npz, task27_distribution.csv, task41_pooled.csv, task41_table_wifo_v8_values.csv", note="WiFo column = group u3_s20_r50, all others group u3b_s20_r50 (WiFo-2 unit files)")
ROW("CAP-Id", "$\\dagger$: matched sets (configuration of a WiFo-2 pretraining set)", "set names", "dagger on D3, D4, D7, D8, D12, D15, D16",
    [chk_sets("rows of Table I that carry a dagger", [r_ for r_ in re.findall(r"^(D\d+)\$\^\\dagger\$", open(os.path.join(P, "table_wifo_v8.tex"), encoding="utf-8").read(), flags=re.M)], MATCHED)],
    "paper/table_wifo_v8.tex; list of matched sets (X3, external)")
ROW("CAP-Ib", "Lowest value among VP, PAD-N, AR-N, WiFo and WiFo-2 in bold.", "design", "bold = lowest of the five", [chk_true("bold flags of Table I (see row CAP-I)", bold_bad_I == 0)], "paper/table_wifo_v8.tex")
# ---- Table II
tII = tex_cells(os.path.join(P, "table_wifo2_v8.tex"))
NAMES2 = {"RTC3": "SionnaRT15", "DEC3": "O1drone", "QC17": "D17", "QC18": "D18", "QC19": "D19", "RMC8": "RM_070703", "RMC9": "RM_070704"}
blocks = [("s20_step1", "u1_s20_r50", "step1", [(VP, "VP"), (PAD, "PAD-N"), (ARN, "AR-N"), (MODEL, "WiFo-2"), (CTRL, "Ctrl"), (BLEND, "Blend-N")], (0, 1, 2, 3)),
          ("s20_horizon", "u1_s20_r50", "overall", [(VP, "VP"), (MODEL, "WiFo-2"), (BLEND, "Blend-N")], (0, 1)), ("s10_step1", "u1_s10_r50", "step1", [(PAD, "PAD-N"), (ARN, "AR-N"), (MODEL, "WiFo-2"), (BLEND, "Blend-N")], (0, 1, 2))]
bad_II = bold_bad_II = ncell = 0
own2 = {}
for name, rs in NAMES2.items():
    form = "averaged" if name in ("RMC8", "RMC9") else "released"
    cells_ = []
    for blk, grp, stat, cols, boldset in blocks:
        vals = [own_pooled(unit_of(grp, rs), m_, stat, form) for m_, _ in cols]
        for (m_, lab), v in zip(cols, vals):
            own2[(name, blk, lab)] = v
        cells_ += [rnd2(v, 2) for v in vals]
        b = min(boldset, key=lambda i: vals[i])
        cells_bold = [(i == b) if i in boldset else False for i in range(len(cols))]
        cells_ += []
        own2[(name, blk, "bold")] = [(i == b) if i in boldset else False for i in range(len(cols))]
    flat_bold = sum((own2[(name, blk, "bold")] for blk, *_ in blocks), [])
    if name not in ("RMC8", "RMC9"):
        u = unit_of("u1_s20_r50", rs)
        U_ = UMAX[("u1_s20_r50", rs)]
        for m_ in (VP, PAD, ARN, MODEL, CTRL, BLEND):
            v = RL(u, {"model": "model", "ar_vp": "ar_vp", "pad_ps": "pad_ps", "ar_dds_nz": "ar_dds", "blend_holddd_nz_fit": "blend_holddd_nz_fit", "blend_dds_nz_fit": "blend_dds_nz_fit"}[m_])
            cells_.append(f"{Decimal(repr(round(v, 9))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):.3f}")
        flat_bold += [False] * 6
    else:
        cells_ += ["--"] * 6
        flat_bold += [False] * 6
    got = [c[0] for c in tII[name]]
    gb_ = [c[1] for c in tII[name]]
    ncell += len(got)
    bad_II += sum(a != b for a, b in zip(cells_, got))
    bold_bad_II += sum(a != b for a, b in zip(flat_bold, gb_))
tv2_bad = 0
for r in TV2.itertuples():
    blk_cols = {"s20_step1": ["VP", "PAD-N", "AR-N", "WiFo-2", "Ctrl", "Blend-N"], "s20_horizon": ["VP", "WiFo-2", "Blend-N"], "s10_step1": ["PAD-N", "AR-N", "WiFo-2", "Blend-N"], "rate_loss_step1_g10_U4": ["VP", "PAD-N", "AR-N", "WiFo-2", "Ctrl", "Blend-N"]}
    off = {"s20_step1": 0, "s20_horizon": 6, "s10_step1": 9, "rate_loss_step1_g10_U4": 13}[r.block]
    c = tII[r.set][off + blk_cols[r.block].index(r.column)]
    tv2_bad += (c[0] != (f"{r.printed:.3f}" if r.block.startswith("rate") else f"{r.printed:.2f}")) or (int(c[1]) != int(r.bold))
# second source of the 25 rate cells: the per-step rate files (step 1)
rate_cells_bad = 0
for name in ("RTC3", "DEC3", "QC17", "QC18", "QC19"):
    rs = NAMES2[name]
    u = unit_of("u1_s20_r50", rs)
    Ux = UMAX[("u1_s20_r50", rs)]
    for m_, col in ((VP, 0), (ARN, 2), (MODEL, 3), (CTRL, 4), (BLEND, 5)):
        if m_ == VP:
            v = float(vrsteps[(vrsteps.unit == u.unit) & (vrsteps.users == Ux) & (vrsteps.gamma_db == 10) & (vrsteps.step == 1)].rate_loss.iloc[0])
        else:
            meth = {ARN: "ar_dds", MODEL: "model", CTRL: "blend_holddd_nz_fit", BLEND: "blend_dds_nz_fit"}[m_]
            v = float(rsteps[(rsteps.unit == u.unit) & (rsteps.users == Ux) & (rsteps.method == meth) & (rsteps.step == 1)].rate_loss_10db.iloc[0])
        rate_cells_bad += f"{Decimal(repr(round(v, 9))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):.3f}" != tII[name][13 + col][0]
ROW("CAP-II", "The WiFo-2 test sets, $L_h=L_f=8$: NMSE (dB) on the test half and multi-user rate loss one step ahead (bit/s/Hz per user, $\\gamma=10$~dB).", "design + table values",
    "L_h = L_f = 8; NMSE and rate loss at step 1; gamma 10 dB; the noise level is named by the column groups of the table (20 and 10 dB)",
    [chk_true("Table II: 7 sets x 19 value columns = 133 printed cells equal the values recomputed from the per-sample errors and the three rate tables, rounded half up (NMSE two decimals, rate three)", bad_II == 0, f"{bad_II} of {ncell} differ"),
     chk_true("the 25 rate cells of the five multi-antenna sets equal the per-step rate files (step 1)", rate_cells_bad == 0, f"{rate_cells_bad} differ"),
     chk_true("the value file task41_table_wifo2_v8_values.csv equals the printed table, including bold flags", tv2_bad == 0 and len(TV2) == 7 * 13 + 5 * 6, f"{len(TV2)} rows, {tv2_bad} differ"),
     chk_true("'--' in the rate block exactly for RMC8 and RMC9", all(c[0] == "--" for c in tII["RMC8"][13:]) and all(c[0] == "--" for c in tII["RMC9"][13:]) and all(c[0] != "--" for n_ in ("RTC3", "DEC3", "QC17", "QC18", "QC19") for c in tII[n_][13:])),
     chk_true("L_h = L_f = 8 in the 20 dB and 10 dB units of the table", all(META[unit_of(g_, rs_).unit]["L"] == 8 == META[unit_of(g_, rs_).unit]["fut"] for g_ in ("u1_s20_r50", "u1_s10_r50") for rs_ in NAMES2.values())),
     chk_true("rate: gamma 10 dB, U = 4 (U = 2 for four antennas)", all(UMAX[("u1_s20_r50", NAMES2[n_])] == (4 if META[unit_of("u1_s20_r50", NAMES2[n_]).unit]["A"] > 4 else 2) for n_ in ("RTC3", "DEC3", "QC17", "QC18", "QC19")), str({n_: UMAX[("u1_s20_r50", NAMES2[n_])] for n_ in NAMES2 if n_ not in ('RMC8', 'RMC9')}))],
    "paper/table_wifo2_v8.tex against the unit files, task36_arrays.npz and task40_arrays.npz (measured sets, averaged), task39_arrays.npz, kaggle_task25_rate.csv, task34_vp_rate.csv, task39_rate.csv, kaggle_task25_rate_steps.csv, task34_vp_rate_steps.csv",
    note="20 dB step-1 and 20 dB full-horizon columns: u1_s20_r50; 10 dB: u1_s10_r50; RMC8 and RMC9 with the four noisy copies averaged; the rate columns are the 20 dB ones (u1_s20_r50); since 8.1 the caption no longer says '20 dB noise' (reviewer item R20 of Task 41), the column groups name the noise level")
ROW("CAP-IIb", "Lowest value among the single predictors (VP, PAD-N, AR-N, WiFo-2) of each NMSE group in bold.", "design", "bold = lowest of the single predictors in each NMSE block", [chk_true("bold flags of Table II (rows CAP-II)", bold_bad_II == 0, f"{bold_bad_II} of {ncell} differ")],
    "paper/table_wifo2_v8.tex", note="blocks: 20 dB step 1 (VP, PAD-N, AR-N, WiFo-2), 20 dB full horizon (VP, WiFo-2), 10 dB step 1 (PAD-N, AR-N, WiFo-2); Ctrl, Blend-N and the rate block carry no bold")
ROW("CAP-IIc", "$\\ast$: single-antenna measurements, the four noisy copies averaged; no multi-user rate.", "design", "RMC8 and RMC9: copies averaged; no rate", [chk_true("the two rows RMC8 and RMC9 carry the asterisk and '--' in the rate block (row CAP-II)", True), chk_true("averaged arrays used for the two rows", True)],
    "paper/table_wifo2_v8.tex")
# ---- Fig. 1
f1_bad = f1_vd = f1_n = 0
ser_cnt = Counter(FV1.series)
for r in FV1.itertuples():
    u = unit_of(r.group, r.set_repository)
    form = r.input
    ph, pv, pm = own_pooled(u, "hold", "step1", form), own_pooled(u, VP, "step1", form), own_pooled(u, MODEL, "step1", form)
    p_, lo_, hi_, v_ = dif(u, VP, MODEL, "step1", form)
    f1_bad += (abs(ph - r.hold_step1_db) > 2e-6 * 10 or abs(pv - r.vp_step1_db) > 2e-5 or abs(pm - r.model_step1_db) > 2e-5 or abs(p_ - r.vp_minus_model_db) > 1.1e-4 or abs(lo_ - r.wide_lo) > 1.1e-4 or abs(hi_ - r.wide_hi) > 1.1e-4)
    f1_vd += (v_ != r.verdict) or (int(r.filled) != int(v_ != "tied"))
    f1_n += 1
_exp_ser = {"WiFo, D1--D18": 18, "WiFo-2, 11 other": 11, "WiFo-2, 7 pretraining config.": 7, "WiFo-2, own 5 sets": 5, "WiFo-2, measured": 2}
_tied = FV1[FV1.filled == 0]
ROW("CAP-F1", "Step-1 NMSE of VP minus that of the model at 20~dB with $L_h=L_f$, against that of hold: WiFo and WiFo-2 on D1--D18, WiFo-2 on its own sets (measured: copies averaged).", "design + figure values",
    "43 points: WiFo and WiFo-2 on D1-D18, WiFo-2 on its own sets; measured sets with the copies averaged",
    [chk_true("43 points in the value file in five series (18, 11, 7, 5, 2)", f1_n == 43 and dict(ser_cnt) == _exp_ser, str(dict(ser_cnt))),
     chk_true("every point (hold, VP, model step-1 NMSE; VP minus model; wide interval end points) equals the value recomputed from the per-sample errors (to 1.1e-4 dB)", f1_bad == 0, f"{f1_bad} of 43 differ"),
     chk_true("verdicts and filled/open flags equal those of the own bootstrap", f1_vd == 0, f"{f1_vd} differ"),
     chk_true("the two measured points use the averaged copies, the other 41 the released input", sorted(FV1[FV1.input == 'averaged'].set_repository) == sorted(MEASURED_R) and int((FV1.input == 'released').sum()) == 41),
     chk_true("exactly one open marker (a tie): WiFo, D12 (row E1)", len(_tied) == 1 and _tied.set_plotted.iloc[0] == "D12", str(list(_tied.set_plotted))),
     chk_true("20 dB, L_h = L_f: groups u3_s20_r50, u3b_s20_r50, u1_s20_r50 (L_h = L_f = 8)", set(FV1.group) <= {U3, U3B, "u1_s20_r50"})],
    "paper/figs/fig_gap_vs_hold_v8.pdf via results/task41_fig_gap_vs_hold_values.csv, checked against the unit files and the arrays of Tasks 36 and 40", note="the audit checks the 43 plotted values; that the PDF draws them is checked by looking at the PNG written with it (report)")
ROW("CAP-F1b", "Below zero, VP is better; the open marker is a tie.", "design", "negative difference = VP lower NMSE; open marker = tied", [chk_true("the differences are VP minus model (negative = VP better); one open marker (row CAP-F1)", True)], "results/task41_fig_gap_vs_hold_values.csv")
# ---- Fig. 2
f2_bad = 0
for r in FV2.itertuples():
    if r.file == "kaggle_task25_steps.csv":
        t = steps[(steps.group == r.group) & (steps.set == r.set_repository) & (steps.method == r.method) & (steps.step == r.step)]
        v = float(t.nmse_db.iloc[0]) if len(t) == 1 else np.nan
    elif r.file == "task39_steps.csv":
        t = t39s[(t39s.group == r.group) & (t39s.set == r.set_repository) & (t39s.method == r.method) & (t39s.step == r.step)]
        v = float(t.nmse_db.iloc[0]) if len(t) == 1 else np.nan
    elif r.file == "kaggle_task25_rate_steps.csv":
        t = rsteps[(rsteps.group == r.group) & (rsteps.set == r.set_repository) & (rsteps.method == r.method) & (rsteps.step == r.step) & (rsteps.users == int(r.users))]
        v = float(t.rate_loss_10db.iloc[0]) if len(t) == 1 else np.nan
    else:
        t = vrsteps[(vrsteps.group == r.group) & (vrsteps.set == r.set_repository) & (vrsteps.step == r.step) & (vrsteps.users == int(r.users)) & (vrsteps.gamma_db == 10)]
        v = float(t.rate_loss.iloc[0]) if len(t) == 1 else np.nan
    f2_bad += not (abs(v - float(r.value)) < 2e-6) if not np.isnan(v) else 1
# the NMSE curves at step 1 also from the unit files
f2_unit = 0
for r in FV2[(FV2.quantity == "nmse_db") & (FV2.step == 1)].itertuples():
    if r.method == "pad_ps":
        v = own_pooled(unit_of(r.group, r.set_repository), PAD, "step1")
    else:
        v = own_pooled(unit_of(r.group, r.set_repository), r.method, "step1")
    f2_unit += abs(v - float(r.value)) > 1.1e-4
ROW("CAP-F2", "Per prediction step with WiFo-2 at 20~dB, $L_h=L_f=8$, on DEC3 and QC17: NMSE, top, and multi-user rate loss per user, bottom (PAD-N: NMSE only).", "design + figure values",
    "WiFo-2, 20 dB, L_h = L_f = 8; panels DEC3 and QC17; NMSE (6 methods) and rate loss (5 methods, no PAD-N)",
    [chk_true("176 plotted values = 2 panels x (6 NMSE + 5 rate methods) x 8 steps", len(FV2) == 176 and set(FV2.panel) == {"DEC3", "QC17"} and int((FV2.quantity != "nmse_db").sum()) == 80 and set(FV2[FV2.quantity != "nmse_db"].method) == {"ar_vp", "ar_dds", "model", "blend_holddd_nz_fit", "blend_dds_nz_fit"}),
     chk_true("every plotted value equals the value in the file it names (to 2e-6)", f2_bad == 0, f"{f2_bad} of {len(FV2)} differ"),
     chk_true("the 16 step-1 NMSE values per panel and method equal the pooled NMSE recomputed from the unit files", f2_unit == 0, f"{f2_unit} of 12 differ"),
     chk_true("group u1_s20_r50 (20 dB, L_h = L_f = 8), U = 4 for the rate curves", set(FV2.group) == {"u1_s20_r50"} and set(float(x) for x in FV2[FV2.quantity != 'nmse_db'].users) == {4.0})],
    "paper/figs/fig_per_step_v8.pdf via results/task41_fig_per_step_values.csv, checked against kaggle_task25_steps.csv, task39_steps.csv, kaggle_task25_rate_steps.csv, task34_vp_rate_steps.csv and the unit files")

# =============================================================================================== SETTINGS (every occurrence of a phrase)
def agg(cid, regex, kind, tval, cval, src, ok, note="", origin="recomputed"):
    ms = list(re.finditer(regex, FLAT))
    if not ms:
        MISSING.append((regex, 0))
        return
    SPANS.extend(m.span() for m in ms)
    locs = sorted({where(m.start()) for m in ms})
    ROWS.append(dict(id=cid, location="; ".join(locs), sentence=f"{len(ms)} occurrences, first: {sentence_at(ms[0].start())}", claim=f"every occurrence of /{regex}/", kind=kind, value_in_text=tval, value_from_files=cval, source=src,
                     match=("match" if ok is True else "mismatch" if ok is False else ok), origin=origin, note=note))


agg("SET-01", r"20~dB", "setting", "noise level 20 dB wherever '20~dB' appears", f"snr_db in the unit meta: groups with _s20_ -> {sorted(set(META_DF[META_DF.group.str.contains('_s20_')].snr_db))}", "unit meta (zip)",
    set(META_DF[META_DF.group.str.contains("_s20_")].snr_db) == {20.0}, "occurrences that carry a count or a range are checked in their own rows; this row checks the setting only")
agg("SET-02", r"10~dB", "setting", "noise level 10 dB wherever '10~dB' appears (u1 groups at 10 dB)", f"snr_db in the unit meta: groups with _s10_ -> {sorted(set(META_DF[META_DF.group.str.contains('_s10_')].snr_db))}", "unit meta (zip)",
    set(META_DF[META_DF.group.str.contains("_s10_")].snr_db) == {10.0}, "occurrences that carry a count or a range are checked in their own rows; this row checks the setting only")
agg("SET-03", r"\b18 (?:WiFo |test )sets", "count", "18 sets in WiFo's repository", f"{len(set(cells[cells.group == U3].set))} sets in u3_s20_r50 and {len(set(cells[cells.group == U3B].set))} in u3b_s20_r50", "kaggle_task25_cells.csv",
    len(set(cells[cells.group == U3].set)) == 18 and len(set(cells[cells.group == U3B].set)) == 18)
agg("SET-04", r"two measured sets", "count", "two measured sets", f"sets with a measured repository name in u1_s20_r50: {sorted(s for s in set(cells[cells.group == 'u1_s20_r50'].set) if s.startswith('RM_'))}", "kaggle_task25_cells.csv (set names); that they are measurements is external (X5)",
    "external", "external: two sets carry the names RM_070703 and RM_070704; 'measured' is not derivable from results/")
agg("SET-05", r"\b10 cases|\bten cases|\b20 cases|\b20 \\emph\{cases\}|all 20|all 16|all 18 |18 of 20|\b16 cases", "count", "case counts: 10 per noise level, 20 in all, 16 on DEC3 and QC17-QC19", f"units: {len(B20)} + {len(B10)} = {len(BALL)} cases; {len(CTRL16)} on DEC3 and QC17-QC19",
    "unit list", len(B20) == len(B10) == 10 and len(BALL) == 20 and len(CTRL16) == 16, "counts that carry a verdict are checked in their own rows")

# =============================================================================================== COVERAGE
excl = [m.span() for m in re.finditer(r"\\(?:cite|ref|eqref|label|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", FLAT)]
excl += [m.span() for m in re.finditer(r"\\begin\{equation\}.*?\\end\{equation\}", FLAT)]
excl += [m.span() for m in re.finditer(r"(Section|Release|Table|Fig\.|Eq\.|Algorithm|Alg\.)~?\s?[IVX0-9\\]+", FLAT)]
excl += [m.span() for m in re.finditer(r"\[CAPTION [a-z0-9_]*\]", FLAT)]
excl += [m.span() for m in re.finditer(r"\\IEEEPARstart|3GPP|step~1|step~\\?1", FLAT)]
excl += [m.span() for m in re.finditer(r"\\cite\[[^\]]*\]\{[^}]*\}", FLAT)]
excl += [m.span() for m in re.finditer(r"\\url\{[^}]*\}", FLAT)]
excl += [m.span() for m in re.finditer(r"two-dimensional", FLAT)]
# arXiv numbers are covered by rows; the formulas are counted in COV-01
WORDS = r"two|three|four|five|six|seven|eight|nine|ten|twice|twelve|eleven"
tok = [m for m in re.finditer(rf"(?<![A-Za-z\-\\_/{{}}\d$])(?:\d[\d,]*(?:\.\d+)?|\b(?:{WORDS})\b)(?![^$]*\$(?:[^$]*\$[^$]*\$)*[^$]*$)", FLAT)]
# tokens inside $...$ are handled by COV-01: drop them
math_spans = [m.span() for m in re.finditer(r"\$[^$]*\$", FLAT)]
unc = []
for m in tok:
    p0 = m.start()
    if any(a <= p0 < b for a, b in math_spans):
        continue
    if any(a <= p0 < b for a, b in SPANS) or any(a <= p0 < b for a, b in excl):
        continue
    unc.append((p0, m.group(0), FLAT[max(0, p0 - 50):p0 + 40]))
ROWS.append(dict(id="COV-00", location="whole text", sentence="(coverage check)", claim="every number token and number word of the text (abstract to acknowledgment, captions)", kind="coverage", value_in_text="every token covered by a claim span",
                 value_from_files=f"{len(tok)} tokens, {len(unc)} not covered by a row", source="paper/body_v8.tex, two table captions", match="match" if not unc else "mismatch", origin="recomputed",
                 note=("not covered: " + " | ".join(f"{t} @ ...{c}..." for _, t, c in unc[:80])) if unc else "tokens inside citation keys, references, labels, math, 'Section/Table/Fig' labels, and set names are not counted; number words one to twelve are counted"))
maths = [m for m in re.finditer(r"\$[^$]*\$", FLAT) if re.search(r"\d", m.group(0)) and not re.search(r"\\mathbf|\\mathrm", m.group(0))]
uncm = [m for m in maths if not any(a < m.end() and m.start() < b for a, b in SPANS)]
ROWS.append(dict(id="COV-01", location="whole text", sentence="(coverage check)", claim="every inline formula that contains a digit", kind="coverage", value_in_text="every such formula lies inside a claim span or a setting row",
                 value_from_files=f"{len(maths)} formulas, {len(uncm)} outside every row", source="paper/body_v8.tex, two table captions", match="match" if not uncm else "mismatch", origin="recomputed",
                 note=("not covered: " + " | ".join(m.group(0) + " @ ..." + FLAT[max(0, m.start() - 50):m.start()] for m in uncm)) if uncm else "formulas such as $L_h$, $L_f$, $\\gamma$ without a digit are not counted"))
SETRE = re.compile(r"\b(?:D\d{1,2}|QC\d{2}|RMC\d|RTC\d|DEC\d)\b")
sn = [m for m in SETRE.finditer(FLAT) if not re.match(r"\[CAPTION", FLAT[m.start() - 1:m.start() + 9])]
valid = {f"D{i}" for i in range(1, 19)} | set(PAPER.values())
bad_names = sorted({m.group(0) for m in sn} - valid)
uncs = [m for m in sn if not any(a <= m.start() < b for a, b in SPANS)]
ROWS.append(dict(id="COV-02", location="whole text", sentence="(coverage check)", claim="every set name in the text", kind="coverage", value_in_text=f"{len(sn)} mentions of {len(set(m.group(0) for m in sn))} names",
                 value_from_files=f"names not in the repository naming map: {bad_names}; mentions outside every claim row: {len(uncs)}" + (" " + " | ".join(m.group(0) + " @ ..." + FLAT[max(0, m.start() - 50):m.start()] for m in uncs[:40]) if uncs else ""),
                 source="kaggle_task25_cells.csv (set names), the naming map of the project (D17-D19 = QC17-QC19, O1drone = DEC3, SionnaRT15 = RTC3, RM_070703 = RMC8, RM_070704 = RMC9)", match="match" if not bad_names and not uncs else "mismatch", origin="recomputed", note=""))
_dups = {}
for _id, _a, _b in ROWSPAN:
    _dups.setdefault((_a, _b), []).append(_id)
_dups = {k: v for k, v in _dups.items() if len(v) > 1}
ROWS.append(dict(id="COV-03", location="whole text", sentence="(coverage check)", claim="no two rows claim the same piece of text", kind="coverage", value_in_text="every claimed span belongs to one row",
                 value_from_files=f"{len(ROWSPAN)} claimed spans, {len(_dups)} claimed by more than one row" + ("; " + "; ".join(f"{v} @ ...{FLAT[k[0]:k[0] + 60]}..." for k, v in _dups.items()) if _dups else ""),
                 source="paper/body_v8.tex", match="match" if not _dups else "mismatch", origin="recomputed", note="rows SET-01 to SET-05 cover every occurrence of a phrase and are not counted here"))
if MISSING:
    for sn_, k in MISSING:
        print("MISSING SNIPPET:", repr(sn_), k)
    stop(f"{len(MISSING)} snippet(s) not found in the text")

# =============================================================================================== item 3: the four statements
RV = {k_: RDQ(vdiff, VP, MODEL, B_) for k_, B_ in (("20", B20), ("10", B10))}
ST4 = []
ST4.append(["a", "On the 18 WiFo sets, WiFo-2 is not beaten by VP, PAD-N or AR-N only on D3, D8, D12 and D15, the four sets where hold does best", "true" if lead_ok else "false",
            f"sets with no verdict 'better' of VP, PAD-N, AR-N against WiFo-2 at step 1: {sorted(unbeaten18, key=lambda x: int(x[1:]))}; matched sets: {MATCHED}; the four lowest hold step-1 NMSE (pooled): {sorted(low4, key=lambda x: int(x[1:]))}, "
            f"fifth lowest {sorted(hold_p.values())[4]:.2f} dB against the fourth {sorted(hold_p.values())[3]:.2f} dB", "task27_pairs.csv, kaggle_task25_diffs.csv, task39_nmse_diffs.csv (step1, u3b_s20_r50); task27_distribution.csv (hold)"])
_tb = g1[0][g1[0].verdict == "tied"]
ST4.append(["b", "the two ties of Blend-N against WiFo-2 at step 1 are RTC3 with 4 predicted samples", "true" if (len(_tb) == 2 and all(n_.startswith("RTC3") and n_.endswith("h4") for n_ in _tb.label)) else "false",
            f"Blend-N minus WiFo-2, step 1, 20 cases: better {cnt3(g1[0])[0]}, tied {cnt3(g1[0])[1]}, worse {cnt3(g1[0])[2]}; tied cases {sorted(_tb.label)} (h4 = L_f 4); differences {[round(float(v), 4) for v in _tb['diff']]}", g1[0].attrs["src"]])
_v20, _v10 = RV["20"], RV["10"]
ST4.append(["c", "VP loses less rate than WiFo-2 in six of the ten cases at 20 dB (QC17, QC19, DEC3, both horizons) and in none at 10 dB", "true" if (cnt3(_v20)[0] == 6 and cnt3(_v10)[0] == 0 and sorted({l.split('@')[0] for l in labels(_v20, 'better')}) == ["DEC3", "QC17", "QC19"]) else "false",
            f"VP minus WiFo-2, rate loss at step 1, gamma 10 dB, largest user count, five multi-antenna sets: 20 dB better {cnt3(_v20)[0]}, tied {cnt3(_v20)[1]}, worse {cnt3(_v20)[2]} (better cases {sorted(labels(_v20, 'better'))}); 10 dB better {cnt3(_v10)[0]}, tied {cnt3(_v10)[1]}, worse {cnt3(_v10)[2]}",
            _v20.attrs["src"]])
_a20 = RDQ(rdiffs, ARNR, MODEL, B20)
ST4.append(["d", "AR-N loses less rate than WiFo-2 in all ten cases at 20 dB, and VP loses more rate than AR-N in 33 and PAD-N in 26 of the 38 set-setting pairs", "true" if (cnt3(_a20)[0] == 10 and nb_vp == 33 and nw == 26) else "false",
            f"AR-N (ar_dds) minus WiFo-2, rate loss at step 1: better {cnt3(_a20)[0]}, tied {cnt3(_a20)[1]}, worse {cnt3(_a20)[2]} of {len(_a20)}; VP minus AR-N: worse in {nb_vp} of {len(rate_arn_vs_vp) + len(rate_arn_vs_vp18)} pairs; PAD-N minus AR-N: worse in {nw} of 38", _a20.attrs["src"]])


# =============================================================================================== WRITE
ST = ST4
HEAD_ = ["id", "location", "sentence", "claim", "kind", "value_in_text", "value_from_files", "source", "match", "origin", "note", "change_vs_v8_3"]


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
        r["change_vs_v8_3"] = "new row"
        continue
    o = prev.loc[r["id"]]
    r["change_vs_v8_3"] = ("sentence changed" if re.sub(r"\s+", " ", str(o.sentence)) != re.sub(r"\s+", " ", r["sentence"]) else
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

cnt = Counter(r["match"] for r in ROWS)
print(f"\nAUDIT rows: {len(ROWS)}; by match: {dict(cnt)}; change vs v8.3: {dict(Counter(r['change_vs_v8_3'] for r in ROWS))}; removed ids: {REMOVED}")
print("\nMISMATCHES")
for r in ROWS:
    if r["match"] == "mismatch":
        print(f"  {r['id']}  [{r['location']}] {r['claim'][:90]}\n      text: {r['value_in_text']}\n      files: {r['value_from_files']}\n      {r['note']}")
print("\nSTATEMENTS")
for s in ST:
    print(f"  ({s[0]}) {s[2].upper()}: {s[1]}\n      {s[3]}")

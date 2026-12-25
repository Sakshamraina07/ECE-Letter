"""Task 37: every number that is new or changed in version 7.0 of the letter, recomputed from stored files. CPU only, no model, no download.

Why: a third independent review found that the two measured sets (RM_070703 = RMC8, RM_070704 = RMC9) are single-antenna links stored as
four identical antennas. Version 7.0 therefore leaves them out of the multi-user rate, adds the NMSE with the four noisy copies averaged
(Task 36), gives the per-step counts of vector Prony against the models, and compares Blend-N with vector Prony.

Inputs (all inside the repository):
  kaggle/task25_outputs.zip                      per-sample arrays of Task 25 (78 unit files)
  results/kaggle_task25_steps.csv, _rate.csv, _rate_diffs.csv, _sgcs.csv, _ext_orders.csv, results/task27_pairs.csv, results/task27_distribution.csv
  results/task34_vp_rate.csv, task34_vp_rate_diffs.csv, task34_vp_sgcs.csv           (Task 34: rate and SGCS of vector Prony)
  results/task36_nmse.csv, task36_diffs.csv, task36_antenna_copies.csv, task36_released_check.csv   (Task 36: measured sets)
  results/task34_vp_groups.npz, results/task36_arrays.npz        per-group and per-sample arrays behind the Task 34 and Task 36 tables
  results/task38_checks.csv, task38_nmse.csv, task38_nmse_diffs.csv, task38_rate_diffs.csv, task38_arrays.npz   (Task 38: VP with truncation)

Output: results/task37_numbers.csv with the columns key, value, detail. The script refuses to overwrite it.
The NMSE verdicts it computes itself use the procedure of task27_numbers.py (per-sample ratios, paired bootstrap and circular block bootstrap
with blocks of 50, 2,000 resamples, seed 1234, the wider 95% interval); before anything else it must reproduce every "ar_vp - model" row of
results/task27_pairs.csv. Section 7b holds two robustness checks that the letter does not use. Sections 8 and 9 recompute the tables of Task 36 and Task 34 from their array files and stop on any difference.

Usage: python task37_numbers.py            (from the repository root)
"""
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task15b_core as t15          # noqa: E402

R = os.path.join(HERE, "results")
ZIP = os.path.join(HERE, "kaggle", "task25_outputs.zip")
OUT = os.path.join(R, "task37_numbers.csv")
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
MEASURED = ["RM_070703", "RM_070704"]
G_W2 = ["u1_s20_r50", "u1_s20_r25", "u1_s10_r50", "u1_s10_r25"]
G_W2_20 = ["u1_s20_r50", "u1_s20_r25"]
G_W2_10 = ["u1_s10_r50", "u1_s10_r25"]
G_W1C = ["u1c_s20_r50", "u1c_s20_r25"]
ARN, BLEND, CTRL, GAIN = "ar_dds_nz", "blend_dds_nz_fit", "blend_holddd_nz_fit", "model_gain_fit"

rows = []


def stop(msg):
    print("STOP:", msg)
    sys.exit(1)


def put(key, value, detail=""):
    rows.append((key, value, detail))
    print(f"{key:58s} {value}   {detail}")


def rd(name):
    return pd.read_csv(os.path.join(R, name))


def db(x):
    return 10.0 * np.log10(x)


def name(s):
    return PAPER.get(s, s)


def counts(v):
    v = list(v)
    return f"{v.count('better')} better, {v.count('tied')} tied, {v.count('worse')} worse"


def which(d, verdict):
    """Sets with this verdict; the paper names (QC17, ...) only in the WiFo-2 groups, because D17 and D18 of WiFo are other sets."""
    e = d[d.verdict == verdict]
    return ";".join(sorted({name(s) if g.startswith("u1") else s for s, g in zip(e.set, e.group)}, key=lambda x: (len(x), x)))


def rng(x, nd=2):
    x = np.asarray(list(x), float)
    return f"{x.min():.{nd}f} to {x.max():.{nd}f}"


if os.path.exists(OUT):
    stop(f"{OUT} exists; move it away first")
steps, rate, rdiff, sgcs, pairs = rd("kaggle_task25_steps.csv"), rd("kaggle_task25_rate.csv"), rd("kaggle_task25_rate_diffs.csv"), rd("kaggle_task25_sgcs.csv"), rd("task27_pairs.csv")
vrate, vdiff, vsgcs = rd("task34_vp_rate.csv"), rd("task34_vp_rate_diffs.csv"), rd("task34_vp_sgcs.csv")
t36n, t36d, t36c, t36k = rd("task36_nmse.csv"), rd("task36_diffs.csv"), rd("task36_antenna_copies.csv"), rd("task36_released_check.csv")
zf = zipfile.ZipFile(ZIP)
_idx = {}


def unit_ratios(unit, methods):
    a = np.load(io.BytesIO(zf.read(f"task25/units/{unit}.npz")), allow_pickle=False)
    meta = json.loads(str(a["__meta__"]))
    p1, po = np.asarray(a["pow1"], np.float64), np.asarray(a["powo"], np.float64)
    n = p1.shape[0]
    if n != meta["n_test"]:
        stop(f"{unit}: {n} test samples, meta {meta['n_test']}")
    if n not in _idx:
        _idx[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    return {m: (np.asarray(a["e1." + m], np.float64) / p1, np.asarray(a["eo." + m], np.float64) / po) for m in methods}, _idx[n]


def nmse_diff(ra, rb, idxs):
    """a minus b in dB, the wider of the paired and the block 95% interval, and the verdict; as task27_numbers.diff_values."""
    point = db(float(ra.mean())) - db(float(rb.mean()))
    ci = []
    for idx in idxs:
        d = db(ra[idx].mean(axis=1)) - db(rb[idx].mean(axis=1))
        ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
    return point, lo, hi, t15.verdict(lo, hi)


def nmse_pairs(groups, ma, mb):
    """Per unit of the groups: a minus b, step 1 and overall, with verdicts, from the unit files."""
    out = []
    for u in UNITS[UNITS.group.isin(groups)].itertuples():
        r, idxs = unit_ratios(u.unit, [ma, mb])
        for si, stat in ((0, "step1"), (1, "overall")):
            out.append((u.group, u.unit, u.set, stat) + nmse_diff(r[ma][si], r[mb][si], idxs))
    return pd.DataFrame(out, columns=["group", "unit", "set", "statistic", "diff", "lo", "hi", "verdict"])


UNITS = pairs[pairs.method_a == "ar_vp"][["group", "unit", "set"]].drop_duplicates().reset_index(drop=True)
if len(UNITS) != 78:
    stop(f"{len(UNITS)} units in task27_pairs.csv, expected 78")

# ----------------------------------------------------------------------------- 0. self-check of the verdict routine
chk = nmse_pairs(list(dict.fromkeys(UNITS.group)), "ar_vp", "model").merge(
    pairs[(pairs.method_a == "ar_vp") & (pairs.method_b == "model")], on=["unit", "statistic"], suffixes=("", "_ref"))
if len(chk) != 156:
    stop(f"self-check: {len(chk)} rows, expected 156")
worst = float((chk["diff"] - chk.a_minus_b_db).abs().max())
bad = int((chk.verdict != chk.verdict_ref).sum())
if worst > 1e-4 or bad:
    stop(f"self-check failed: largest difference {worst:.2e} dB, {bad} verdicts differ")
put("selfcheck.ar_vp_minus_model.rows", 156, f"all verdicts equal to task27_pairs.csv; largest difference {worst:.1e} dB")


def P(groups, ma, mb, stat="step1", sets=None):
    d = pairs[(pairs.group.isin(groups)) & (pairs.method_a == ma) & (pairs.method_b == mb) & (pairs.statistic == stat)]
    return d if sets is None else d[d.set.isin(sets)]


# ----------------------------------------------------------------------------- 1. per-step counts on the 18 WiFo sets (Sec. IV-A, abstract)
def step_counts(group, a="ar_vp", b="model"):
    s = steps[(steps.group == group) & (steps.method.isin([a, b]))].pivot_table(index=["set", "step"], columns="method", values="nmse_db").reset_index()
    return {int(k): (int((g[a] < g[b]).sum()), len(g)) for k, g in s.groupby("step")}


for g, lab in (("u3_s20_r50", "wifo"), ("u3b_s20_r50", "wifo2")):
    for a in ("ar_vp", ARN):
        c = step_counts(g, a)
        put(f"steps.{a}_lower_than_{lab}.18sets", " ".join(str(c[k][0]) for k in sorted(c)), "sets with the lower NMSE at steps " + " ".join(
            f"{k}(of {c[k][1]})" for k in sorted(c)))
c = step_counts("u1_s20_r50")
put("steps.ar_vp_lower_than_wifo2.own7sets.s20_r50", " ".join(str(c[k][0]) for k in sorted(c)), "steps 1 to 8 of 7 sets")

# ----------------------------------------------------------------------------- 2. the four sets where hold does best (Sec. IV-A)
h = steps[(steps.group == "u3_s20_r50") & (steps.method == "hold") & (steps.step == 1)].sort_values("nmse_db")
put("hold.step1.four_lowest_sets", ";".join(h.set[:4]), "NMSE " + " ".join(f"{x:.2f}" for x in h.nmse_db[:4]) + f"; fifth {h.set.iloc[4]} {h.nmse_db.iloc[4]:.2f}")
for g, lab in (("u3_s20_r50", "wifo"), ("u3b_s20_r50", "wifo2")):
    d = P([g], "ar_vp", "model")
    put(f"nmse.step1.ar_vp_vs_{lab}.18sets", counts(d.verdict), f"tied {which(d, 'tied')}; worse {which(d, 'worse')}")
d = pd.concat([P(["u3_s20_r50"], "ar_vp", "model"), P(["u3b_s20_r50"], "ar_vp", "model")])
put("nmse.step1.ar_vp_not_better_than_a_model.sets", ";".join(sorted(set(d[d.verdict != "better"].set), key=lambda x: int(x[1:]))), "union over WiFo and WiFo-2")

# ----------------------------------------------------------------------------- 3. WiFo on the WiFo-2 sets (Sec. IV-B)
d = P(G_W1C, "ar_vp", "model")
put("nmse.step1.ar_vp_vs_wifo.on_wifo2_sets.20dB", counts(d.verdict), f"{len(d)} cases; tied {which(d, 'tied')}")

# ----------------------------------------------------------------------------- 4. measured sets, released inputs (Sec. IV-B, IV-C; unchanged numbers)
for a, lab in (("ar_vp", "vp"), (ARN, "arn")):
    d = nmse_pairs(G_W2, a, "model")
    d = d[(d.set.isin(MEASURED)) & (d.statistic == "step1")]
    put(f"measured.released.step1.{lab}_minus_wifo2", rng(d["diff"]), counts(d.verdict) + " (Task 25 unit files)")
for a, b, lab in ((BLEND, "model", "blend_minus_wifo2"), (CTRL, "model", "ctrl_minus_wifo2"), (BLEND, CTRL, "blend_minus_ctrl")):
    d = nmse_pairs(G_W2, a, b)
    d = d[(d.set.isin(MEASURED)) & (d.statistic == "step1")]
    put(f"measured.released.step1.{lab}", rng(d["diff"]), counts(d.verdict) + " (Task 25 unit files)")

# ----------------------------------------------------------------------------- 5. measured sets, Task 36
put("task36.identical_antennas", "; ".join(f"{name(r.set)} {r.samples_with_identical_antennas} of {r.samples}" for r in t36c.itertuples()),
    "samples whose four antennas are bit-identical")
if not bool(t36c.all_identical.all()) or not bool(t36k.ok.all()):
    stop("Task 36: antennas not identical or released-input check not passed")
k_free = t36k[t36k.kind == "no model"]
k_mod = t36k[t36k.kind == "contains WiFo-2"]
put("task36.released_check.model_free.max_rel_per_sample", f"{k_free.e1_max_relative_difference_per_sample.max():.2e}", f"{len(k_free)} rows (limit 2e-6)")
put("task36.released_check.with_model.max_abs_db", f"{max(k_mod.step1_diff_db.abs().max(), k_mod.overall_diff_db.abs().max()):.4f}",
    f"{len(k_mod)} rows, CPU float32 here against GPU bfloat16 in Task 25 (limit 0.05 dB)")


def T(inp, a, b, stat="step1"):
    return t36d[(t36d.input == inp) & (t36d.method_a == a) & (t36d.method_b == b) & (t36d.statistic == stat)]


for inp in ("released", "averaged"):
    for a, b, lab in (("ar_vp", "model", "vp_minus_wifo2"), (ARN, "model", "arn_minus_wifo2"), ("hold", "model", "hold_minus_wifo2"),
                      (BLEND, "model", "blend_minus_wifo2"), (CTRL, "model", "ctrl_minus_wifo2"), (BLEND, CTRL, "blend_minus_ctrl"),
                      (GAIN, "model", "gain_minus_wifo2"), ("ar_vp", ARN, "vp_minus_arn")):
        d = T(inp, a, b)
        put(f"task36.{inp}.step1.{lab}", rng(d.a_minus_b_db), counts(d.verdict) + f" ({len(d)} cases)")
    d = T(inp, "ar_vp", "model", "overall")
    put(f"task36.{inp}.overall.vp_minus_wifo2", rng(d.a_minus_b_db), counts(d.verdict))
d = T("released", "model_copyavg", "model")
put("task36.released.step1.wifo2_output_averaged_minus_wifo2", rng(d.a_minus_b_db), counts(d.verdict) + " (WiFo-2's own output averaged over the copies)")
pv = t36n.pivot_table(index=["unit", "method"], columns="input", values="step1_db").reset_index()
pv["chg"] = pv.averaged - pv.released
for m, lab in (("model", "wifo2"), ("ar_vp", "vp"), (ARN, "arn"), ("hold", "hold"), (BLEND, "blend"), (CTRL, "ctrl")):
    x = pv[pv.method == m].chg
    put(f"task36.step1.change_when_copies_averaged.{lab}", rng(x), f"averaged minus released, dB; largest magnitude {x.abs().max():.2f}")

# ----------------------------------------------------------------------------- 6. Blend-N against vector Prony (Sec. IV-C)
for g, lab in (("u3b_s20_r50", "with_wifo2.18sets"), ("u3_s20_r50", "with_wifo.18sets")):
    d = nmse_pairs([g], BLEND, "ar_vp")
    for stat in ("step1", "overall"):
        e = d[d.statistic == stat]
        put(f"nmse.{stat}.blend_vs_ar_vp.{lab}", counts(e.verdict), f"tied {which(e, 'tied')}; worse {which(e, 'worse')}")
d = nmse_pairs(G_W2, BLEND, "ar_vp")
e = d[d.statistic == "step1"]
put("nmse.step1.blend_vs_ar_vp.wifo2_sets.28cases", counts(e.verdict), "tied " + ";".join(f"{name(r.set)} {r.group}" for r in e[e.verdict == "tied"].itertuples()))

# ----------------------------------------------------------------------------- 6b. Blend-N against the blend with an unrestricted joint AR (Sec. IV-C)
# blend_ext_fit = the model blended with ar_ext, the joint AR whose order is chosen from {1,2,4,5,6,7} (8 history samples) or {1,2,4,6,8,10,11} (12) on the
# clean futures of the selection half (kaggle_task25_ext_orders.csv). Where the largest order is chosen, ar_ext is vector Prony.
ext = rd("kaggle_task25_ext_orders.csv")
pmax = ext.groupby("unit").order_p.max()
psel = ext[ext.selected == 1].set_index("unit").order_p
is_vp = (psel == pmax.reindex(psel.index))
cells_u = UNITS[~UNITS.group.str.startswith(("u1c", "u3b"))]                       # the 46 distinct set-setting pairs
put("ext.order_is_the_largest.set_setting_pairs", f"{int(is_vp.reindex(cells_u.unit).sum())} of {len(cells_u)}", f"units: {int(is_vp.sum())} of {len(is_vp)}")
d = P(list(dict.fromkeys(UNITS.group)), "ar_vp", "ar_ext")
put("ext.ar_vp_minus_ar_ext.where_largest_order.max_abs_db", f"{d[d.unit.map(is_vp)].a_minus_b_db.abs().max():.4f}", "step 1; ar_ext is vector Prony in these units")
for groups, lab in ((["u3_s20_r50"], "with_wifo.18sets"), (["u3b_s20_r50"], "with_wifo2.18sets"), (G_W2_20, "wifo2_sets.20dB"), (G_W2_10, "wifo2_sets.10dB")):
    for stat in ("step1", "overall"):
        d = P(groups, BLEND, "blend_ext_fit", stat)
        put(f"nmse.{stat}.blend_vs_blend_ext.{lab}", counts(d.verdict), f"{len(d)} cells, {rng(d.a_minus_b_db)} dB; Blend-N worse: " + ";".join(
            f"{name(r.set) if r.group.startswith('u1') else r.set}{'@' + r.group[3:] if r.group.startswith('u1') else ''}" for r in d[d.verdict == "worse"].itertuples()))
    d = P(groups, BLEND, "blend_ext_fit")
    d = d[d.unit.map(is_vp)]
    put(f"nmse.step1.blend_vs_blend_with_vp.{lab}", counts(d.verdict), f"only the {len(d)} cells where ar_ext is vector Prony")

# ----------------------------------------------------------------------------- 7. multi-user rate without the two single-antenna sets (Sec. IV-D)
umax = rate.groupby("set").users.max().to_dict()
MULTI = [s for s in PAPER if s not in MEASURED]


def RD(df, groups, a, b, gamma=10, users="max", sets=MULTI, stat="step1"):
    d = df[(df.group.isin(groups)) & (df.method_a == a) & (df.method_b == b) & (df.gamma_db == gamma) & (df.statistic == stat) & (df.set.isin(sets))]
    return d[d.users == d.set.map(umax)] if users == "max" else d[d.users == users]


def RL(df, groups, m, gamma=10, sets=MULTI):
    d = df[(df.group.isin(groups)) & (df.method == m) & (df.gamma_db == gamma) & (df.set.isin(sets))]
    return d[d.users == d.set.map(umax)].set_index("unit")


put("rate.multi_antenna_wifo2_sets", ";".join(name(s) for s in MULTI), f"{len(MULTI)} sets x 2 noise levels x 2 horizons = {4 * len(MULTI)} cases; primary U "
    + " ".join(f"{name(s)}={umax[s]}" for s in MULTI) + "; " + " ".join(f"{name(s)}={umax[s]}" for s in MEASURED))
m, b, c = (RL(rate, ["u1_s20_r50"], x) for x in ("model", BLEND, CTRL))
put("rate.s20_r50.wifo2_loss_percent_of_perfect", rng(100 * m.rate_loss_step1 / m.rate_perfect_step1), "step 1, gamma 10 dB, 5 sets")
put("rate.s20_r50.blend_lowers_wifo2_loss_by_percent", rng(100 * (1 - b.rate_loss_step1 / m.rate_loss_step1)), "5 sets")
put("rate.s20_r50.ctrl_lowers_wifo2_loss_by_percent", rng(100 * (1 - c.rate_loss_step1 / m.rate_loss_step1)), "5 sets")
for gamma, users, lab in ((10, "max", "g10_Umax"), (0, "max", "g0_Umax"), (20, "max", "g20_Umax"), (10, 2, "g10_U2")):
    for a, bb, l2 in ((BLEND, "model", "blend_vs_wifo2"), (BLEND, CTRL, "blend_vs_ctrl"), (CTRL, "model", "ctrl_vs_wifo2")):
        d = RD(rdiff, G_W2, a, bb, gamma, users)
        put(f"rate.step1.{l2}.{lab}", counts(d.verdict), f"{len(d)} cases")
for groups, lab in ((G_W2_20, "20dB"), (G_W2_10, "10dB")):
    d = RD(rdiff, groups, "ar_dds", "model")
    put(f"rate.step1.arn_vs_wifo2.{lab}", counts(d.verdict), f"{len(d)} cases")
    d = RD(vdiff, groups, "ar_vp", "model")
    put(f"rate.step1.ar_vp_vs_wifo2.{lab}", counts(d.verdict), f"{len(d)} cases; better {which(d, 'better')}")
for g, lab in (("u3_s20_r50", "wifo"), ("u3b_s20_r50", "wifo2")):
    d = RD(vdiff, [g], "ar_vp", "model", sets=list(umax))
    put(f"rate.step1.ar_vp_vs_{lab}.18sets", counts(d.verdict), f"tied {which(d, 'tied')}; worse {which(d, 'worse')}")
    mm, bb = RL(rate, [g], "model", sets=list(umax)), RL(rate, [g], BLEND, sets=list(umax))
    put(f"rate.18sets.blend_lowers_{lab}_loss_by_percent", rng(100 * (1 - bb.rate_loss_step1 / mm.rate_loss_step1)), f"{len(mm)} sets")
    d = RD(rdiff, [g], BLEND, "model", sets=list(umax))
    put(f"rate.step1.blend_vs_{lab}.18sets", counts(d.verdict), "")
d1 = RD(vdiff, G_W2, "ar_vp", "ar_dds")
d2 = RD(vdiff, ["u3_s20_r50"], "ar_vp", "ar_dds", sets=list(umax))
put("rate.step1.ar_vp_vs_arn.wifo2_sets", counts(d1.verdict), f"{len(d1)} cases")
put("rate.step1.ar_vp_vs_arn.18sets", counts(d2.verdict), f"better {which(d2, 'better')}; tied {which(d2, 'tied')}")
put("rate.step1.ar_vp_vs_arn.pairs_worse", f"{int((d1.verdict == 'worse').sum() + (d2.verdict == 'worse').sum())} of {len(d1) + len(d2)}", "set-setting pairs")
v, a = RL(vrate, G_W2, "ar_vp"), RL(rate, G_W2, "ar_dds")
put("rate.step1.ar_vp_loss_over_arn_loss.wifo2_sets", rng(v.rate_loss_step1 / a.rate_loss_step1.reindex(v.index), 3), f"{len(v)} cases")
d = P(G_W2_20, "ar_vp", ARN, sets=MULTI)
put("nmse.step1.ar_vp_vs_arn.wifo2_multi_antenna.20dB", counts(d.verdict), f"{len(d)} cases; better " + ";".join(f"{name(r.set)} {r.group}" for r in d[d.verdict == "better"].itertuples()))
s = vsgcs[(vsgcs.method == "ar_vp") & (vsgcs.group.isin(G_W2)) & (vsgcs.set.isin(MULTI))].merge(
    sgcs[sgcs.method == "ar_dds"], on=["unit", "step_0_is_the_mean_over_steps"], suffixes=("_vp", "_arn"))
for k, lab in ((1, "step1"), (0, "mean_over_steps")):
    e = s[s.step_0_is_the_mean_over_steps == k]
    put(f"sgcs.{lab}.ar_vp_below_arn.wifo2_multi_antenna", f"{int((e.sgcs_mean_over_test_half_vp < e.sgcs_mean_over_test_half_arn).sum())} of {len(e)}", "cases")
hm = RD(rdiff, ["u1_s20_r50"], "model", "hold", sets=["O1drone"])
put("rate.step1.wifo2_vs_hold.DEC3.s20_r50", counts(hm.verdict), f"WiFo-2 minus hold {float(hm.a_minus_b.iloc[0]):.4f} bit/s/Hz")
for mth in ("hold", "model"):
    e = sgcs[(sgcs.unit == "u1_O1drone_s20_r50") & (sgcs.method == mth) & (sgcs.step_0_is_the_mean_over_steps == 1)]
    put(f"sgcs.step1.{mth}.DEC3.s20_r50", f"{float(e.sgcs_mean_over_test_half.iloc[0]):.3f}", "")
e = steps[(steps.unit == "u1_O1drone_s20_r50") & (steps.step == 1)].set_index("method").nmse_db
put("nmse.step1.hold_minus_wifo2.DEC3.s20_r50", f"{e['hold'] - e['model']:.2f}", "dB")
rt = rate[(rate.unit == "u1_SionnaRT15_s20_r50") & (rate.method == "model") & (rate.gamma_db == 10) & (rate.users == umax["SionnaRT15"])]
put("rate.perfect_step1.RTC3.s20_r50", f"{float(rt.rate_perfect_step1.iloc[0]):.3f}", "bit/s/Hz per user (low; the cause was not examined)")

# ----------------------------------------------------------------------------- 7b. robustness of the headline counts (not in the letter)
# (i) per-sample medians instead of the pooled NMSE (results/task27_distribution.csv); (ii) a stricter rule than the 95% interval: every one of the
# 2,000 paired and 2,000 block resamples must have the sign of the point value.
dist = rd("task27_distribution.csv")
dm = dist[(dist.statistic == "step1") & (dist.method.isin(["ar_vp", "model"]))].pivot_table(index=["group", "unit"], columns="method", values=["pooled_db", "median_db"])
pool, med = dm[("pooled_db", "ar_vp")] - dm[("pooled_db", "model")], dm[("median_db", "ar_vp")] - dm[("median_db", "model")]
put("robust.median.sign_of_ar_vp_minus_model.step1", f"{int(((pool < 0) == (med < 0)).sum())} of {len(pool)}", "units where the per-sample median and the pooled NMSE order VP and the model alike")
for g, lab in (("u3_s20_r50", "wifo.18sets"), ("u3b_s20_r50", "wifo2.18sets"), ("u1_s20_r50", "wifo2.own7sets.s20_r50"), ("u1_s20_r25", "wifo2.own7sets.s20_r25")):
    put(f"robust.median.ar_vp_lower_than_{lab}", f"{int((med.xs(g, level='group') < 0).sum())} by the median, {int((pool.xs(g, level='group') < 0).sum())} pooled",
        f"of {len(med.xs(g, level='group'))} sets, step 1")
for g, lab in (("u3_s20_r50", "wifo.18sets"), ("u3b_s20_r50", "wifo2.18sets"), ("u1_s20_r50", "wifo2.own7sets.s20_r50"), ("u1_s20_r25", "wifo2.own7sets.s20_r25"),
               ("u1_s10_r50", "wifo2.own7sets.s10_r50"), ("u1_s10_r25", "wifo2.own7sets.s10_r25")):
    v = []
    for u in UNITS[UNITS.group == g].itertuples():
        r, idxs = unit_ratios(u.unit, ["ar_vp", "model"])
        dd = np.concatenate([db(r["ar_vp"][0][idx].mean(axis=1)) - db(r["model"][0][idx].mean(axis=1)) for idx in idxs])
        v.append("better" if dd.max() < 0 else ("worse" if dd.min() > 0 else "tied"))
    put(f"robust.all_resamples.step1.ar_vp_vs_{lab}", counts(v), "verdict only if all 4,000 resamples agree in sign")

# ----------------------------------------------------------------------------- 8. Task 36 tables recomputed from task36_arrays.npz
A36 = np.load(os.path.join(R, "task36_arrays.npz"), allow_pickle=False)
worst_n, worst_d, bad_v, n_d = 0.0, 0.0, 0, 0
for r in t36n.itertuples():
    k = f"{r.unit}|{r.input}|"
    p1, po = np.asarray(A36[k + "pow1"], np.float64), np.asarray(A36[k + "powo"], np.float64)
    s1 = db(float((np.asarray(A36[k + "e1." + r.method], np.float64) / p1).mean()))
    so = db(float((np.asarray(A36[k + "eo." + r.method], np.float64) / po).mean()))
    worst_n = max(worst_n, abs(s1 - r.step1_db), abs(so - r.overall_db))
for r in t36d.itertuples():
    k = f"{r.unit}|{r.input}|"
    p = np.asarray(A36[k + ("pow1" if r.statistic == "step1" else "powo")], np.float64)
    e = "e1." if r.statistic == "step1" else "eo."
    n = p.shape[0]
    if n not in _idx:
        _idx[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    point, lo, hi, v = nmse_diff(np.asarray(A36[k + e + r.method_a], np.float64) / p, np.asarray(A36[k + e + r.method_b], np.float64) / p, _idx[n])
    worst_d = max(worst_d, abs(point - r.a_minus_b_db), abs(lo - r.wide_lo), abs(hi - r.wide_hi))
    bad_v += int(v != r.verdict)
    n_d += 1
if worst_n > 1e-4 or worst_d > 1e-4 or bad_v:
    stop(f"Task 36 tables do not follow from task36_arrays.npz: NMSE {worst_n:.2e} dB, differences {worst_d:.2e} dB, {bad_v} verdicts")
put("check.task36_nmse_csv_from_arrays", f"{len(t36n)} rows", f"largest difference {worst_n:.1e} dB")
put("check.task36_diffs_csv_from_arrays", f"{n_d} rows", f"all verdicts equal; largest difference of a value or interval end {worst_d:.1e} dB")

# ----------------------------------------------------------------------------- 9. Task 34 tables recomputed from task34_vp_groups.npz and the unit files
A34 = np.load(os.path.join(R, "task34_vp_groups.npz"), allow_pickle=False)
umeta = {}
for u in UNITS.itertuples():
    snr, pct = (int(u.group.split("_s")[1][:2]), int(u.group.split("_r")[1])) if u.group.startswith("u1") else (20, 50)
    umeta[u.unit] = ("WiFo-2" if u.group.startswith("u1") else "WiFo", u.set, snr, pct)
worst_r, worst_x, bad_v, n_x = 0.0, 0.0, 0, 0
for r in vrate.itertuples():
    fam, d, snr, pct = umeta[r.unit]
    l = np.asarray(A34[f"{fam}|{d}|s{snr}|r{pct}|u{r.users}|g{r.gamma_db}"], np.float64)
    worst_r = max(worst_r, abs(l[:, 0].mean() - r.rate_loss_step1), abs(l[:, 1].mean() - r.rate_loss_horizon_average))
cache_u = {}
for r in vdiff[vdiff.method_b.isin(["model", "ar_dds"])].itertuples():
    fam, d, snr, pct = umeta[r.unit]
    l = np.asarray(A34[f"{fam}|{d}|s{snr}|r{pct}|u{r.users}|g{r.gamma_db}"], np.float64)
    if r.unit not in cache_u:
        cache_u.clear()
        cache_u[r.unit] = np.load(io.BytesIO(zf.read(f"task25/units/{r.unit}.npz")), allow_pickle=False)
    lb = np.asarray(cache_u[r.unit][f"mu.u{r.users}.g{r.gamma_db}.{r.method_b}"], np.float64)
    si = 0 if r.statistic == "step1" else 1
    idx = t15.boot_indices(l.shape[0])
    dd = l[:, si][idx].mean(axis=1) - lb[:, si][idx].mean(axis=1)
    lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
    worst_x = max(worst_x, abs(float(l[:, si].mean() - lb[:, si].mean()) - r.a_minus_b), abs(lo - r.lo), abs(hi - r.hi))
    bad_v += int(t15.verdict(lo, hi) != r.verdict)
    n_x += 1
if worst_r > 1e-6 or worst_x > 1e-6 or bad_v:
    stop(f"Task 34 tables do not follow from task34_vp_groups.npz: rate {worst_r:.2e}, differences {worst_x:.2e} bit/s/Hz, {bad_v} verdicts")
put("check.task34_rate_csv_from_arrays", f"{len(vrate)} rows", f"largest difference {worst_r:.1e} bit/s/Hz")
put("check.task34_diffs_csv_from_arrays", f"{n_x} rows", f"ar_vp minus model and ar_vp minus ar_dds; all verdicts equal; largest difference {worst_x:.1e} bit/s/Hz")

# ----------------------------------------------------------------------------- 10. Task 38: vector Prony with the Tufts-Kumaresan truncation (Sec. IV-B)
k38, n38, d38, r38 = rd("task38_checks.csv"), rd("task38_nmse.csv"), rd("task38_nmse_diffs.csv"), rd("task38_rate_diffs.csv")
if len(k38) != 46 or not bool(k38.ok.all()):
    stop("Task 38: not 46 cells, or a check failed")
put("task38.checks", f"{len(k38)} cells, all passed", f"full rank reproduces the stored ar_vp errors to a relative {max(k38.full_rank_e1_rel.max(), k38.full_rank_eo_rel.max()):.1e}")
put("task38.vp_tk.full_rank_chosen", f"{int((k38.chosen_rank == k38.ranks).sum())} of {len(k38)}", "cells where the rank chosen on noisy data is L - 1, i.e. vp_tk is ar_vp")
LOWRANK = MEASURED + ["SionnaRT15"]                                        # RMC8, RMC9, RTC3
cell_units = ~d38.group.str.startswith(("u1c", "u3b"))                    # one unit per distinct cell
for mth in ("vp_tk", "vp_tk99"):
    d = d38[(d38.method_a == mth) & (d38.method_b == "ar_vp") & (d38.statistic == "step1") & cell_units]
    if len(d) != 46:
        stop(f"Task 38: {len(d)} cells for {mth}")
    for sel, lab in ((~d.set.isin(LOWRANK), "quadriga_and_deepmimo_sets"), (d.set.isin(LOWRANK), "RMC8_RMC9_RTC3")):
        e = d[sel]
        put(f"task38.step1.{mth}_minus_ar_vp.{lab}", rng(e.a_minus_b_db), f"{len(e)} cells; {counts(e.verdict)}; largest magnitude {e.a_minus_b_db.abs().max():.2f} dB")
    m = d38[(d38.method_a == mth) & (d38.method_b == "model")].merge(pairs[(pairs.method_a == "ar_vp") & (pairs.method_b == "model")], on=["unit", "statistic"],
                                                                  suffixes=("", "_vp"))
    for stat in ("step1", "overall"):
        e = m[m.statistic == stat]
        if len(e) != 78:
            stop(f"Task 38: {len(e)} units for {mth} against the model")
        put(f"task38.{stat}.{mth}.verdicts_against_the_model_that_differ_from_ar_vp", f"{int((e.verdict != e.verdict_vp).sum())} of {len(e)}",
            "; ".join(f"{r.unit} {r.verdict_vp}->{r.verdict}" for r in e[e.verdict != e.verdict_vp].itertuples()))
    e = d38[(d38.method_a == mth) & (d38.method_b == ARN) & (d38.statistic == "step1") & cell_units]
    for gs, lab in ((G_W2_10, "wifo2_sets.10dB"), (G_W2_20, "wifo2_sets.20dB"), (["u3_s20_r50"], "18sets")):
        put(f"task38.step1.{mth}_vs_arn.{lab}", counts(e[e.group.isin(gs)].verdict), f"{int(e.group.isin(gs).sum())} cells")
    e = d38[(d38.method_a == mth) & (d38.method_b == "model") & (d38.statistic == "step1") & (d38.set.isin(MEASURED)) & (d38.group.isin(G_W2))]
    put(f"task38.step1.{mth}_minus_wifo2.measured", rng(e.a_minus_b_db), counts(e.verdict))
put("task38.vp_tk99.cells_where_the_0.99_rule_removes_a_singular_value_in_any_test_sample", f"{int((k38.tk99_share_full_rank < 1).sum())} of {len(k38)}", "Yin et al., Eq. (61)")
put("task38.vp_tk99.mean_rank_over_history_minus_1", rng(n38.vp_tk99_mean_rank / n38.ranks, 3), "mean rank kept by the 0.99 rule, as a share of L - 1, per unit")
e1 = RD(r38, G_W2, "vp_tk", "ar_dds")
e2 = RD(r38, ["u3_s20_r50"], "vp_tk", "ar_dds", sets=list(umax))
put("task38.rate.step1.vp_tk_vs_arn.pairs_worse", f"{int((e1.verdict == 'worse').sum() + (e2.verdict == 'worse').sum())} of {len(e1) + len(e2)}",
    f"WiFo-2 sets {counts(e1.verdict)}; 18 WiFo sets {counts(e2.verdict)}")
for gs, lab in ((G_W2_20, "wifo2_sets.20dB"), (G_W2_10, "wifo2_sets.10dB")):
    e = RD(r38, gs, "vp_tk", "model")
    put(f"task38.rate.step1.vp_tk_vs_wifo2.{lab}", counts(e.verdict), f"{len(e)} cases")
A38 = np.load(os.path.join(R, "task38_arrays.npz"), allow_pickle=False)
worst, bad, n_c = 0.0, 0, 0
cache_u = {}
for r in d38[d38.method_b.isin(["model", "ar_vp"])].itertuples():
    fam, d, snr, pct = umeta[r.unit]
    e = "e1." if r.statistic == "step1" else "eo."
    if r.unit not in cache_u:
        cache_u.clear()
        cache_u[r.unit] = np.load(io.BytesIO(zf.read(f"task25/units/{r.unit}.npz")), allow_pickle=False)
    a = cache_u[r.unit]
    pw = np.asarray(a["pow1" if r.statistic == "step1" else "powo"], np.float64)
    n = pw.shape[0]
    if n not in _idx:
        _idx[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    point, lo, hi, v = nmse_diff(np.asarray(A38[f"{fam}|{d}|s{snr}|r{pct}|{e}{r.method_a}"], np.float64) / pw, np.asarray(a[e + r.method_b], np.float64) / pw, _idx[n])
    worst = max(worst, abs(point - r.a_minus_b_db), abs(lo - r.wide_lo), abs(hi - r.wide_hi))
    bad += int(v != r.verdict)
    n_c += 1
if worst > 1e-4 or bad:
    stop(f"Task 38 differences do not follow from task38_arrays.npz: {worst:.2e} dB, {bad} verdicts")
put("check.task38_nmse_diffs_csv_from_arrays", f"{n_c} rows", f"vp_tk and vp_tk99 minus model and minus ar_vp; all verdicts equal; largest difference {worst:.1e} dB")

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["key", "value", "detail"])
    w.writerows(rows)
print(f"wrote {OUT}: {len(rows)} rows")

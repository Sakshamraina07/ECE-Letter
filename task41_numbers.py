"""Task 41: every number that is new or changed in version 8.0 of the letter, recomputed from stored files. CPU only, no model, no download.

Why. A fourth review (26 Dec 2026) showed that
  (1) PAD had only been run with the order L / 2, for which every tap has as many equations as unknowns; with other orders it is competitive. Task 39
      reruns it with its transform, order and threshold chosen on noisy data: per future step (pad_ps, "PAD-N" in the letter), once for the whole horizon
      (pad_n, the rule of AR-N), and with the order 4 of the WiFo-2 preprint (pad_4);
  (2) seven of the 18 WiFo sets have the configuration of a WiFo-2 pretraining set (WiFo Table 1 against WiFo-2 preprint Table 7);
  (3) the two measured sets are single-antenna links stored as four copies and come from the platform of seven pretraining sets, so version 8.0 reports
      them with the four noisy copies averaged, apart from the five multi-antenna WiFo-2 sets (20 cases instead of 28);
  (4) some statements held one step ahead only, and the users of a group are nearly collinear on RTC3.
task37_numbers.py and its output stay valid for what version 8.0 keeps from version 7.3 (rate, SGCS, per-step counts of VP, checks of Tasks 34, 36, 38).

Inputs (all inside the repository): kaggle/task25_outputs.zip (78 unit files); results/task27_pairs.csv, kaggle_task25_steps.csv, kaggle_task25_rate.csv,
kaggle_task25_rate_diffs.csv, kaggle_task25_roots.csv, kaggle_task25_nz_choices.csv, kaggle_task25_ext_orders.csv; results/task34_vp_rate_diffs.csv;
results/task36_arrays.npz; results/task38_arrays.npz; results/task39_checks.csv, task39_grid.csv, task39_steps.csv, task39_rate_diffs.csv,
task39_arrays.npz; results/task40_checks.csv, task40_arrays.npz; results/task41_user_correlation.csv.

Outputs: results/task41_numbers.csv (key, value, detail) and results/task41_pooled.csv (group, set, method, statistic, pooled_db with 6 decimals: pad_ps,
pad_n, pad_4, pad_s1 and vp_tk in every unit, and every method of the two measured sets with the antenna copies averaged, set name "<set>|averaged"), which
task27_tables.py and task27_figures.py read. Neither file is overwritten.

Every NMSE verdict is computed here from the per-sample arrays by the procedure of task27_numbers.py (paired bootstrap and circular block bootstrap with
blocks of 50, 2,000 resamples, seed 1234, the wider 95% interval). Before anything else the script must reproduce every "ar_vp - model" row of
results/task27_pairs.csv.

Version 8.3 adds section 8 (keys h.* and m.averaged.step1.wifo2_lead_over_vp_padn_arn): the rank correlation of the one-step NMSE of hold with the one-step
lead of the classical predictors over a model. The 190 keys of version 8.1 are unchanged. Version 8.4 adds nine keys at the end (the correlation without
the sets at the two ends of the range); the 212 keys of version 8.3 are unchanged.

Usage: python task41_numbers.py            (from the repository root)
"""
import csv
import io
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
OUT, OUT_P = os.path.join(R, "task41_numbers.csv"), os.path.join(R, "task41_pooled.csv")
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
MEASURED = ["RM_070703", "RM_070704"]
MULTI = ["SionnaRT15", "O1drone", "D17", "D18", "D19"]
OTHER4 = ["O1drone", "D17", "D18", "D19"]
MATCHED = ["D3", "D4", "D7", "D8", "D12", "D15", "D16"]      # WiFo sets with the configuration of a WiFo-2 pretraining set (WiFo Table 1, WiFo-2 preprint Table 7)
G20, G10 = ["u1_s20_r50", "u1_s20_r25"], ["u1_s10_r50", "u1_s10_r25"]
G_W2 = G20 + G10
G_W1C = ["u1c_s20_r50", "u1c_s20_r25"]
G3, G3B = "u3_s20_r50", "u3b_s20_r50"
VP, ARN, BLEND, CTRL, GAIN, MODEL = "ar_vp", "ar_dds_nz", "blend_dds_nz_fit", "blend_holddd_nz_fit", "model_gain_fit", "model"
NEW39, NEW38 = ("pad_ps", "pad_n", "pad_4", "pad_s1"), ("vp_tk",)
PAD = "pad_ps"            # PAD-N of the letter
rows = []


def stop(msg):
    print("STOP:", msg)
    sys.exit(1)


def put(key, value, detail=""):
    rows.append((key, value, detail))
    print(f"{key:64s} {value}   {detail}")


def rd(name, **kw):
    return pd.read_csv(os.path.join(R, name), **kw)


def db(x):
    return 10.0 * np.log10(x)


def counts(v):
    v = list(v)
    return f"{v.count('better')} better, {v.count('tied')} tied, {v.count('worse')} worse"


def rng(x, nd=2):
    x = np.asarray(list(x), float)
    return f"{x.min():.{nd}f} to {x.max():.{nd}f}" if len(x) else "none"


for f in (OUT, OUT_P):
    if os.path.exists(f):
        stop(f"{f} exists; move it away first")
pairs, steps, rate, rdiff = rd("task27_pairs.csv"), rd("kaggle_task25_steps.csv"), rd("kaggle_task25_rate.csv"), rd("kaggle_task25_rate_diffs.csv")
roots, nzc, exto = rd("kaggle_task25_roots.csv"), rd("kaggle_task25_nz_choices.csv"), rd("kaggle_task25_ext_orders.csv")
k39, g39, s39, r39 = rd("task39_checks.csv"), rd("task39_grid.csv"), rd("task39_steps.csv"), rd("task39_rate_diffs.csv")
k40, corr = rd("task40_checks.csv"), rd("task41_user_correlation.csv")
A36, A38, A39, A40 = (np.load(os.path.join(R, f), allow_pickle=False) for f in ("task36_arrays.npz", "task38_arrays.npz", "task39_arrays.npz", "task40_arrays.npz"))
zf = zipfile.ZipFile(ZIP)
UNITS = pairs[pairs.method_a == VP][["group", "unit", "set"]].drop_duplicates().reset_index(drop=True)
if len(UNITS) != 78:
    stop("78 units expected")
_unit, _idx, _dcache = {}, {}, {}


def label(u):
    """RTC3@20dB,h8 for a unit of a WiFo-2 group, the set name otherwise."""
    if not u.group.startswith("u1"):
        return u.set
    return f"{PAPER[u.set]}@{u.group.split('_s')[1][:2]}dB,h{8 if u.group.endswith('r50') else 4}"


def cell_key(u):
    if u.group.startswith("u1"):
        return "WiFo-2|%s|s%s|r%s" % (u.set, u.group.split("_s")[1][:2], u.group.split("_r")[1])
    return "WiFo|%s|s20|r50" % u.set


def arrays(u):
    if u.unit not in _unit:
        a = np.load(io.BytesIO(zf.read(f"task25/units/{u.unit}.npz")), allow_pickle=False)
        _unit[u.unit] = (a, np.asarray(a["pow1"], np.float64), np.asarray(a["powo"], np.float64))
    return _unit[u.unit]


def ratios(u, m, form="released"):
    """Per-sample error ratios (step 1, overall) of method m in unit u; form "averaged" = the measured sets with the four noisy copies averaged."""
    if form == "averaged":
        k = u.unit + "|averaged|"
        src = A40 if m in NEW39 + NEW38 else A36
        p1, po = np.asarray(A36[k + "pow1"], np.float64), np.asarray(A36[k + "powo"], np.float64)
        return np.asarray(src[k + "e1." + m], np.float64) / p1, np.asarray(src[k + "eo." + m], np.float64) / po
    a, p1, po = arrays(u)
    if m in NEW39 + NEW38:
        src, k = (A39 if m in NEW39 else A38), cell_key(u)
        return np.asarray(src[k + "|e1." + m], np.float64) / p1, np.asarray(src[k + "|eo." + m], np.float64) / po
    return np.asarray(a["e1." + m], np.float64) / p1, np.asarray(a["eo." + m], np.float64) / po


def pooled(u, m, stat, form="released"):
    r = ratios(u, m, form)[0 if stat == "step1" else 1]
    return db(float(r.mean()))


def diff(u, ma, mb, stat, form="released"):
    """a minus b in dB and the verdict (the wider of the paired and the block 95% interval), as task27_numbers.diff_values."""
    key = (u.unit, ma, mb, stat, form)
    if key not in _dcache:
        si = 0 if stat == "step1" else 1
        ra, rb = ratios(u, ma, form)[si], ratios(u, mb, form)[si]
        n = ra.shape[0]
        if n not in _idx:
            _idx[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
        ci = []
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            point = db(float(ra.mean())) - db(float(rb.mean()))
            for idx in _idx[n]:
                d = db(ra[idx].mean(axis=1)) - db(rb[idx].mean(axis=1))
                ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
        _dcache[key] = (point, t15.verdict(lo, hi) if np.isfinite([point, lo, hi]).all() else ("worse" if not np.isfinite(ra.mean()) else "better"))
    return _dcache[key]


def sel(groups, sets=None):
    groups = [groups] if isinstance(groups, str) else list(groups)
    d = UNITS[UNITS.group.isin(groups)]
    return d if sets is None else d[d.set.isin(sets)]


def cmp_(units, ma, mb, stat="step1", form="released"):
    out = [(label(u),) + diff(u, ma, mb, stat, form) for u in units.itertuples()]
    return pd.DataFrame(out, columns=["label", "diff", "verdict"])


def names(d, verdict):
    return ";".join(d[d.verdict == verdict].label) or "none"


def report(key, units, ma, mb, stat="step1", form="released", extra=""):
    d = cmp_(units, ma, mb, stat, form)
    det = []
    for v in ("better", "tied", "worse"):
        e = d[d.verdict == v]
        if len(e):
            det.append(f"{v}: {names(d, v)} ({rng(e['diff'])} dB)")
    put(key, counts(d.verdict), f"{len(d)} cases, {ma} minus {mb}, {stat}{', ' + form if form != 'released' else ''}; " + "; ".join(det) + extra)
    return d


# ----------------------------------------------------------------------------- 0. self-check of the verdict routine and of the new arrays
ref = pairs[(pairs.method_a == VP) & (pairs.method_b == MODEL)].set_index(["unit", "statistic"])
worst, bad = 0.0, 0
for u in UNITS.itertuples():
    for stat in ("step1", "overall"):
        p, v = diff(u, VP, MODEL, stat)
        worst = max(worst, abs(p - ref.loc[(u.unit, stat), "a_minus_b_db"]))
        bad += int(v != ref.loc[(u.unit, stat), "verdict"])
if bad or worst > 5.1e-5:
    stop(f"self-check: {bad} verdicts differ from task27_pairs.csv, largest difference {worst}")
put("selfcheck.ar_vp_minus_model.rows", "156", f"all verdicts equal to task27_pairs.csv; largest difference {worst:.1e} dB")
if len(k39) != 46 or not bool(k39.ok.all()) or len(k40) != 8 or not bool(k40.ok.all()):
    stop("Task 39 or Task 40: a check failed")
put("task39.checks", "46 cells, all passed", f"transform 1d with order L/2 reproduces the stored ar_pad errors of Task 25 to a relative {k39.square_rel.max():.1e} "
    f"on {int(k39.square_samples_compared.sum())} values ({int(k39.square_samples_not_finite_in_task25.sum())} values are not finite in Task 25: diverging forecasts)")
put("task40.checks", "8 cells, all passed", "hold and full-rank vector Prony reproduce the averaged arrays of Task 36 to a relative "
    f"{max(k40.hold_e1_rel.max(), k40.ar_vp_e1_rel.max()):.1e}")

# ----------------------------------------------------------------------------- 1. pooled NMSE of the new predictors (task41_pooled.csv)
pool = []
for u in UNITS.itertuples():
    for m in NEW39 + NEW38:
        for stat in ("step1", "overall"):
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                pool.append((u.group, u.set, m, stat, "%.6f" % pooled(u, m, stat)))
for u in sel(G_W2, MEASURED).itertuples():
    for m in ("hold", VP, ARN, MODEL, GAIN, CTRL, BLEND) + NEW39 + NEW38:
        for stat in ("step1", "overall"):
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                pool.append((u.group, u.set + "|averaged", m, stat, "%.6f" % pooled(u, m, stat, "averaged")))

U18, U18B = sel(G3), sel(G3B)
U20, U20_20, U20_10 = sel(G_W2, MULTI), sel(G20, MULTI), sel(G10, MULTI)
UMEAS = sel(G_W2, MEASURED)
U38 = pd.concat([U18, U20])
isin = lambda units, sets: units[units.set.isin(sets)]
notin = lambda units, sets: units[~units.set.isin(sets)]

# ----------------------------------------------------------------------------- 2. Section III: the predictors
ch = k39.copy()
for nm, pre in (("pad_ps.step1", "pad_s1"), ("pad_n", "pad_n")):
    put(f"{nm}.chosen.transform_2d", f"{int((ch[pre + '_transform'] != '1d').sum())} of {int((ch.transforms != '1d').sum())}",
        "cells with a planar array where a two-dimensional transform is chosen (the others choose 1d); " + ", ".join(
            f"{t} in {n}" for t, n in ch[pre + "_transform"].value_counts().items()))
    put(f"{nm}.chosen.order", "; ".join(f"history {L}: " + ", ".join(f"order {o} in {n}" for o, n in ch[ch.history == L][pre + "_order"].value_counts().sort_index().items())
                                        for L in sorted(ch.history.unique())), "46 cells")
    put(f"{nm}.chosen.g", ", ".join(f"g {g:.2f} in {n}" for g, n in ch[pre + "_g"].value_counts().sort_index().items()), "46 cells")
put("pad_ps.distinct_settings_over_the_steps", f"{int(ch.pad_ps_distinct_settings.min())} to {int(ch.pad_ps_distinct_settings.max())}",
    f"per cell; one setting for all steps in {int((ch.pad_ps_distinct_settings == 1).sum())} of 46 cells")
d = report("sec3.ar_vp_vs_ar_sel_nz.step1.38pairs", U38, VP, "ar_sel_nz", extra="; ar_sel_nz = joint AR with the order chosen from 1, 2, 4 (and 6): order at most L/2")
rt = roots[(roots.method == "ar_dds") & roots.unit.isin(set(U38.unit))].share_test_samples_with_root_outside
put("sec3.arn.share_of_test_samples_with_a_root_outside.38pairs", f"{100 * rt.min():.0f} to {100 * rt.max():.0f}%", f"{len(rt)} units, ar_dds (the predictor of ar_dds_nz)")
nz = nzc[(nzc.method == "ar_dds") & nzc.unit.isin(set(U38.unit))]
put("sec3.arn.noisy_choice_equals_clean_choice.38pairs", f"{int(nz.noisy_same_as_task20.sum())} of {len(nz)}", "order and quantile chosen on noisy futures against clean futures")

# ----------------------------------------------------------------------------- 3. Section IV-A: the 18 WiFo sets
report("a.step1.ar_vp_vs_wifo.18sets", U18, VP, MODEL)
report("a.overall.ar_vp_vs_wifo.18sets", U18, VP, MODEL, "overall")
report("a.step1.ar_vp_vs_wifo2.18sets", U18B, VP, MODEL)
report("a.overall.ar_vp_vs_wifo2.18sets", U18B, VP, MODEL, "overall")
put("pretraining.matched_sets", ";".join(MATCHED), "external: WiFo Table 1 against WiFo-2 preprint (arXiv:2511.22222v1) Table 7, QC3 QC4 QC7 QC8 QC12 QC15 QC16: carrier, "
    "subcarriers, spacing, T, time step, array, scenario and speed all equal; the other 11 sets differ from every QC1 to QC16 in at least one of these")
for lab, f in (("matched7", isin), ("other11", notin)):
    report(f"a.step1.ar_vp_vs_wifo2.{lab}", f(U18B, MATCHED), VP, MODEL)
    report(f"a.step1.ar_dds_nz_vs_wifo2.{lab}", f(U18B, MATCHED), ARN, MODEL)
    report(f"a.step1.pad_ps_vs_wifo2.{lab}", f(U18B, MATCHED), PAD, MODEL)
    for stat in ("step1", "overall"):
        d = pairs[(pairs.group == "u3b_minus_u3_s20_r50") & (pairs.statistic == stat)]
        d = d[d.set.isin(MATCHED)] if lab == "matched7" else d[~d.set.isin(MATCHED)]
        put(f"a.{stat}.wifo2_vs_wifo.{lab}", counts(d.verdict), "task27_pairs.csv; better: " + (";".join(d[d.verdict == "better"].set) or "none") + "; tied: "
            + (";".join(d[d.verdict == "tied"].set) or "none"))
for stat in ("step1", "overall"):
    d = pairs[(pairs.group == "u3b_minus_u3_s20_r50") & (pairs.statistic == stat)]
    put(f"a.{stat}.wifo2_vs_wifo.18sets", counts(d.verdict), "task27_pairs.csv; better: " + ";".join(d[d.verdict == "better"].set) + "; tied: " + ";".join(d[d.verdict == "tied"].set))
hi = [(u.set, pooled(u, MODEL, "step1")) for u in U18B.itertuples() if pooled(u, MODEL, "step1") > 0]
put("a.step1.wifo2_above_0dB.sets", ";".join(s for s, _ in hi), "; ".join(f"{s} {v:.2f} dB" for s, v in hi))
report("a.step1.ar_dds_nz_vs_wifo.18sets", U18, ARN, MODEL)
report("a.step1.ar_dds_nz_vs_wifo2.18sets", U18B, ARN, MODEL)
report("a.overall.ar_dds_nz_vs_wifo.18sets", U18, ARN, MODEL, "overall")
report("a.overall.ar_dds_nz_vs_wifo2.18sets", U18B, ARN, MODEL, "overall")


def beaten(units, stat="step1", form="released", meths=(VP, PAD, ARN)):
    """Labels of the units where at least one classical predictor is better than the model."""
    return [label(u) for u in units.itertuples() if any(diff(u, m, MODEL, stat, form)[1] == "better" for m in meths)]


for units, lab in ((U18, "wifo.18sets"), (U18B, "wifo2.18sets")):
    for stat in ("step1", "overall"):
        b = beaten(units, stat)
        put(f"a.{stat}.some_classical_better_than_{lab}", f"{len(b)} of {len(units)}", "at least one of VP, PAD-N, AR-N better than the model; not beaten: "
            + (";".join(u.set for u in units.itertuples() if u.set not in b) or "none"))
for m in (PAD, "pad_n"):
    report(f"a.step1.{m}_vs_wifo.18sets", U18, m, MODEL)
    report(f"a.step1.{m}_vs_wifo2.18sets", U18B, m, MODEL)
    report(f"a.step1.{m}_vs_ar_vp.18sets", U18, m, VP)
    report(f"a.step1.{m}_vs_ar_dds_nz.18sets", U18, m, ARN)
    report(f"a.overall.{m}_vs_ar_vp.18sets", U18, m, VP, "overall")
    report(f"a.overall.{m}_vs_ar_dds_nz.18sets", U18, m, ARN, "overall")
    report(f"a.overall.{m}_vs_wifo.18sets", U18, m, MODEL, "overall")
    report(f"a.overall.{m}_vs_wifo2.18sets", U18B, m, MODEL, "overall")
st = pd.concat([steps[["group", "set", "method", "step", "nmse_db"]], s39[["group", "set", "method", "step", "nmse_db"]]])
for g, lab in ((G3, "wifo"), (G3B, "wifo2")):
    for m in (VP, ARN, PAD, "pad_n"):
        p = st[(st.group == g) & st.method.isin([m, MODEL])].pivot_table(index=["set", "step"], columns="method", values="nmse_db").reset_index()
        c = p.groupby("step").apply(lambda x: int((x[m] < x[MODEL]).sum()))
        n = p.groupby("step").size()
        put(f"a.steps.{m}_lower_than_{lab}.18sets", " ".join(str(int(v)) for v in c.values), "sets with the lower NMSE at steps " + " ".join(f"{k}(of {n[k]})" for k in c.index))
for g, lab in ((G3, "wifo"), (G3B, "wifo2")):
    p = st[(st.group == g) & st.method.isin([VP, ARN, PAD, MODEL])].pivot_table(index=["set", "step"], columns="method", values="nmse_db").reset_index()
    p["classical"] = p[[VP, ARN, PAD]].min(axis=1)
    c = p.groupby("step").apply(lambda x: int((x["classical"] < x[MODEL]).sum()))
    put(f"a.steps.some_classical_lower_than_{lab}.18sets", " ".join(str(int(v)) for v in c.values), "sets where VP, PAD-N or AR-N has the lower NMSE than the model, "
        f"steps 1 to 12 (steps 9 to 12: 9 sets); at step 4 the model is lower than all three on {18 - int(c.loc[4])} of 18")
# the square system of [2]: transform 1d, order L / 2, the best threshold in hindsight, against VP
g39["cell"] = g39.family + "|" + g39.set + "|s" + g39.snr_db.astype(str) + "|r" + g39.ratio_percent.astype(str)
sq = g39[g39["order"] * 2 == g39["history"]].groupby("cell").test_step1_db.min()          # order L / 2: any transform, any threshold of the grid
al = g39.groupby("cell").test_step1_db.min()
vp1 = {cell_key(u): pooled(u, VP, "step1") for u in pd.concat([U18, sel(G_W2)]).itertuples()}
gap = pd.Series({c: sq[c] - vp1[c] for c in sq.index})
c18, c38 = [cell_key(u) for u in U18.itertuples()], [cell_key(u) for u in U38.itertuples()]
put("a.step1.pad_order_half_history_minus_ar_vp.min.18sets", f"{gap[c18].min():.2f}", "dB; order L/2 (the order of the WiFo paper), the transform and threshold of the grid with "
    f"the lowest test NMSE (hindsight); 38 multi-antenna pairs: at least {gap[c38].min():.2f} dB; all 46 cells: at least {gap.min():.2f} dB")
hs = pd.Series({c: al[c] < vp1[c] for c in al.index})
put("pad.hindsight.best_setting_lower_than_ar_vp.step1", f"{int(hs[c38].sum())} of 38", f"the setting with the lowest step-1 NMSE on the test half (uses clean test futures; not a "
    f"predictor); 18 WiFo sets: {int(hs[c18].sum())}; all 46 cells: {int(hs.sum())}")

# ----------------------------------------------------------------------------- 4. Section IV-B: WiFo-2 on its five multi-antenna sets (20 cases)
report("b.step1.ar_vp_vs_wifo2.20dB", U20_20, VP, MODEL)
report("b.step1.ar_vp_vs_wifo2.10dB", U20_10, VP, MODEL)
report("b.overall.ar_vp_vs_wifo2.20cases", U20, VP, MODEL, "overall")
report("b.overall.ar_dds_nz_vs_wifo2.20cases", U20, ARN, MODEL, "overall")
for units, lab in ((U20_20, "20dB"), (U20_10, "10dB")):
    for stat in ("step1", "overall"):
        b = beaten(units, stat)
        put(f"b.{stat}.some_classical_better_than_wifo2.{lab}", f"{len(b)} of {len(units)}", "at least one of VP, PAD-N, AR-N better than WiFo-2; not beaten: "
            + (";".join(label(u) for u in units.itertuples() if label(u) not in b) or "none"))
put("b.overall.pad_ps.RTC3_h8.pooled_db", "; ".join(f"{g[4:6]} dB: {pooled(sel([g], ['SionnaRT15']).iloc[0], PAD, 'overall'):.2f}" for g in ("u1_s20_r50", "u1_s10_r50")),
    "overall NMSE of PAD-N on RTC3 with 8 history samples (diverging forecasts); with 12 history samples: "
    + "; ".join(f"{g[4:6]} dB: {pooled(sel([g], ['SionnaRT15']).iloc[0], PAD, 'overall'):.2f}" for g in ("u1_s20_r25", "u1_s10_r25")))
u_rt = sel(["u1_s20_r50"], ["SionnaRT15"]).iloc[0]
r_rt = ratios(u_rt, PAD)[0]
put("b.step1.pad_ps.RTC3_20dB_h8.largest_sample_share_of_error", f"{r_rt.max() / r_rt.sum():.2f}", f"{len(r_rt)} test samples; {int((r_rt > 1).sum())} with an error above the "
    f"channel power; median {db(float(np.median(r_rt))):.2f} dB, pooled {db(float(r_rt.mean())):.2f} dB; WiFo-2 median {db(float(np.median(ratios(u_rt, MODEL)[0]))):.2f} dB, "
    f"pooled {db(float(ratios(u_rt, MODEL)[0].mean())):.2f} dB")
report("b.step1.ar_dds_nz_vs_ar_vp.10dB", U20_10, ARN, VP)
report("b.step1.ar_dds_nz_vs_ar_vp.20dB", U20_20, ARN, VP)
report("b.step1.ar_dds_nz_vs_wifo2.10dB", U20_10, ARN, MODEL)
report("b.step1.ar_dds_nz_vs_wifo2.20dB", U20_20, ARN, MODEL)
for m in (PAD, "pad_n"):
    report(f"b.step1.{m}_vs_ar_vp.20dB", U20_20, m, VP)
    report(f"b.step1.{m}_vs_ar_vp.10dB", U20_10, m, VP)
    report(f"b.step1.{m}_vs_wifo2.20dB", U20_20, m, MODEL)
    report(f"b.step1.{m}_vs_wifo2.10dB", U20_10, m, MODEL)
    report(f"b.step1.{m}_vs_ar_dds_nz.20dB", U20_20, m, ARN)
    report(f"b.step1.{m}_vs_ar_dds_nz.10dB", U20_10, m, ARN)
for m in (PAD, "pad_n"):
    report(f"b.overall.{m}_vs_ar_vp.20cases", U20, m, VP, "overall")
    report(f"b.overall.{m}_vs_ar_dds_nz.20cases", U20, m, ARN, "overall")
    report(f"b.overall.{m}_vs_wifo2.20cases", U20, m, MODEL, "overall")
    for stat in ("step1", "overall"):
        d = cmp_(U38, m, VP, stat)
        put(f"pad.{stat}.{m}_vs_ar_vp.38pairs", counts(d.verdict), f"18 WiFo sets and 20 cases; {m} minus VP {rng(d['diff'])} dB")
        d = cmp_(U38, m, ARN, stat)
        put(f"pad.{stat}.{m}_vs_ar_dds_nz.38pairs", counts(d.verdict), f"{m} minus AR-N {rng(d['diff'])} dB")
for stat in ("step1", "overall"):
    d = cmp_(U38, PAD, "pad_n", stat)
    put(f"pad.{stat}.pad_ps_vs_pad_n.38pairs", counts(d.verdict), f"settings chosen per step against one setting for the full horizon; {rng(d['diff'])} dB")
report("b.step1.pad_4_vs_ar_vp.history12", sel(["u1_s20_r25", "u1_s10_r25"], MULTI), "pad_4", VP, extra="; order 4 as in the WiFo-2 preprint, 12 history samples")
report("b.step1.pad_4_vs_ar_vp.history8", sel(["u1_s20_r50", "u1_s10_r50"], MULTI), "pad_4", VP, extra="; order 4 = L/2")
report("b.step1.pad_4_vs_wifo2.20cases", U20, "pad_4", MODEL)
ch_v = sum(int(diff(u, "vp_tk", MODEL, s)[1] != diff(u, VP, MODEL, s)[1]) for u in UNITS.itertuples() for s in ("step1",))
put("b.step1.vp_tk.verdicts_against_the_model_that_differ_from_ar_vp", f"{ch_v} of 78", "released inputs, all units")
d = cmp_(isin(pd.concat([U18, U20]), [f"D{i}" for i in range(1, 20)] + ["O1drone"]), "vp_tk", VP)
put("b.step1.vp_tk_minus_ar_vp.quadriga_and_deepmimo", rng(d["diff"]), f"{len(d)} set-setting pairs; largest magnitude {d['diff'].abs().max():.2f} dB")
d = cmp_(sel(G_W2, ["SionnaRT15"]), "vp_tk", VP)
put("b.step1.vp_tk_minus_ar_vp.RTC3", rng(d["diff"]), counts(d.verdict))
report("b.step1.ar_vp_vs_wifo.on_wifo2_sets.20dB", sel(G_W1C, MULTI), VP, MODEL, extra="; WiFo on the five multi-antenna WiFo-2 sets")

# ----------------------------------------------------------------------------- 5. the two measured sets (8 cases), the four noisy copies averaged; released in the detail
b = beaten(UMEAS, "step1", "averaged")
put("m.averaged.step1.some_of_vp_padn_arn_better_than_wifo2", f"{len(b)} of 8", "VP, PAD-N, AR-N with the copies averaged")
for m in ("hold", VP, ARN, PAD, "pad_n", "vp_tk"):
    for stat in ("step1", "overall"):
        d = cmp_(UMEAS, m, MODEL, stat, "averaged")
        e = cmp_(UMEAS, m, MODEL, stat)
        put(f"m.averaged.{stat}.{m}_minus_wifo2", rng(d["diff"]), f"{counts(d.verdict)}; not worse: {';'.join(d[d.verdict != 'worse'].label + ' ' + d[d.verdict != 'worse'].verdict) or 'none'}"
            f" | released: {rng(e['diff'])}, {counts(e.verdict)}")
d = cmp_(UMEAS, "vp_tk", VP, "step1", "averaged")
put("m.averaged.step1.vp_tk_minus_ar_vp", rng(d["diff"]), counts(d.verdict))
ch_m = []
for u in UMEAS.itertuples():
    kr = u.unit + "|released|"
    rel = db(float((np.asarray(A36[kr + "e1.model"], np.float64) / np.asarray(A36[kr + "pow1"], np.float64)).mean()))
    ch_m.append(pooled(u, MODEL, "step1", "averaged") - rel)
put("m.step1.wifo2.change_when_copies_averaged", rng(ch_m), f"dB, averaged minus released input, both from the CPU run of Task 36; largest magnitude {np.abs(ch_m).max():.2f}")
for form in ("averaged", "released"):
    for m, lab in ((BLEND, "blend"), (CTRL, "ctrl"), (GAIN, "gain")):
        d = cmp_(UMEAS, m, MODEL, "step1", form)
        put(f"m.{form}.step1.{lab}_minus_wifo2", rng(d["diff"]), counts(d.verdict))
    for stat in ("step1", "overall"):
        d = cmp_(UMEAS, BLEND, CTRL, stat, form)
        put(f"m.{form}.{stat}.blend_minus_ctrl", rng(d["diff"]), counts(d.verdict))
        sh = [100 * (pooled(u, MODEL, stat, form) - pooled(u, CTRL, stat, form)) / (pooled(u, MODEL, stat, form) - pooled(u, BLEND, stat, form)) for u in UMEAS.itertuples()]
        put(f"m.{form}.{stat}.ctrl_share_of_blend_gain_percent", rng(sh, 0), f"8 cases; above 50% in {int((np.asarray(sh) > 50).sum())}; exact {rng(sh)}")
    d = cmp_(UMEAS, BLEND, MODEL, "overall", form)
    put(f"m.{form}.overall.blend_minus_wifo2", rng(d["diff"]), counts(d.verdict))

# ----------------------------------------------------------------------------- 6. Section IV-C: blending (20 cases, 18 sets)
report("c.overall.blend_vs_wifo2.20cases", U20, BLEND, MODEL, "overall")
d = report("c.step1.blend_vs_wifo2.20cases", U20, BLEND, MODEL)
for g, lab in ((U20_20, "20dB"), (U20_10, "10dB")):
    e = cmp_(g, BLEND, MODEL)
    put(f"c.step1.blend_gain_on_wifo2.{lab}", rng(-e[e.verdict == "better"]["diff"]), f"dB, the {int((e.verdict == 'better').sum())} cases where Blend-N is better")
U16 = isin(U20, OTHER4)
e = cmp_(U16, CTRL, MODEL)
put("c.step1.ctrl_gain_on_wifo2.DEC3_QC17_QC18_QC19.max", f"{(-e['diff']).max():.2f}", f"dB; 16 cases, {counts(e.verdict)}; Ctrl minus WiFo-2 {rng(e['diff'])}")
report("c.step1.blend_vs_ctrl.DEC3_QC17_QC18_QC19", U16, BLEND, CTRL)
URT = isin(U20, ["SionnaRT15"])
for m, lab in ((CTRL, "ctrl"), (GAIN, "gain")):
    e = cmp_(URT, m, MODEL)
    put(f"c.step1.{lab}_gain_on_wifo2.RTC3", rng(-e["diff"]), f"dB, 4 cases, {counts(e.verdict)}")
report("c.step1.blend_vs_ctrl.RTC3", URT, BLEND, CTRL)
for units, lab in ((U18, "wifo"), (U18B, "wifo2")):
    for stat in ("step1", "overall"):
        report(f"c.{stat}.blend_vs_model.with_{lab}.18sets", units, BLEND, MODEL, stat)
        report(f"c.{stat}.blend_vs_ctrl.with_{lab}.18sets", units, BLEND, CTRL, stat)
    e = cmp_(units, BLEND, MODEL)
    put(f"c.step1.blend_gain.with_{lab}.18sets", rng(-e["diff"]), "dB")
    e = cmp_(units, CTRL, MODEL)
    put(f"c.step1.ctrl_gain.with_{lab}.18sets.max", f"{(-e['diff']).max():.2f}", f"dB; Ctrl minus model {rng(e['diff'])}")
report("c.step1.blend16_vs_wifo2.20cases", U20, "blend_dds_nz16", MODEL, extra="; order, quantile and weights chosen on 16 noisy samples")
report("c.step1.blend_vs_ar_vp.with_wifo2.18sets", U18B, BLEND, VP)
report("c.step1.blend_vs_pad_ps.with_wifo2.18sets", U18B, BLEND, PAD)
report("c.step1.blend_vs_pad_ps.with_wifo.18sets", U18, BLEND, PAD)
report("c.step1.blend_vs_pad_ps.with_wifo2.20cases", U20, BLEND, PAD)
report("c.overall.blend_vs_pad_ps.with_wifo2.18sets", U18B, BLEND, PAD, "overall")
report("c.step1.blend_vs_ar_vp.with_wifo2.20cases", U20, BLEND, VP)
report("c.step1.blend_vs_blend_ext.with_wifo2.18sets", U18B, BLEND, "blend_ext_fit")
report("c.step1.blend_vs_blend_ext.with_wifo.18sets", U18, BLEND, "blend_ext_fit")
report("c.step1.blend_vs_blend_ext.20dB", U20_20, BLEND, "blend_ext_fit")
report("c.step1.blend_vs_blend_ext.10dB", U20_10, BLEND, "blend_ext_fit")
ex = exto[(exto.selected == 1) & exto.unit.isin(set(U38.unit))]
big = {8: 7, 12: 11}
hist = {u.unit: (12 if (u.group.endswith("r25") or (u.group.startswith("u3") and len(steps[(steps.unit == u.unit) & (steps.method == "hold")]) == 12)) else 8) for u in U38.itertuples()}
put("c.ext.order_is_the_largest.38pairs", f"{int(sum(int(r.order_p) == big[hist[r.unit]] for r in ex.itertuples()))} of {len(ex)}", "set-setting pairs where the order chosen on clean futures is L - 1 (vector Prony)")

# ----------------------------------------------------------------------------- 7. Section IV-D: multi-user rate (five multi-antenna WiFo-2 sets, 18 WiFo sets)
umax = rate.groupby("set").users.max().to_dict()


def RD(df, groups, a, b, sets):
    d = df[(df.group.isin(groups)) & (df.method_a == a) & (df.method_b == b) & (df.gamma_db == 10) & (df.statistic == "step1") & (df.set.isin(sets))]
    return d[d.users == d.set.map(umax)]


for m in (PAD, "pad_n"):
    e1, e2 = RD(r39, G_W2, m, "ar_dds", MULTI), RD(r39, [G3], m, "ar_dds", list(umax))
    put(f"d.rate.step1.{m}_vs_arn.pairs_worse", f"{int((e1.verdict == 'worse').sum() + (e2.verdict == 'worse').sum())} of {len(e1) + len(e2)}",
        f"WiFo-2 sets {counts(e1.verdict)}; 18 WiFo sets {counts(e2.verdict)}")
    e1, e2 = RD(r39, G_W2, m, "ar_vp", MULTI), RD(r39, [G3], m, "ar_vp", list(umax))
    put(f"d.rate.step1.{m}_vs_ar_vp", f"WiFo-2 sets {counts(e1.verdict)}; 18 WiFo sets {counts(e2.verdict)}", "38 set-setting pairs")
    e1, e2, e3, e4 = RD(r39, G20, m, "model", MULTI), RD(r39, G10, m, "model", MULTI), RD(r39, [G3], m, "model", list(umax)), RD(r39, [G3B], m, "model", list(umax))
    put(f"d.rate.step1.{m}_vs_model", f"WiFo-2 at 20 dB {counts(e1.verdict)}; WiFo-2 at 10 dB {counts(e2.verdict)}; WiFo on 18 sets {counts(e3.verdict)}; "
        f"WiFo-2 on 18 sets {counts(e4.verdict)}", "sets where it loses less rate than the model: 20 dB " + (";".join(sorted({PAPER[x] for x in e1[e1.verdict == 'better'].set})) or "none"))
c = corr.set_index("set")
put("d.rate.user_correlation.median", "; ".join(f"{PAPER[s]} {c.median_correlation[s]:.2f}" for s in MULTI), "median over the user pairs of the groups of four at step 1 "
    "(task41_user_correlation.py); share of pairs above 0.9: " + "; ".join(f"{PAPER[s]} {100 * c['share_of_pairs_above_0.9'][s]:.0f}%" for s in MULTI))
pr = rate[(rate.group == "u1_s20_r50") & (rate.method == "model") & (rate.gamma_db == 10) & (rate.set.isin(MULTI))]
pr = pr[pr.users == pr.set.map(umax)].set_index("set").rate_perfect_step1
put("d.rate.perfect_step1.s20_r50", "; ".join(f"{PAPER[s]} {pr[s]:.2f}" for s in MULTI), "bit/s/Hz per user, gamma 10 dB, four users")
for lab, a, b in (("blend_vs_wifo2", BLEND, "model"), ("blend_vs_ctrl", BLEND, CTRL)):
    d = RD(rdiff, G_W2, a, b, OTHER4)
    put(f"d.rate.step1.{lab}.without_RTC3", counts(d.verdict), f"{len(d)} cases")

# ----------------------------------------------------------------------------- 8. version 8.3: the one-step lead of the classical predictors against how
#                                                                                  fast the channel changes (one-step NMSE of hold, same noisy input)
def spearman(x, y):
    """Spearman rank correlation (average ranks for ties), without scipy."""
    rx, ry = pd.Series(list(x), dtype=float).rank().to_numpy(), pd.Series(list(y), dtype=float).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def lead_table(units):
    """Per unit: step-1 NMSE of hold, and the step-1 NMSE of the model minus that of VP and minus that of the best of VP, PAD-N and AR-N (above 0: classical lower)."""
    out = []
    for u in units.itertuples():
        mo = pooled(u, MODEL, "step1")
        c = [pooled(u, m, "step1") for m in (VP, PAD, ARN)]
        out.append((label(u), u.set, pooled(u, "hold", "step1"), mo - c[0], mo - min(c)))
    return pd.DataFrame(out, columns=["label", "set", "hold", "vp", "best"])


LT = {"wifo.18sets": lead_table(U18), "wifo2.18sets": lead_table(U18B), "wifo2.multi.s20": lead_table(U20_20), "wifo2.multi.s10": lead_table(U20_10)}
LT["wifo2.matched7"] = LT["wifo2.18sets"][LT["wifo2.18sets"].set.isin(MATCHED)]
LT["wifo2.other11"] = LT["wifo2.18sets"][~LT["wifo2.18sets"].set.isin(MATCHED)]
for lab, t in LT.items():
    for col, name in (("vp", "vp"), ("best", "best_of_vp_padn_arn")):
        note = "; the 10 cases are five sets at two horizons, so they are not independent" if "multi" in lab else ""
        put(f"h.spearman.hold_vs_lead_of_{name}.{lab}", f"{spearman(t.hold, t[col]):.2f}", f"{len(t)} cases; rank correlation of the step-1 NMSE of hold with the step-1 NMSE of the "
            f"model minus that of {name}; ties in the ranks: {int(t.hold.duplicated().sum() + t[col].duplicated().sum())}{note}")
t = LT["wifo2.18sets"].sort_values("hold")
put("h.hold_step1.18sets", "; ".join(f"{r.set} {r.hold:.2f}" for r in t.itertuples()), "dB, in rising order; the same noisy input for both models")
w = t[t.set.isin(["D3", "D8", "D12", "D15"])]
o = t[~t.set.isin(["D3", "D8", "D12", "D15"])]
put("h.hold_step1.four_sets_where_wifo2_leads_vs_other14", f"{rng(w.hold)} against {rng(o.hold)}", "dB; D3, D8, D12, D15 are the four sets with the lowest step-1 NMSE of hold: "
    + ("yes" if w.hold.max() < o.hold.min() else "NO"))
t11 = LT["wifo2.other11"]
put("h.hold_step1.other11.lowest", f"{t11.hold.min():.2f}", f"dB, {t11.loc[t11.hold.idxmin(), 'set']}; no unmatched set has a step-1 NMSE of hold as low as the four sets where WiFo-2 leads "
    f"(highest of those: {w.hold.max():.2f} dB)")
for g, t in (("s20", LT["wifo2.multi.s20"]), ("s10", LT["wifo2.multi.s10"])):
    t = t.assign(paper=t.set.map(PAPER))
    by = t.groupby("paper").hold.agg(["min", "max"]).sort_values("max")
    put(f"h.hold_step1.multi.{g}", "; ".join(f"{k} {r['min']:.2f} to {r['max']:.2f}" for k, r in by.iterrows()), "dB, the two horizons of each set, in rising order of the hold NMSE")
    put(f"h.hold_step1.multi.{g}.two_highest_sets", ";".join(sorted(by.index[-2:])), "the two sets with the highest step-1 NMSE of hold; lowest: " + by.index[0])
t = LT["wifo2.multi.s20"].assign(paper=lambda d: d.set.map(PAPER))
fast, rest = t[t.paper.isin(["DEC3", "QC19"])], t[~t.paper.isin(["DEC3", "QC19"])]
put("h.multi.s20.vp_lead.DEC3_QC19_against_others", f"{rng(fast.vp)} against {rng(rest.vp)}", "dB by which VP is below WiFo-2 at step 1 (below 0: VP higher); RTC3: "
    + rng(t[t.paper == "RTC3"].vp) + "; QC18: " + rng(t[t.paper == "QC18"].vp) + "; QC17: " + rng(t[t.paper == "QC17"].vp))
b10 = beaten(U20_10)
put("h.multi.s10.sets_where_some_classical_better", ";".join(sorted({x.split("@")[0] for x in b10})), f"{len(b10)} of 10 cases: " + ";".join(b10))
un = []
for m in (VP, PAD, ARN):
    un += list(cmp_(UMEAS, m, MODEL, "step1", "averaged")["diff"])
put("m.averaged.step1.wifo2_lead_over_vp_padn_arn", rng(un), f"dB by which VP, PAD-N and AR-N are above WiFo-2, {len(un)} values (three predictors in 8 cases), all above 0: {'yes' if min(un) > 0 else 'NO'}")

# version 8.4: how much the rank correlation over the 18 sets rests on the two ends of the range of the hold NMSE
for lab in ("wifo.18sets", "wifo2.18sets"):
    t = LT[lab].sort_values("hold").reset_index(drop=True)
    low4, high2 = list(t.set[:4]), list(t.set[-2:])
    for sub, name in ((t[4:], "without_four_lowest_hold"), (t[4:-2], "without_four_lowest_and_two_highest_hold")):
        for col, cn in (("vp", "vp"), ("best", "best_of_vp_padn_arn")):
            put(f"h.spearman.hold_vs_lead_of_{cn}.{lab}.{name}", f"{spearman(sub.hold, sub[col]):.2f}", f"{len(sub)} sets; left out: lowest hold NMSE {';'.join(low4)}"
                + ("" if len(sub) == 14 else f", highest {';'.join(high2)}"))
t = LT["wifo2.18sets"].sort_values("hold").reset_index(drop=True)
put("h.vp_lead.wifo2.two_sets_with_highest_hold", rng(t.vp[-2:]), "dB by which VP is below WiFo-2 at step 1 on " + "; ".join(f"{r.set} {r.vp:.2f}" for r in t[-2:].itertuples())
    + f"; largest on any other set {t.vp[:-2].max():.2f} ({t.loc[t.vp[:-2].idxmax(), 'set']})")

for f, head, rr in ((OUT, ["key", "value", "detail"], rows), (OUT_P, ["group", "set", "method", "statistic", "pooled_db"], pool)):
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        w.writerows(rr)
    print(f"wrote {f}: {len(rr)} rows")

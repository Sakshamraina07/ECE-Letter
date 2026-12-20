"""Task 25 results, revision 25b (control run on top of Task 20: hold blends, a gain on the model, longer AR orders, vector Prony, selection without clean data, PAD, SGCS): summary tables from the outputs zip of kaggle/task25_kaggle.ipynb. No model is run, nothing is simulated. The statistics (paired and
circular-block bootstrap of the NMSE differences, paired bootstrap over groups of the rate differences; 2,000 resamples, seed 1234) were computed in the
notebook and sit in the CSV files of the zip; this script only aggregates them over the sets of a group, and (with --recheck) recomputes them from the
unit files to show that the files are intact.

    python task25_summary_tables.py [--zip kaggle/task25_outputs.zip] [--dest results] [--prefix task25_summary] [--recheck]

A group is one (model, SNR, prediction ratio): u1_s20_r50 ... (WiFo-2 on 7 sets), u1c_s20_r50 / u1c_s20_r25 (WiFo on the WiFo-2 sets), u3_s20_r50 (WiFo on its
18 sets), u3b_s20_r50 (WiFo-2 on the 18 WiFo sets; new in Task 25). Per group and over its sets:
  * mean NMSE in dB over the sets (plain mean of the set values) at step 1 and overall, for every method; the number of sets in which a method has the lowest
    value among hold, ar_sel, ar_dd, model, blend_fit, blend_dd_fit (the two *_auto methods copy one of two others and do not compete);
  * for every pair (method a minus method b, dB; negative = a is better) the number of sets where the notebook's verdict (the WIDER of the paired and the
    block interval) is better / worse / tied, and the mean difference;
  * the same for the multi-user rate loss (bit/s/Hz per user): primary configuration (U = min(4, antennas / 2)) at gamma 10 dB, sensitivity gamma 0 and 20 dB, and
    the sensitivity with U = 2 on the sets with 8 or more antennas;
  * the choices of ar_auto and of the quantile q of ar_dd (counts per group; the mean over the sets of the NMSE of ar_dd at each q is in the NMSE table:
    ar_dd_q10, ar_dd_q25, ar_dd_q50, each with its own selected order);
  * new in Task 25: blend_hold_fit, blend_hold_w16, blend_holddd_fit (the blend with hold or hold_dd in place of the AR predictor), model_gain_fit, model_gain_w16 (the model times one
    real gain per future step), ar_ext (joint AR with the longer order grid), ar_vp (vector Prony): every one in the NMSE tables, the ten requested NMSE pairs in the verdict
    table (step 1 and overall), blend_hold_fit and blend_holddd_fit in the rate tables with their pairs against model and blend_dds_fit; _ext_orders.csv (per group the order chosen
    by ar_ext against ar_sel) and _gains.csv (per group and step the mean over the sets of the fitted gain of model_gain_fit and model_gain_w16).
  * from Task 20 (also in this file): ar_dds (ar_dd with the roots outside the unit circle moved onto it), blend_dds_fit, blend_dds_w16 in every table, the diagnostics ar_sel_s and
    ar_dds_refl in the NMSE table; the robustness table (_robust.csv: per group and method the mean over the sets of the median per-sample overall NMSE in dB and
    the number of test samples, summed over the sets, whose overall error exceeds the signal power); the root table (_roots.csv: per group and for ar_sel, ar_dd, ar_dds
    the mean over the sets of the share of test samples with a root outside the unit circle before the projection, the mean of the median and the largest of the maximum
    of the largest root modulus); the choices of (q, order) of ar_dds.
  * new in revision 25b: ar_sel_nz, ar_dds_nz, ar_sel_nz16, ar_dds_nz16 (order and q chosen on the noisy future of the selection half, or of its first 16 samples), their blends with the
    model and the hold_dd controls, ar_fix and ar_dds_fq10 / fq25 / fq50, blend_ar_hold_fit, blend_dds_holddd_fit, blend_ext_fit, ar_pad_g90 / g99 / g100: every one in the NMSE tables, the 28
    requested NMSE pairs in the verdict tables, six more methods and nine pairs in the rate tables; _nz_choices.csv (per group how often the choice on noisy data equals the Task 20 choice),
    _sgcs.csv (per group, method and step the mean over the sets of the SGCS against the clean channel; step 0 = mean over the steps) and _gram_diag.csv (the diagonal of the Gram matrix of
    the AR fit against the ridge).
Writes new CSV files to --dest (default results/): <prefix>_nmse_mean.csv, _verdicts.csv, _rate_mean.csv, _rate_verdicts.csv, _auto.csv, and
_recheck.csv with --recheck. A file that exists is never overwritten (it must have identical content, else the script stops).
"""
import argparse
import csv
import io
import json
import math
import os
import sys
import time
import zipfile

MAIN = ["hold", "ar_sel", "ar_dd", "ar_dds", "ar_auto", "model", "blend_fit", "blend_dd_fit", "blend_dds_fit", "blend_auto_fit"]
NEW = ["blend_hold_fit", "blend_hold_w16", "blend_holddd_fit", "model_gain_fit", "model_gain_w16", "ar_ext", "ar_vp"]
NEW_B = ["ar_sel_nz", "ar_dds_nz", "ar_sel_nz16", "ar_dds_nz16", "blend_nz_fit", "blend_dds_nz_fit", "blend_nz16", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16", "ar_fix",
         "ar_dds_fq10", "ar_dds_fq25", "ar_dds_fq50", "blend_ar_hold_fit", "blend_dds_holddd_fit", "blend_ext_fit", "ar_pad_g90", "ar_pad_g99", "ar_pad_g100"]
NEW_SHOWN = ["blend_hold_fit", "blend_holddd_fit", "model_gain_fit", "ar_ext", "ar_vp"]
NEW_SHOWN_B = [["ar_sel", "ar_sel_nz", "ar_sel_nz16", "ar_fix", "ar_dds", "ar_dds_nz", "ar_dds_nz16", "ar_dds_fq10", "ar_dds_fq25", "ar_dds_fq50"],
               ["model", "blend_fit", "blend_nz_fit", "blend_nz16", "blend_dds_fit", "blend_dds_nz_fit", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16"],
               ["blend_hold_w16", "model_gain_w16", "blend_ext_fit", "blend_ar_hold_fit", "blend_dds_holddd_fit", "ar_vp", "ar_pad_g90", "ar_pad_g99", "ar_pad_g100"]]
NEW_PAIRS_B = [("ar_sel_nz", "ar_sel"), ("ar_dds_nz", "ar_dds"), ("ar_sel_nz16", "ar_sel"), ("ar_dds_nz16", "ar_dds"), ("blend_nz_fit", "model"), ("blend_dds_nz_fit", "model"),
               ("blend_nz16", "model"), ("blend_dds_nz16", "model"), ("blend_nz_fit", "blend_fit"), ("blend_dds_nz_fit", "blend_dds_fit"), ("blend_dds_nz_fit", "blend_holddd_nz_fit"),
               ("blend_dds_nz16", "blend_holddd_nz16"), ("blend_nz16", "blend_hold_w16"), ("blend_nz16", "model_gain_w16"), ("blend_dds_nz16", "model_gain_w16"),
               ("blend_holddd_nz_fit", "model"), ("blend_holddd_nz16", "model"), ("blend_ar_hold_fit", "model"), ("blend_dds_holddd_fit", "model"), ("blend_ext_fit", "blend_fit"),
               ("ar_fix", "ar_sel"), ("ar_dds_fq10", "ar_dds"), ("ar_dds_fq25", "ar_dds"), ("ar_dds_fq50", "ar_dds"), ("ar_pad_g90", "ar_sel"), ("ar_pad_g99", "ar_sel"),
               ("ar_pad_g100", "ar_sel"), ("ar_vp", "ar_pad_g100")]
NEW_RATE_B = ["blend_dds_nz_fit", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16", "blend_hold_w16", "model_gain_fit"]
NEW_RATE_PAIRS_B = [(m, "model") for m in NEW_RATE_B] + [("blend_dds_nz_fit", "blend_dds_fit"), ("blend_dds_nz_fit", "blend_holddd_nz_fit"), ("blend_dds_nz16", "blend_holddd_nz16")]
SGCS_METHODS = ["hold", "ar_sel", "ar_dds", "model", "blend_fit", "blend_dds_fit", "blend_hold_fit"]
NEW_PAIRS = [("blend_hold_fit", "model"), ("blend_holddd_fit", "model"), ("model_gain_fit", "model"), ("blend_fit", "blend_hold_fit"), ("blend_dds_fit", "blend_holddd_fit"),
             ("blend_dds_fit", "blend_hold_fit"), ("blend_fit", "model_gain_fit"), ("blend_dds_fit", "model_gain_fit"), ("ar_ext", "ar_sel"), ("ar_vp", "ar_sel")]
NEW_RATE_PAIRS = [("blend_hold_fit", "model"), ("blend_holddd_fit", "model"), ("blend_hold_fit", "blend_dds_fit"), ("blend_holddd_fit", "blend_dds_fit")]
NON_AUTO = ["hold", "ar_sel", "ar_dd", "ar_dds", "model", "blend_fit", "blend_dd_fit", "blend_dds_fit"]      # the *_auto methods copy one of two others, so they do not compete for "lowest"
MORE = ["blend_w16", "blend_dd_w16", "blend_dds_w16", "blend_auto_w16", "ar_sel_s", "ar_dds_refl", "ar_ddk", "hold_dd", "ar_dd_q10", "ar_dd_q25", "ar_dd_q50"] + NEW + NEW_B
RATE_METHODS = ["hold", "ar_sel", "ar_dd", "ar_dds", "model", "blend_fit", "blend_dd_fit", "blend_dds_fit", "blend_w16", "blend_dd_w16", "blend_dds_w16", "blend_hold_fit", "blend_holddd_fit"] + NEW_RATE_B


def write_new(path, header, rows):
    """A new file; if it exists, its content must be identical (nothing is ever overwritten)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    text = buf.getvalue()
    if os.path.exists(path):
        if open(path, newline="", encoding="utf-8").read() != text:
            sys.exit(f"STOP: {path} exists with other content; nothing is overwritten")
        print(f"(exists with identical content, not rewritten: {path})")
        return
    with open(path, "x", newline="", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {path} ({len(rows)} rows)")


def read_zip_csv(z, name):
    return list(csv.DictReader(io.StringIO(z.read("task25/out/" + name).decode("utf-8"))))


def f4(v):
    return "nan" if v is None or (isinstance(v, float) and v != v) else f"{v:.4f}"


def count(verdicts):
    return {k: sum(1 for v in verdicts.values() if v == k) for k in ("better", "worse", "tied")}


def sets_of(verdicts, kind):
    return " ".join(s for s, v in sorted(verdicts.items()) if v == kind)


def recheck(z, cells, diffs, rate, rated, steps, rsteps, dest_rows, robust=None, roots=None, sgcs_rows=None, choice_rows=None, gram_rows=None):
    """Recompute every table from the unit files and compare with the CSV files of the zip."""
    import numpy as np
    import task15b_core as t15
    import task20_core as t20
    import task25_core as t25
    names = sorted(n for n in z.namelist() if n.startswith("task25/units/") and n.endswith(".npz"))
    by_unit = {}
    for r in cells:
        by_unit.setdefault(r["unit"], []).append(r)
    d_unit, r_unit, rd_unit = {}, {}, {}
    for r in diffs:
        d_unit.setdefault(r["unit"], []).append(r)
    for r in rate:
        r_unit.setdefault(r["unit"], []).append(r)
    for r in rated:
        rd_unit.setdefault(r["unit"], []).append(r)
    steps_unit, rsteps_unit = {}, {}
    for r in steps:
        steps_unit.setdefault(r["unit"], []).append(r)
    for r in rsteps:
        rsteps_unit.setdefault(r["unit"], []).append(r)
    cache = {}
    t0 = time.time()
    for k, n in enumerate(names, 1):
        unit = os.path.basename(n)[:-4]
        with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as f:
            meta = json.loads(str(f["__meta__"]))
            arr = {x: (f[x].astype(np.float64) if f[x].dtype == np.float32 else (f[x].astype(np.complex128) if f[x].dtype == np.complex64 else f[x]))
                   for x in f.files if x != "__meta__"}
        rows = {m: (s1, ov) for m, s1, ov in t25.cell_rows25(arr, meta)}
        dn = max(max(abs(float(r["step1_db"]) - rows[r["method"]][0]), abs(float(r["overall_db"]) - rows[r["method"]][1])) for r in by_unit[unit])
        cd = {(r["statistic"], r["method_a"], r["method_b"]): r for r in d_unit[unit]}
        dd = 0.0
        for r in t25.nmse_diff_rows25(arr, meta, cache):
            row = cd[(r[0], r[1], r[2])]
            dd = max(dd, max(abs(float(row[c]) - v) for c, v in zip(("a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi", "wide_lo", "wide_hi"), r[3:10])))
            if row["verdict"] != r[10]:
                dd = max(dd, 1e9)
        cr = {(int(r["users"]), int(r["gamma_db"]), r["method"]): r for r in r_unit[unit]}
        dr = 0.0
        for r in t25.mu_point_rows25(arr, meta):
            row = cr[(r[0], r[1], r[2])]
            dr = max(dr, abs(float(row["rate_loss_step1"]) - r[4]), abs(float(row["rate_loss_horizon_average"]) - r[5]))
        crd = {(int(r["users"]), int(r["gamma_db"]), r["statistic"], r["method_a"], r["method_b"]): r for r in rd_unit[unit]}
        drd = 0.0
        for r in t25.mu_diff_rows25(arr, meta):
            row = crd[(r[0], r[1], r[2], r[3], r[4])]
            drd = max(drd, max(abs(float(row[c]) - v) for c, v in zip(("a_minus_b", "lo", "hi"), r[5:8])))
            if row["verdict"] != r[8]:
                drd = max(drd, 1e9)
        # per-step files: the csv rows equal the unit meta; step 1 equals the step-1 value; the mean over steps of the rate loss equals the horizon average (10 dB)
        ds = max(abs(float(r["nmse_db"]) - meta["step_nmse_db"][r["method"]][int(r["step"]) - 1]) for r in steps_unit[unit])
        ds = max(ds, max(abs(float(r["nmse_db"]) - rows[r["method"]][0]) for r in steps_unit[unit] if r["step"] == "1"))
        ds = max(ds, max(abs(float(r["rate_loss_10db"]) - meta["mu_steps"][r["users"]]["loss"][r["method"]][int(r["step"]) - 1]) for r in rsteps_unit[unit]))
        for U in meta["mu_users"]:
            for m in t25.MU_METHODS25:
                avg = float(np.mean([float(r["rate_loss_10db"]) for r in rsteps_unit[unit] if int(r["users"]) == U and r["method"] == m]))
                ds = max(ds, abs(avg - float(np.asarray(arr["mu.u%d.g10.%s" % (U, m)], np.float64)[:, 1].mean())))
        dro = 0.0                                          # robustness and root files against the unit file
        if robust is not None:
            cro = {r["method"]: r for r in robust if r["unit"] == unit}
            for m, med, cnt, nt in t25.robust_rows25(arr):
                dro = max(dro, abs(float(cro[m]["median_overall_nmse_db"]) - med), abs(int(cro[m]["n_test_samples_overall_error_above_signal_power"]) - cnt), abs(int(cro[m]["n_test"]) - nt))
            crt = {r["method"]: r for r in roots if r["unit"] == unit}
            for m, ql, p_, nt, share, med, mx in t20.root_rows(meta):
                dro = max(dro, abs(float(crt[m]["share_test_samples_with_root_outside"]) - share), abs(float(crt[m]["median_largest_root_modulus"]) - med),
                          abs(float(crt[m]["max_largest_root_modulus"]) - mx))
            for m in ("ar_sel", "ar_dd", "ar_dds"):                   # the per-sample moduli of the unit file reproduce the share and the median
                v = np.asarray(arr["root." + m], np.float64)
                dro = max(dro, abs(float((v > 1.0).mean()) - meta["roots"][m]["share_outside"]), abs(float(np.median(v)) - meta["roots"][m]["median_max_modulus"]))
        if sgcs_rows is not None:                           # revision 25b: the SGCS file, the choice file and the Gram-diagonal file against the unit file
            cs = {(r["method"], int(r["step_0_is_the_mean_over_steps"])): float(r["sgcs_mean_over_test_half"]) for r in sgcs_rows if r["unit"] == unit}
            for m, k_, v in t25.sgcs_rows25(arr, meta):
                dro = max(dro, abs(cs[(m, k_)] - v))
            for r in choice_rows:
                if r["unit"] == unit:
                    c_ = meta["choices25b"][r["method"]]
                    dro = max(dro, 0 if (int(r["task20_order"]), int(r["noisy_order"]), int(r["noisy16_order"])) == (c_["task20_order"], c_["nz_order"], c_["nz16_order"]) else 1e9)
            for r in gram_rows:
                if r["unit"] == unit:
                    dro = max(dro, abs(float(r["median_over_samples_of_mean_diagonal"]) - meta["gram_diag"][r["order_p"]]["median_mean_diag"]) / meta["gram_diag"][r["order_p"]]["median_mean_diag"])
        dest_rows.append([unit, f"{dn:.2e}", f"{dd:.2e}", f"{dr:.2e}", f"{drd:.2e}", f"{ds:.2e}", f"{dro:.2e}"])
        print(f"[{time.time() - t0:5.0f} s] recheck {k}/{len(names)} {unit}: NMSE {dn:.1e} dB, NMSE differences {dd:.1e}, rate loss {dr:.1e}, rate differences {drd:.1e}, per-step files {ds:.1e}, "
              f"robustness and root files {dro:.1e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=os.path.join("kaggle", "task25_outputs.zip"))
    ap.add_argument("--dest", default="results")
    ap.add_argument("--prefix", default="task25_summary")
    ap.add_argument("--recheck", action="store_true", help="recompute the NMSE, the rate losses and all bootstrap intervals from the unit files and compare")
    args = ap.parse_args()
    if not os.path.exists(args.zip):
        sys.exit("missing " + args.zip)
    os.makedirs(args.dest, exist_ok=True)
    z = zipfile.ZipFile(args.zip)
    cells = read_zip_csv(z, "kaggle_task25_cells.csv")
    diffs = read_zip_csv(z, "kaggle_task25_diffs.csv")
    rate = read_zip_csv(z, "kaggle_task25_rate.csv")
    rated = read_zip_csv(z, "kaggle_task25_rate_diffs.csv")
    auto = read_zip_csv(z, "kaggle_task25_auto.csv")
    steps = read_zip_csv(z, "kaggle_task25_steps.csv")
    robust = read_zip_csv(z, "kaggle_task25_robust.csv")
    roots = read_zip_csv(z, "kaggle_task25_roots.csv")
    rsteps = read_zip_csv(z, "kaggle_task25_rate_steps.csv")
    ext = read_zip_csv(z, "kaggle_task25_ext_orders.csv")
    gains = read_zip_csv(z, "kaggle_task25_gains.csv")
    nz = read_zip_csv(z, "kaggle_task25_nz_choices.csv")
    sgcs = read_zip_csv(z, "kaggle_task25_sgcs.csv")
    gram = read_zip_csv(z, "kaggle_task25_gram_diag.csv")
    groups = sorted({r["group"] for r in cells})
    print(f"{args.zip}: {len({r['unit'] for r in cells})} cells in {len(groups)} groups: {', '.join(groups)}")
    pre = os.path.join(args.dest, args.prefix)

    # ---- NMSE: mean over sets
    mean_rows, best_count = [], {}
    for g in groups:
        for stat, col in (("step1", "step1_db"), ("overall", "overall_db")):
            per = {}                                           # method -> {set: dB}
            for r in cells:
                if r["group"] == g:
                    per.setdefault(r["method"], {})[r["set"]] = float(r[col])
            sets = sorted(per["hold"])
            lowest = {m: 0 for m in per}
            for d in sets:
                best = min(NON_AUTO, key=lambda m: per[m][d])
                lowest[best] += 1
            for m in MAIN + MORE:
                v = [per[m][d] for d in sets]
                mean_rows.append([g, stat, m, len(sets), f4(sum(v) / len(v)), lowest.get(m, "") if m in NON_AUTO else ""])
    write_new(pre + "_nmse_mean.csv", ["group", "statistic", "method", "n_sets", "mean_over_sets_db", "n_sets_lowest_among_eight_non_auto"], mean_rows)

    # ---- NMSE: verdicts per pair
    ver_acc = {}
    for r in diffs:
        ver_acc.setdefault((r["group"], r["statistic"], r["method_a"], r["method_b"]), {})[r["set"]] = (r["verdict"], float(r["a_minus_b_db"]))
    ver_rows = []
    for (g, stat, a, b), per in sorted(ver_acc.items()):
        c = count({s: v[0] for s, v in per.items()})
        ver_rows.append([g, stat, a, b, len(per), c["better"], c["worse"], c["tied"], f4(sum(v[1] for v in per.values()) / len(per)),
                         sets_of({s: v[0] for s, v in per.items()}, "better"), sets_of({s: v[0] for s, v in per.items()}, "worse"),
                         sets_of({s: v[0] for s, v in per.items()}, "tied")])
    write_new(pre + "_verdicts.csv", ["group", "statistic", "method_a", "method_b", "n_sets", "better", "worse", "tied", "mean_a_minus_b_db", "sets_better",
                                      "sets_worse", "sets_tied"], ver_rows)

    # ---- rate loss: primary users per set = the largest U of the set; sensitivity U = 2 only where the set also has a larger U
    max_u = {}
    for r in rate:
        max_u[r["unit"]] = max(max_u.get(r["unit"], 0), int(r["users"]))

    def config(unit, users):
        return "primary" if int(users) == max_u[unit] else "u2_sensitivity"

    rm, acc = [], {}
    for r in rate:
        key = (r["group"], config(r["unit"], r["users"]), int(r["gamma_db"]), r["method"])
        acc.setdefault(key, {})[r["set"]] = (float(r["rate_loss_step1"]), float(r["rate_loss_horizon_average"]), int(r["users"]))
    for (g, cfg, gm, m), per in sorted(acc.items()):
        for ix, stat in ((0, "step1"), (1, "horizon_average")):
            v = [x[ix] for x in per.values()]
            rm.append([g, cfg, gm, stat, m, len(per), f"{sum(v) / len(v):.5f}"])
    write_new(pre + "_rate_mean.csv", ["group", "configuration", "gamma_db", "statistic", "method", "n_sets", "mean_rate_loss_over_sets_bit_per_s_per_hz"], rm)
    vr, vacc = [], {}
    for r in rated:
        key = (r["group"], config(r["unit"], r["users"]), int(r["gamma_db"]), r["statistic"], r["method_a"], r["method_b"])
        vacc.setdefault(key, {})[r["set"]] = (r["verdict"], float(r["a_minus_b"]))
    for key, per in sorted(vacc.items()):
        c = count({s: v[0] for s, v in per.items()})
        vr.append(list(key) + [len(per), c["better"], c["worse"], c["tied"], f"{sum(v[1] for v in per.values()) / len(per):.5f}",
                               sets_of({s: v[0] for s, v in per.items()}, "better"), sets_of({s: v[0] for s, v in per.items()}, "worse"),
                               sets_of({s: v[0] for s, v in per.items()}, "tied")])
    write_new(pre + "_rate_verdicts.csv", ["group", "configuration", "gamma_db", "statistic", "method_a", "method_b", "n_sets", "better", "worse", "tied",
                                           "mean_a_minus_b", "sets_better", "sets_worse", "sets_tied"], vr)

    # ---- ar_auto
    ar = []
    for g in groups:
        rr = [r for r in auto if r["group"] == g]
        dd = [r["set"] for r in rr if r["ar_auto_choice"] == "ar_dd"]
        sel = [r["set"] for r in rr if r["ar_auto_choice"] == "ar_sel"]
        qc = {q: [r["set"] for r in rr if abs(float(r["selected_q_ar_dd"]) - q) < 1e-9] for q in (0.10, 0.25, 0.50)}
        ar.append([g, len(rr), len(dd), len(sel), " ".join(sorted(dd)), " ".join(sorted(sel))] + [len(qc[q]) for q in qc] + [" ".join(sorted(qc[q])) for q in qc])
    write_new(pre + "_auto.csv", ["group", "n_sets", "chose_ar_dd", "chose_ar_sel", "sets_ar_dd", "sets_ar_sel", "q_0.10", "q_0.25", "q_0.50", "sets_q_0.10", "sets_q_0.25",
                                  "sets_q_0.50"], ar)

    # ---- robustness: per group and method, over the sets
    rb, racc = [], {}
    for r in robust:
        racc.setdefault((r["group"], r["method"]), {})[r["set"]] = (float(r["median_overall_nmse_db"]), int(r["n_test_samples_overall_error_above_signal_power"]), int(r["n_test"]))
    for (g, m), per in sorted(racc.items()):
        rb.append([g, m, len(per), f4(sum(v[0] for v in per.values()) / len(per)), sum(v[1] for v in per.values()), sum(v[2] for v in per.values()),
                   " ".join(f"{s}:{v[1]}" for s, v in sorted(per.items()) if v[1])])
    write_new(pre + "_robust.csv", ["group", "method", "n_sets", "mean_over_sets_of_median_per_sample_overall_nmse_db", "n_test_samples_overall_error_above_signal_power_sum",
                                    "n_test_samples_sum", "sets_with_such_samples_and_count"], rb)
    rt, tacc = [], {}
    for r in roots:
        tacc.setdefault((r["group"], r["method"]), {})[r["set"]] = (float(r["share_test_samples_with_root_outside"]), float(r["median_largest_root_modulus"]),
                                                                    float(r["max_largest_root_modulus"]), r["q_label"], int(r["order_p"]))
    for (g, m), per in sorted(tacc.items()):
        rt.append([g, m, len(per), f"{sum(v[0] for v in per.values()) / len(per):.4f}", f"{sum(v[1] for v in per.values()) / len(per):.4f}", f"{max(v[2] for v in per.values()):.4f}",
                   " ".join(f"{s}:{v[0]:.3f}" for s, v in sorted(per.items()))])
    write_new(pre + "_roots.csv", ["group", "method", "n_sets", "mean_over_sets_of_share_with_root_outside", "mean_over_sets_of_median_largest_modulus",
                                   "max_over_sets_of_largest_modulus", "share_with_root_outside_per_set"], rt)
    dz = []
    for g in groups:
        rr = [r for r in auto if r["group"] == g]
        dz.append([g, len(rr), sum(1 for r in rr if r["selected_p_ar_dds"] == r["selected_p_ar_dd"] and abs(float(r["selected_q_ar_dds"]) - float(r["selected_q_ar_dd"])) < 1e-9),
                   sum(1 for r in rr if float(r["score_ar_dds"]) < float(r["score_ar_dd"])), sum(1 for r in rr if float(r["score_ar_dds"]) > float(r["score_ar_dd"])),
                   " ".join(f"{r['set']}:{float(r['selected_q_ar_dds']):.2f}/{r['selected_p_ar_dds']}" for r in rr)])
    write_new(pre + "_dds_choice.csv", ["group", "n_sets", "same_q_and_order_as_ar_dd", "sets_with_lower_selection_score_than_ar_dd", "sets_with_higher_selection_score_than_ar_dd",
                                        "q_and_order_of_ar_dds_per_set"], dz)

    # ---- Task 25: the order chosen by ar_ext against ar_sel, and the fitted gains
    ex, eacc = [], {}
    for r in ext:
        if int(r["selected"]):
            eacc.setdefault(r["group"], {})[r["set"]] = (int(r["order_p"]), int(r["selected_p_ar_sel"]), int(r["in_standard_grid"]))
    for g in groups:
        per = eacc.get(g, {})
        ex.append([g, len(per), sum(1 for v in per.values() if v[0] == v[1]), sum(1 for v in per.values() if not v[2]),
                   " ".join(f"{s}:{v[0]}/{v[1]}" for s, v in sorted(per.items()))])
    write_new(pre + "_ext_orders.csv", ["group", "n_sets", "ar_ext_order_equals_ar_sel_order", "ar_ext_order_outside_standard_grid", "order_ar_ext_over_order_ar_sel_per_set"], ex)
    gn, gacc = [], {}
    for r in gains:
        gacc.setdefault((r["group"], r["kind"], int(r["step"])), {})[r["set"]] = float(r["gain"])
    for (g, kind, step), per in sorted(gacc.items()):
        v = sorted(per.values())
        gn.append([g, kind, step, len(v), f"{sum(v) / len(v):.4f}", f"{v[0]:.4f}", f"{v[len(v) // 2]:.4f}", f"{v[-1]:.4f}"])
    write_new(pre + "_gains.csv", ["group", "kind", "step", "n_sets", "mean_over_sets", "min_over_sets", "median_over_sets", "max_over_sets"], gn)

    # ---- revision 25b: the choices on noisy data against the Task 20 choice, SGCS, the diagonal of the Gram matrix
    nzr = []
    for g in groups:
        for m in ("ar_sel", "ar_dds"):
            rr = [r for r in nz if r["group"] == g and r["method"] == m]
            same_o = sum(1 for r in rr if r["noisy_order"] == r["task20_order"])
            same_q = sum(1 for r in rr if r["noisy_q"] == r["task20_q"])
            same_o16 = sum(1 for r in rr if r["noisy16_order"] == r["task20_order"])
            same_q16 = sum(1 for r in rr if r["noisy16_q"] == r["task20_q"])
            nzr.append([g, m, len(rr), sum(int(r["noisy_same_as_task20"]) for r in rr), sum(int(r["noisy16_same_as_task20"]) for r in rr), same_o, same_q, same_o16, same_q16,
                        " ".join(f"{r['set']}:{r['task20_q']}/{r['task20_order']}|{r['noisy_q']}/{r['noisy_order']}|{r['noisy16_q']}/{r['noisy16_order']}" for r in sorted(rr, key=lambda r: r["set"]))])
    write_new(pre + "_nz_choices.csv", ["group", "method", "n_sets", "noisy_choice_equals_task20", "noisy16_choice_equals_task20", "noisy_same_order", "noisy_same_q", "noisy16_same_order",
                                        "noisy16_same_q", "per_set_task20_q_order_|_noisy_|_noisy16"], nzr)
    sg_acc, sg_rows = {}, []
    for r in sgcs:
        sg_acc.setdefault((r["group"], r["method"], int(r["step_0_is_the_mean_over_steps"])), {})[r["set"]] = float(r["sgcs_mean_over_test_half"])
    for (g, m, k), per in sorted(sg_acc.items()):
        v = sorted(per.values())
        sg_rows.append([g, m, k, len(v), f"{sum(v) / len(v):.5f}", f"{v[0]:.5f}", f"{v[len(v) // 2]:.5f}", f"{v[-1]:.5f}"])
    write_new(pre + "_sgcs.csv", ["group", "method", "step_0_is_the_mean_over_steps", "n_sets", "mean_over_sets", "min_over_sets", "median_over_sets", "max_over_sets"], sg_rows)
    gd_rows, gd_acc = [], {}
    for r in gram:
        gd_acc.setdefault((r["group"], int(r["order_p"])), {})[r["set"]] = (float(r["median_over_samples_of_mean_diagonal"]), float(r["p5_of_mean_diagonal"]), float(r["p95_of_mean_diagonal"]),
                                                                             float(r["median_ridge_over_mean_diagonal"]), float(r["smallest_diagonal_entry_over_samples"]))
    for (g, p_), per in sorted(gd_acc.items()):
        v = list(per.values())
        gd_rows.append([g, p_, len(v), f"{min(x[0] for x in v):.6g}", f"{sorted(x[0] for x in v)[len(v) // 2]:.6g}", f"{max(x[0] for x in v):.6g}", f"{min(x[1] for x in v):.6g}",
                        f"{max(x[2] for x in v):.6g}", f"{max(x[3] for x in v):.3e}", f"{min(x[4] for x in v):.6g}"])
    write_new(pre + "_gram_diag.csv", ["group", "order_p", "n_sets", "min_over_sets_of_median_mean_diagonal", "median_over_sets_of_median_mean_diagonal",
                                       "max_over_sets_of_median_mean_diagonal", "min_over_sets_of_p5", "max_over_sets_of_p95", "max_over_sets_of_median_ridge_over_diagonal",
                                       "smallest_diagonal_entry_of_any_sample"], gd_rows)

    if args.recheck:
        rc = []
        recheck(z, cells, diffs, rate, rated, steps, rsteps, rc, robust, roots, sgcs, nz, gram)
        write_new(pre + "_recheck.csv", ["unit", "max_abs_diff_nmse_db", "max_abs_diff_nmse_differences_db", "max_abs_diff_rate_loss", "max_abs_diff_rate_differences",
                                         "max_abs_diff_per_step_files", "max_abs_diff_robust_and_root_files"], rc)
        print(f"recheck: largest differences over {len(rc)} units: NMSE {max(float(r[1]) for r in rc):.2e} dB (the csv holds 4 decimals), NMSE differences "
              f"{max(float(r[2]) for r in rc):.2e} dB, rate loss {max(float(r[3]) for r in rc):.2e}, rate differences {max(float(r[4]) for r in rc):.2e} (the csv holds 6 decimals), "
              f"per-step files {max(float(r[5]) for r in rc):.2e}, robustness and root files {max(float(r[6]) for r in rc):.2e}")

    # ---- printed tables
    print(f"\nbootstrap (in the notebook): NMSE differences paired over samples and circular blocks of 50 consecutive samples, rate differences paired over groups of users; "
          "2,000 resamples, seed 1234; verdict from the wider interval (a minus b; better = a has the lower NMSE or the smaller rate loss)")
    for g in groups:
        print(f"\n=== {g}: mean over sets of NMSE dB on the test half (clean target) ===")
        for stat in ("overall", "step1"):
            rr = [r for r in mean_rows if r[0] == g and r[1] == stat]
            print(f"  {stat:<8} " + " ".join(f"{r[2]:>13}" for r in rr if r[2] in MAIN))
            print(f"  {'':<8} " + " ".join(f"{r[4]:>13}" for r in rr if r[2] in MAIN) + f"   (sets: {rr[0][3]})")
            print(f"  {'lowest':<8} " + " ".join(f"{r[5]:>13}" for r in rr if r[2] in MAIN))
        print("  verdict counts over the sets, overall NMSE (better / worse / tied; mean difference dB)")
        for (gg, stat, a, b), per in sorted(ver_acc.items()):
            if gg == g and stat == "overall" and (a, b) in {("ar_dd", "ar_sel"), ("blend_dd_fit", "blend_fit"), ("blend_fit", "model"), ("blend_dd_fit", "model"),
                                                          ("ar_dd", "model"), ("ar_sel", "model"), ("blend_dd_fit", "ar_dd"), ("blend_fit", "ar_sel"),
                                                          ("ar_auto", "model"), ("blend_auto_fit", "model"), ("model", "hold"),
                                                          ("ar_dds", "ar_dd"), ("ar_dds", "ar_sel"), ("ar_dds", "model"), ("blend_dds_fit", "model"), ("blend_dds_w16", "model"),
                                                          ("blend_dds_fit", "blend_dd_fit"), ("blend_dds_fit", "blend_fit"), ("blend_dds_fit", "ar_dds"), ("ar_sel_s", "ar_sel")} | set(NEW_PAIRS):
                c = count({s: v[0] for s, v in per.items()})
                print(f"    {a:>15} - {b:<12} {c['better']:>2} / {c['worse']:>2} / {c['tied']:>2}   {sum(v[1] for v in per.values()) / len(per):+8.3f}")
        print("  multi-user rate loss, gamma 10 dB, primary users, horizon average (bit/s/Hz per user, mean over sets)")
        print("  " + " ".join(f"{m:>13}" for m in RATE_METHODS))
        row = [next(r for r in rm if r[0] == g and r[1] == "primary" and r[2] == 10 and r[3] == "horizon_average" and r[4] == m) for m in RATE_METHODS]
        print("  " + " ".join(f"{float(r[6]):>13.4f}" for r in row))
        print("  verdict counts, rate loss at 10 dB, primary users, horizon average (better / worse / tied; mean difference)")
        for key, per in sorted(vacc.items()):
            if key[0] == g and key[1] == "primary" and key[2] == 10 and key[3] == "avg" and (key[4], key[5]) in {("ar_dd", "ar_sel"), ("blend_dd_fit", "blend_fit"),
                                                                                                                  ("blend_fit", "model"), ("blend_dd_fit", "model"),
                                                                                                                  ("model", "hold"), ("ar_dds", "ar_dd"), ("ar_dds", "ar_sel"), ("ar_dds", "model"),
                                                                                                                  ("blend_dds_fit", "model"), ("blend_dds_w16", "model"),
                                                                                                                  ("blend_dds_fit", "blend_dd_fit"), ("blend_dds_fit", "blend_fit"),
                                                                                                                  ("blend_dds_fit", "ar_dds")} | set(NEW_RATE_PAIRS):
                c = count({s: v[0] for s, v in per.items()})
                print(f"    {key[4]:>15} - {key[5]:<12} {c['better']:>2} / {c['worse']:>2} / {c['tied']:>2}   {sum(v[1] for v in per.values()) / len(per):+8.5f}")
        print("  new in Task 25, mean over sets of NMSE dB on the test half (overall, step 1)")
        for stat in ("overall", "step1"):
            rr = {r[2]: r for r in mean_rows if r[0] == g and r[1] == stat}
            print(f"  {stat:<8} " + " ".join(f"{m:>16}" for m in NEW_SHOWN + ['model', 'blend_dds_fit']))
            print(f"  {'':<8} " + " ".join(f"{float(rr[m][4]):>16.3f}" for m in NEW_SHOWN + ['model', 'blend_dds_fit']))
        print("  new NMSE pairs, step 1 and overall (better / worse / tied over the sets; mean difference dB)")
        for stat in ("step1", "overall"):
            for a, b in NEW_PAIRS:
                per = ver_acc.get((g, stat, a, b))
                if per:
                    c = count({s: v[0] for s, v in per.items()})
                    print(f"    {stat:<8} {a:>15} - {b:<16} {c['better']:>2} / {c['worse']:>2} / {c['tied']:>2}   {sum(v[1] for v in per.values()) / len(per):+8.3f}")
        print("  new in revision 25b, mean over sets of NMSE dB on the test half")
        for stat in ("overall", "step1"):
            rr = {r[2]: r for r in mean_rows if r[0] == g and r[1] == stat}
            for shown in NEW_SHOWN_B:
                print(f"  {stat:<8} " + " ".join(f"{m:>19}" for m in shown))
                print(f"  {'':<8} " + " ".join(f"{float(rr[m][4]):>19.3f}" for m in shown))
        print("  NMSE pairs of revision 25b, step 1 and overall (better / worse / tied over the sets; mean difference dB)")
        for stat in ("step1", "overall"):
            for a, b in NEW_PAIRS_B:
                per = ver_acc.get((g, stat, a, b))
                if per:
                    c = count({s: v[0] for s, v in per.items()})
                    print(f"    {stat:<8} {a:>21} - {b:<20} {c['better']:>2} / {c['worse']:>2} / {c['tied']:>2}   {sum(v[1] for v in per.values()) / len(per):+9.3f}")
        print("  multi-user rate loss of revision 25b, gamma 10 dB, primary users, horizon average (mean over sets) and its pairs (better / worse / tied; mean difference)")
        shown_r = ["model", "blend_dds_fit"] + NEW_RATE_B
        row = [next(r for r in rm if r[0] == g and r[1] == "primary" and r[2] == 10 and r[3] == "horizon_average" and r[4] == m) for m in shown_r]
        print("  " + " ".join(f"{m:>19}" for m in shown_r))
        print("  " + " ".join(f"{float(r[6]):>19.4f}" for r in row))
        for a, b in NEW_RATE_PAIRS_B:
            per = vacc.get((g, "primary", 10, "avg", a, b))
            if per:
                c = count({s: v[0] for s, v in per.items()})
                print(f"    {a:>21} - {b:<20} {c['better']:>2} / {c['worse']:>2} / {c['tied']:>2}   {sum(v[1] for v in per.values()) / len(per):+9.5f}")
        sg0 = {r[1]: r for r in sg_rows if r[0] == g and r[2] == 0}
        s1_ = {r[1]: r for r in sg_rows if r[0] == g and r[2] == 1}
        print("  SGCS against the clean channel, mean over sets (step 1; mean over the horizon)")
        print("  " + " ".join(f"{m:>17}" for m in SGCS_METHODS))
        print("  " + " ".join(f"{float(s1_[m][4]):>8.4f} {float(sg0[m][4]):>8.4f}" for m in SGCS_METHODS))
        for m in ("ar_sel", "ar_dds"):
            n_ = next(r for r in nzr if r[0] == g and r[1] == m)
            print(f"  {m}: the choice on the noisy selection half equals the Task 20 choice in {n_[3]} of {n_[2]} sets (same order in {n_[5]}, same q in {n_[6]}); on the first 16 samples in {n_[4]} "
                  f"(same order in {n_[7]}, same q in {n_[8]})")
        gd_ = [r for r in gd_rows if r[0] == g]
        if gd_:
            print("  diagonal of the Gram matrix of the AR fit (median over samples of the mean diagonal entry; over the sets: min / median / max), by order; ridge 0.001: " +
                  "; ".join(f"order {r[1]}: {r[3]} / {r[4]} / {r[5]} (largest ridge / diagonal {r[8]})" for r in gd_))
        e_ = next(r for r in ex if r[0] == g)
        print(f"  ar_ext chose the same order as ar_sel in {e_[2]} of {e_[1]} sets and an order outside the standard grid in {e_[3]}")
        g1 = [r for r in gn if r[0] == g and r[1] == "gain_fit"]
        if g1:
            print(f"  model_gain_fit: mean over sets of the gain at step 1 {float(g1[0][4]):.3f}, at the last step {float(g1[-1][4]):.3f} (range over sets at the last step {float(g1[-1][5]):.3f} to {float(g1[-1][7]):.3f})")
        print("  robustness (mean over sets of the median per-sample overall NMSE dB; samples with overall error above the signal power, summed over sets)")
        for m in ("hold", "ar_sel", "ar_dd", "ar_dds", "ar_sel_s", "ar_dds_refl", "model", "blend_dd_fit", "blend_dds_fit"):
            r = next(x for x in rb if x[0] == g and x[1] == m)
            print(f"    {m:>15} {float(r[3]):>9.3f} dB   {r[4]:>6} of {r[5]}")
        print("  largest root of the fitted AR before the projection (mean over sets of the share of test samples with a root outside / mean median modulus / largest modulus)")
        for m in ("ar_sel", "ar_dd", "ar_dds"):
            r = next(x for x in rt if x[0] == g and x[1] == m)
            print(f"    {m:>15} {float(r[3]):>7.3f} {float(r[4]):>8.4f} {float(r[5]):>9.4f}")
        d_ = next(r for r in dz if r[0] == g)
        print(f"  ar_dds chose the same (q, order) as ar_dd in {d_[2]} of {d_[1]} sets; its selection score is lower in {d_[3]} sets and higher in {d_[4]}")
        a = next(r for r in ar if r[0] == g)
        print(f"  ar_auto chose ar_dd in {a[2]} of {a[1]} sets, ar_sel in {a[3]}; q of ar_dd: 0.10 in {a[6]} sets, 0.25 in {a[7]}, 0.50 in {a[8]}")


if __name__ == "__main__":
    main()

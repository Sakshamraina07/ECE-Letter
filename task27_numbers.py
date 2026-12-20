"""Task 27, items B-E (and the full-precision cell values that task27_tables.py and task27_figures.py read).

    python task27_numbers.py            # computes everything, checks, then writes the new files
    python task27_numbers.py --dry      # computes and checks, writes nothing

Reads (never modifies): kaggle/task25_outputs.zip (task25/units/*.npz, the per-sample arrays of the 78 cells),
    results/kaggle_task25_cells.csv, kaggle_task25_diffs.csv, kaggle_task25_rate_diffs.csv.
Writes (new files only; a file that already exists is left alone and the script stops unless the new content is byte-identical):
    results/task27_pairs.csv         B  the new NMSE pairs, columns of kaggle_task25_diffs.csv (+ the u3b-minus-u3 pairs across units)
    results/task27_selfcheck.csv     B  the two pairs recomputed against kaggle_task25_diffs.csv, one row per cell, statistic and pair
    results/task27_u3b_u3_check.csv  B  per set: are the test samples of u3_<set> and u3b_<set> the same (powers, hold errors, VP and AR-N errors)
    results/task27_distribution.csv  C  per cell, method of A, statistic: mean / median / 90th percentile of the per-sample NMSE (dB), exceedances, n
    results/task27_autocorr.csv      D  autocorrelation of the per-sample step-1 error ratio of model and ar_vp, lags 1 10 25 50 100
    results/task27_counts.csv        E  better / tied / worse per (group or subgroup, pair, statistic) for NMSE and rate pairs

Method of B: exactly task25_core.nmse_diff_rows25 (per-sample ratio = error / power of the clean future, set value = 10 log10 of the mean ratio over the
test half, paired bootstrap over samples and circular block bootstrap of 50, 2,000 resamples, seed 1234, verdict from the wider of the two 95 % intervals),
only with other pairs. Across units the same resample indices are applied to the two cells (they hold the same test samples).
Distribution: the per-sample NMSE in dB is 10 log10(error / power) of the sample; the mean is the mean of these dB values (not the dB of the mean ratio; that
is the column pooled_db, the value of the cell tables). Exceedance = error larger than the signal power (ratio above 1).
Autocorrelation: r_k = sum_t (x_t - m)(x_{t+k} - m) / sum_t (x_t - m)^2 over the n_test samples in stored order, x = e1 / pow1 (linear).
"""
import csv
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd

import task15b_core as t15

R = "results"
ZIP = os.path.join("kaggle", "task25_outputs.zip")
DRY = "--dry" in sys.argv
OUT = {k: os.path.join(R, f"task27_{k}.csv") for k in ("pairs", "selfcheck", "u3b_u3_check", "distribution", "autocorr", "counts")}


def stop(msg):
    sys.exit("STOP: " + msg)


def db(x):
    return 10.0 * np.log10(x)


# ----------------------------------------------------------------------------- definitions
A_METHODS = ["hold", "ar_vp", "ar_dds_nz", "model", "blend_dds_nz_fit", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16", "model_gain_fit",
             "ar_sel_nz", "ar_ext"]
B_PAIRS = [("ar_vp", "model"), ("ar_vp", "hold"), ("ar_vp", "ar_dds_nz"), ("ar_vp", "ar_ext"), ("ar_sel_nz", "model"), ("ar_ext", "model"),
           ("blend_ext_fit", "model"), ("blend_dds_nz_fit", "blend_ext_fit")]
SELF_PAIRS = [("ar_sel", "model"), ("blend_dds_nz16", "blend_holddd_nz16")]
NEEDED = sorted(set(A_METHODS) | {m for p in B_PAIRS + SELF_PAIRS for m in p})
CSV_NMSE_PAIRS = [("ar_dds_nz", "ar_dds"), ("ar_sel_nz", "ar_sel"), ("ar_ext", "ar_sel"), ("ar_vp", "ar_sel"), ("ar_dds", "model"), ("model", "hold"),
                  ("model_gain_fit", "model"), ("blend_dds_nz_fit", "model"), ("blend_dds_nz16", "model"), ("blend_holddd_nz_fit", "model"),
                  ("blend_holddd_nz16", "model"), ("blend_dds_nz_fit", "blend_holddd_nz_fit"), ("blend_dds_nz16", "blend_holddd_nz16"),
                  ("blend_dds_nz_fit", "blend_dds_fit"), ("ar_dds_fq10", "ar_dds"), ("ar_dds_fq25", "ar_dds"), ("ar_dds_fq50", "ar_dds"),
                  ("ar_pad_g90", "ar_sel")]
CSV_RATE_PAIRS = [("ar_dds", "model"), ("blend_dds_nz_fit", "model"), ("blend_dds_nz16", "model"), ("blend_holddd_nz_fit", "model"),
                  ("blend_holddd_nz16", "model"), ("model_gain_fit", "model"), ("blend_dds_nz_fit", "blend_holddd_nz_fit"), ("blend_dds_nz16", "blend_holddd_nz16")]
CROSS_A, CROSS_B = "model@u3b", "model@u3"
LAGS = (1, 10, 25, 50, 100)
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
MEASURED, RAYTRACED, OTHER4 = {"RM_070703", "RM_070704"}, {"SionnaRT15"}, {"O1drone", "D17", "D18", "D19"}
TOL_DB = 1e-4

cells = pd.read_csv(os.path.join(R, "kaggle_task25_cells.csv"))
UNITS = cells[["group", "unit", "set"]].drop_duplicates().reset_index(drop=True)
if len(UNITS) != 78:
    stop(f"{len(UNITS)} units in kaggle_task25_cells.csv, expected 78")
GROUPS = list(dict.fromkeys(UNITS.group))
diffs = pd.read_csv(os.path.join(R, "kaggle_task25_diffs.csv"), dtype={"a_minus_b_db": float})
rdiffs = pd.read_csv(os.path.join(R, "kaggle_task25_rate_diffs.csv"))


def label_set(group, d):
    return d if group.startswith("u3") else PAPER[d]


def f4(x):
    return f"{x:.4f}"


# ----------------------------------------------------------------------------- per-unit pass
zf = zipfile.ZipFile(ZIP)
cache_idx = {}
pairs_rows, self_rows, dist_rows, acf_rows = [], [], [], []
store = {}                      # u3 / u3b units: what the cross-unit comparison needs
t0 = time.time()


def unit_arrays(unit):
    a = np.load(io.BytesIO(zf.read(f"task25/units/{unit}.npz")), allow_pickle=False)
    meta = json.loads(str(a["__meta__"]))
    return a, meta


def ratios(a, methods):
    p1, po = np.asarray(a["pow1"], np.float64), np.asarray(a["powo"], np.float64)
    return {m: (np.asarray(a["e1." + m], np.float64) / p1, np.asarray(a["eo." + m], np.float64) / po) for m in methods}


def boot_db(r_si, idxs):
    """10 log10 of the resample means of the per-sample ratios, for the paired and the block resamples."""
    return [10.0 * np.log10(r_si[idx].mean(axis=1)) for idx in idxs]


def diff_values(ra, rb, da, db_):
    point = db(float(ra.mean())) - db(float(rb.mean()))
    ci = []
    for k in range(2):
        d = da[k] - db_[k]
        ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
    return point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)


print(f"TASK 27 numbers: {len(UNITS)} units from {ZIP}{' (dry run)' if DRY else ''}", flush=True)
for iu, u in enumerate(UNITS.itertuples()):
    a, meta = unit_arrays(u.unit)
    n = int(np.asarray(a["pow1"]).shape[0])
    if n != meta["n_test"]:
        stop(f"{u.unit}: {n} test samples, meta n_test {meta['n_test']}")
    if n not in cache_idx:
        cache_idx[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    idxs = cache_idx[n]
    r = ratios(a, NEEDED)
    dbs = {(m, si): boot_db(r[m][si], idxs) for m in NEEDED for si in (0, 1)}
    for si, stat in ((0, "step1"), (1, "overall")):
        for ma, mb in B_PAIRS:
            pairs_rows.append((u.group, u.unit, u.set, stat, ma, mb) + diff_values(r[ma][si], r[mb][si], dbs[(ma, si)], dbs[(mb, si)]))
        for ma, mb in SELF_PAIRS:
            self_rows.append((u.group, u.unit, u.set, stat, ma, mb) + diff_values(r[ma][si], r[mb][si], dbs[(ma, si)], dbs[(mb, si)]))
    # C: distribution of the per-sample NMSE (dB)
    for m in A_METHODS:
        for si, stat in ((0, "step1"), (1, "overall")):
            x = r[m][si]
            if not np.all(np.isfinite(x)) or np.any(x <= 0):
                stop(f"{u.unit} {m} {stat}: non-positive or non-finite per-sample ratio")
            xd = db(x)
            dist_rows.append((u.group, u.unit, u.set, m, stat, n, float(xd.mean()), float(np.median(xd)), float(np.percentile(xd, 90)), int((x > 1.0).sum()),
                              db(float(x.mean()))))
    # D: autocorrelation of the per-sample step-1 ratio
    for m in ("model", "ar_vp"):
        x = r[m][0]
        xc = x - x.mean()
        den = float((xc * xc).sum())
        for k in LAGS:
            acf_rows.append((u.group, u.unit, u.set, m, k, float((xc[:-k] * xc[k:]).sum() / den), n))
    if u.group in ("u3_s20_r50", "u3b_s20_r50"):
        store[u.unit] = dict(set=u.set, group=u.group, n=n, pow1=np.asarray(a["pow1"], np.float64), powo=np.asarray(a["powo"], np.float64),
                             hold_e1=np.asarray(a["e1.hold"], np.float64), hold_eo=np.asarray(a["eo.hold"], np.float64),
                             vp_e1=np.asarray(a["e1.ar_vp"], np.float64), vp_eo=np.asarray(a["eo.ar_vp"], np.float64),
                             arn_e1=np.asarray(a["e1.ar_dds_nz"], np.float64), arn_eo=np.asarray(a["eo.ar_dds_nz"], np.float64),
                             raw_pow1=np.asarray(a["pow1"]), raw_hold=np.asarray(a["e1.hold"]), r_model=r["model"], dbs_model=[dbs[("model", 0)], dbs[("model", 1)]])
    if (iu + 1) % 13 == 0 or iu + 1 == len(UNITS):
        print(f"  {iu + 1}/{len(UNITS)} units, {time.time() - t0:.0f} s", flush=True)

# ----------------------------------------------------------------------------- B: self-check against kaggle_task25_diffs.csv
PCOLS = ["a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi", "wide_lo", "wide_hi"]
dkey = {(r.unit, r.statistic, r.method_a, r.method_b): r for r in diffs.itertuples()}
sc_out, worst, n_verdict_diff = [], 0.0, 0
for row in self_rows:
    g, unit, d, stat, ma, mb = row[:6]
    ref = dkey.get((unit, stat, ma, mb))
    if ref is None:
        stop(f"self-check: no row for {unit} {stat} {ma} - {mb} in kaggle_task25_diffs.csv")
    mine = dict(zip(PCOLS, row[6:13]))
    dmax = max(abs(mine[c] - getattr(ref, c)) for c in PCOLS)
    worst = max(worst, dmax)
    same = row[13] == ref.verdict
    n_verdict_diff += (not same)
    sc_out.append((g, unit, d, stat, ma, mb, f4(mine["a_minus_b_db"]), f"{ref.a_minus_b_db:.4f}", f"{dmax:.6f}", row[13], ref.verdict, int(same)))
print(f"\nSELF-CHECK ar_sel - model and blend_dds_nz16 - blend_holddd_nz16 against kaggle_task25_diffs.csv: {len(sc_out)} rows "
      f"(78 cells x 2 statistics x 2 pairs); verdict differs in {n_verdict_diff}; largest difference over the point value and the six interval ends {worst:.6f} dB "
      f"(limit {TOL_DB})")
if n_verdict_diff or worst > TOL_DB:
    stop("self-check failed; nothing written")

# ----------------------------------------------------------------------------- B: across units, WiFo-2 minus WiFo on the 18 WiFo sets
chk_rows, cross_rows = [], []
sets18 = [u.set for u in UNITS.itertuples() if u.group == "u3_s20_r50"]
if sets18 != [u.set for u in UNITS.itertuples() if u.group == "u3b_s20_r50"]:
    stop("u3 and u3b do not list the same sets in the same order")
for d in sets18:
    s3, s3b = store[f"u3_{d}"], store[f"u3b_{d}"]
    same_samples = (s3["n"] == s3b["n"] and np.array_equal(s3["raw_pow1"], s3b["raw_pow1"]) and np.array_equal(s3["powo"], s3b["powo"])
                    and np.array_equal(s3["raw_hold"], s3b["raw_hold"]) and np.array_equal(s3["hold_eo"], s3b["hold_eo"]))

    def mx(k):
        return float(np.max(np.abs(s3[k] - s3b[k]) / np.abs(s3[k])))
    chk_rows.append((d, s3["n"], int(np.array_equal(s3["raw_pow1"], s3b["raw_pow1"])), int(np.array_equal(s3["powo"], s3b["powo"])),
                     int(np.array_equal(s3["raw_hold"], s3b["raw_hold"])), int(np.array_equal(s3["hold_eo"], s3b["hold_eo"])),
                     f"{mx('vp_e1'):.3e}", f"{mx('vp_eo'):.3e}", f"{mx('arn_e1'):.3e}", f"{mx('arn_eo'):.3e}", int(same_samples)))
    if not same_samples:
        stop(f"u3_{d} and u3b_{d} do not hold the same test samples (powers or hold errors differ); nothing written")
    for si, stat in ((0, "step1"), (1, "overall")):
        cross_rows.append(("u3b_minus_u3_s20_r50", f"u3b_{d}|u3_{d}", d, stat, CROSS_A, CROSS_B)
                          + diff_values(s3b["r_model"][si], s3["r_model"][si], s3b["dbs_model"][si], s3["dbs_model"][si]))
print(f"CROSS-UNIT CHECK u3_<set> vs u3b_<set> on {len(sets18)} sets: powers (step 1, overall) and hold errors (step 1, overall) bit-identical in "
      f"{sum(r[-1] for r in chk_rows)} of {len(chk_rows)} sets; largest relative difference of the VP error {max(float(r[6]) for r in chk_rows):.2e} (step 1), "
      f"AR-N error {max(float(r[8]) for r in chk_rows):.2e} (step 1)")

# ----------------------------------------------------------------------------- E: counts
pairs_hdr = ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi", "wide_lo", "wide_hi", "verdict"]
all_pair_rows = pairs_rows + cross_rows
pairs_out = [list(r[:6]) + [f4(x) for x in r[6:13]] + [r[13]] for r in all_pair_rows]

# every pair of a NMSE kind into one table: scope, setting, pair, statistic, group, unit, set, diff, verdict
rec = []
for r in pairs_out:
    rec.append(("nmse", "-", f"{r[4]} - {r[5]}", r[3], r[0], r[1], r[2], float(r[6]), r[13]))
for ma, mb in CSV_NMSE_PAIRS:
    sub = diffs[(diffs.method_a == ma) & (diffs.method_b == mb)]
    if len(sub) != 2 * 78:
        stop(f"kaggle_task25_diffs.csv has {len(sub)} rows for {ma} - {mb}, expected 156")
    for r in sub.itertuples():
        rec.append(("nmse", "-", f"{ma} - {mb}", r.statistic, r.group, r.unit, r.set, float(r.a_minus_b_db), r.verdict))
umax = rdiffs.groupby(["group", "set"]).users.max().to_dict()
RATE_SETTINGS = (("main_g10_Umax", 10, "max"), ("g0_Umax", 0, "max"), ("g20_Umax", 20, "max"), ("g10_U2", 10, 2))
for ma, mb in CSV_RATE_PAIRS:
    sub = rdiffs[(rdiffs.method_a == ma) & (rdiffs.method_b == mb)]
    for name, gam, us in RATE_SETTINGS:
        for r in sub[sub.gamma_db == gam].itertuples():
            um = umax[(r.group, r.set)]
            if (us == "max" and r.users != um) or (us == 2 and (r.users != 2 or um <= 2)):
                continue
            rec.append(("rate", name, f"{ma} - {mb}", r.statistic, r.group, r.unit, r.set, float(r.a_minus_b), r.verdict))
R_ = pd.DataFrame(rec, columns=["scope", "setting", "pair", "statistic", "group", "unit", "set", "diff", "verdict"])
R_["snr"] = R_.group.str.extract(r"_s(\d+)_")[0].astype(int)
R_["horizon"] = R_.group.str.extract(r"_r(\d+)$")[0].map({"50": 8, "25": 4})
is_w2 = R_.group.str.startswith("u1_")
SCOPES = [(g, R_.group == g) for g in GROUPS]
SCOPES += [("u3b_minus_u3_s20_r50", R_.group == "u3b_minus_u3_s20_r50")]
SCOPES += [("wifo2_all(u1_*)", is_w2), ("wifo2_snr20", is_w2 & (R_.snr == 20)), ("wifo2_snr10", is_w2 & (R_.snr == 10)),
           ("wifo2_horizon8(r50)", is_w2 & (R_.horizon == 8)), ("wifo2_horizon4(r25)", is_w2 & (R_.horizon == 4)),
           ("wifo2_measured(RMC8,RMC9)", is_w2 & R_.set.isin(MEASURED)), ("wifo2_raytraced(RTC3)", is_w2 & R_.set.isin(RAYTRACED)),
           ("wifo2_other4(DEC3,QC17,QC18,QC19)", is_w2 & R_.set.isin(OTHER4))]
PAIR_ORDER = list(dict.fromkeys(R_.pair))
counts, order_key = [], 0
for scope in ("nmse", "rate"):
    for setting in list(dict.fromkeys(R_[R_.scope == scope].setting)):
        for pair in PAIR_ORDER:
            for stat in (("step1", "overall") if scope == "nmse" else ("step1", "avg")):
                for sname, mask in SCOPES:
                    sub = R_[mask & (R_.scope == scope) & (R_.setting == setting) & (R_.pair == pair) & (R_.statistic == stat)]
                    if sub.empty:
                        continue
                    lab = [(label_set(g, s) if sname in [x for x, _ in SCOPES[:9]] or sname.startswith("u3b_minus") else f"{label_set(g, s)}@{snr}dB,h{h}")
                           for g, s, snr, h in zip(sub.group, sub.set, sub.snr, sub.horizon)]
                    v = {k: ";".join(l for l, vv in zip(lab, sub.verdict) if vv == k) for k in ("better", "tied", "worse")}
                    counts.append((scope, setting, sname, pair, stat, len(sub), int((sub.verdict == "better").sum()), int((sub.verdict == "tied").sum()),
                                   int((sub.verdict == "worse").sum()), sub["diff"].min(), sub["diff"].max(), v["better"], v["tied"], v["worse"]))
counts_hdr = ["scope", "setting", "group_or_subgroup", "pair_a_minus_b", "statistic", "n_cells", "better", "tied", "worse", "smallest_difference",
              "largest_difference", "sets_better", "sets_tied", "sets_worse"]
counts_out = [list(r[:9]) + [f"{r[9]:.6g}" if r[0] == "rate" else f4(r[9]), f"{r[10]:.6g}" if r[0] == "rate" else f4(r[10])] + list(r[11:]) for r in counts]

# ----------------------------------------------------------------------------- write
dist_hdr = ["group", "unit", "set", "method", "statistic", "n", "mean_db", "median_db", "p90_db", "n_error_above_power", "pooled_db"]
dist_out = [list(r[:6]) + [f4(x) for x in r[6:9]] + [r[9], f"{r[10]:.6f}"] for r in dist_rows]
acf_hdr = ["group", "unit", "set", "method", "lag", "autocorrelation", "n"]
acf_out = [list(r[:5]) + [f"{r[5]:.6f}", r[6]] for r in acf_rows]
sc_hdr = ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db_here", "a_minus_b_db_kaggle_task25_diffs", "largest_abs_difference_over_point_and_six_interval_ends",
          "verdict_here", "verdict_kaggle_task25_diffs", "same_verdict"]
chk_hdr = ["set", "n_test", "pow1_identical", "powo_identical", "hold_e1_identical", "hold_eo_identical", "vp_e1_max_rel_diff", "vp_eo_max_rel_diff",
           "ar_dds_nz_e1_max_rel_diff", "ar_dds_nz_eo_max_rel_diff", "same_test_samples"]


def text(head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


FILES = {"pairs": (pairs_hdr, pairs_out), "selfcheck": (sc_hdr, sc_out), "u3b_u3_check": (chk_hdr, chk_rows), "distribution": (dist_hdr, dist_out),
         "autocorr": (acf_hdr, acf_out), "counts": (counts_hdr, counts_out)}
print("\nFILES" + (" (dry run, nothing written)" if DRY else ""))
for k, (h, rows) in FILES.items():
    t = text(h, rows)
    p = OUT[k]
    if DRY:
        print(f"  {p}: {len(rows)} rows, {len(t.encode()):,} bytes (would be written)")
        continue
    if os.path.exists(p):
        if open(p, newline="").read() != t:
            stop(f"{p} exists with different content; nothing is overwritten")
        print(f"  {p}: exists, identical, left as it is")
    else:
        with open(p, "x", newline="") as f:
            f.write(t)
        print(f"  {p}: written, {len(rows)} rows, {os.path.getsize(p):,} bytes")

# ----------------------------------------------------------------------------- what the report quotes
print("\nD  SAMPLE ORDER: every unit stores the test half in the order of the stream (task25_core.run_cell25 fills err_*[i:j] block by block from "
      "task15b_core.noisy_stream, which yields the samples in file order; the samples are the first n of the test file, kaggle/task25_cells_units.py "
      "read_pt_samples(f, hdr, 0, n); the first n_sel = n/2 select, the second half is stored in the order n_sel .. n-1). Only the user groups of the rate arrays "
      "are shuffled (task17_core MU_SEED).")
ac = pd.DataFrame(acf_rows, columns=["group", "unit", "set", "method", "lag", "r", "n"])
print("   autocorrelation over the 78 cells: median [min, max]")
for m in ("model", "ar_vp"):
    print("   " + m.ljust(6) + "  ".join(f"lag {k}: {ac[(ac.method == m) & (ac.lag == k)].r.median():+.3f} [{ac[(ac.method == m) & (ac.lag == k)].r.min():+.3f}, "
                                         f"{ac[(ac.method == m) & (ac.lag == k)].r.max():+.3f}]" for k in LAGS))
C = pd.DataFrame(counts, columns=counts_hdr)
print("\nE  COUNTS (nmse): better / tied / worse, smallest and largest difference (dB) [n_cells]")
for pair in ("ar_vp - model", "ar_dds - model", f"{CROSS_A} - {CROSS_B}"):
    for stat in ("step1", "overall"):
        sub = C[(C.scope == "nmse") & (C.pair_a_minus_b == pair) & (C.statistic == stat)]
        print(f"  {pair}, {stat}")
        for r in sub.itertuples():
            print(f"    {r.group_or_subgroup:<38} {r.better:>2} / {r.tied:>2} / {r.worse:>2}   [{r.smallest_difference:+.4f}, {r.largest_difference:+.4f}]  n={r.n_cells}")
print(f"\nTotal time {time.time() - t0:.0f} s")

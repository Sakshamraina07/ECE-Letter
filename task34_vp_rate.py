"""Task 34: the multi-user rate loss of the vector Prony predictor (ar_vp), which Task 25 computed for the NMSE only.

CPU only, no model is run. The squared generalised cosine similarity (SGCS) of ar_vp is computed as well. For every distinct test cell of Task 25 (a test set at one noise level and one history / horizon split; 28 on the WiFo-2 sets,
18 on the WiFo sets) the script

  1. reads the clean test file (size and sha256 as pinned in README.md) and rebuilds the noisy stream of Task 25 (task15b_core.noisy_stream: same seed, block
     size, power reference and noise mode as recorded in the unit files of Task 25);
  2. recomputes the ar_vp and hold predictions with the functions of Task 25 (task25_core.vp_predict, baselines_wifo.predict_hold);
  3. computes the rate loss of both with task17_core.mu_cell (same user groups, precoder, gammas and group sizes as every other method) and their SGCS against
     the clean channel with task25_core.sgcs;
  4. CHECKS the rebuild against the unit files of Task 25 before anything is written:
       power reference equal; per-sample ar_vp error and power (step 1 and horizon mean) equal to the stored float32 arrays; user groups equal;
       perfect-CSI rate, the rate loss of hold and the SGCS of hold equal to the stored arrays. A failed check stops the script;
  5. compares the rate loss of ar_vp with the stored per-group rate loss of the other methods of every Task 25 unit that shares the cell (paired bootstrap over
     groups, 2,000 resamples, seed 1234, verdict from the 95% interval: the procedure of task25_core.mu_diff_rows25). The ar_vp loss enters as float32, the
     precision in which the unit files hold every other method.

Outputs (in --out):
  task34_vp_rate.csv         one row per unit, group size and gamma: mean rate loss of ar_vp (the columns of kaggle_task25_rate.csv)
  task34_vp_rate_diffs.csv   ar_vp minus each other method (the columns of kaggle_task25_rate_diffs.csv)
  task34_vp_rate_steps.csv   mean rate loss of ar_vp per future step at the primary gamma
  task34_vp_sgcs.csv         mean SGCS of ar_vp per future step (the columns of kaggle_task25_sgcs.csv)
  task34_checks.csv          the checks of step 4, one row per cell
  task34_vp_groups.npz       the per-group rate loss of ar_vp [groups, 2] (step 1, horizon mean) for every cell, group size and gamma, and its per-sample SGCS
                             (step 1, horizon mean), float32

Usage:  python task34_vp_rate.py --data DATA --units UNITS --out OUT [--download] [--only SET ...]
  DATA   folder with w2/<set>/X_test.pt (WiFo-2 test sets) and w1/<set>/X_test.mat (WiFo test sets); --download fetches missing files from Hugging Face
         at the pinned revisions (about 6 GB in all)
  UNITS  the folder task25/units of kaggle/task25_outputs.zip (unpacked)
"""
import argparse
import csv
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import baselines_wifo as bw          # noqa: E402
import task15b_core as t15           # noqa: E402
import task17_core as t17            # noqa: E402
import task25_core as t25            # noqa: E402
import wifo_eval as we               # noqa: E402

W2_REPO, W2_REV = "pku-pcni-lab/WiFo-2", "d624bd7211a3c12c5599f3d0fdde16b0c452a414"
W1_REPO, W1_REV = "liuboxun/WiFo-dataset", "59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6"
W2_SETS = ["RM_070703", "RM_070704", "D17", "SionnaRT15", "D18", "D19", "O1drone"]
W1_SETS = ["D%d" % i for i in range(1, 19)]
OTHERS = ["model", "hold", "ar_sel", "ar_dds", "blend_dds_nz_fit", "blend_holddd_nz_fit"]      # ar_vp is compared with these stored methods
SAME_KEYS = ["n", "n_sel", "T", "A", "K", "L", "snr_db", "ratio", "noise_mode", "noise_seed", "block", "power_reference", "mu_users", "mu_seed"]
TOL_F32 = 2e-6          # relative: the stored arrays are float32 copies of the float64 values recomputed here
TOL_RATE = 2e-6         # absolute: the stored rates and losses (bit/s/Hz) and SGCS values are float32


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def pins():
    """{(family, set): (path in the repository, bytes, sha256)} from the two tables of README.md."""
    text = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
    out = {}
    for name, path, size, sha in re.findall(r"^\| (\S+)(?: \([^)]*\))? \| (\S+/X_test\.(?:mat|pt)) \| ([\d,]+) \| `([0-9a-f]{64})` \|$", text, re.M):
        out[("WiFo" if path.endswith(".mat") else "WiFo-2", name)] = (path, int(size.replace(",", "")), sha)
    if len(out) != 25:
        raise RuntimeError("STOP: %d pinned test files found in README.md, expected 25" % len(out))
    return out


def cells():
    """[(family, set, snr, percent, [unit names])]: the distinct cells of Task 25 and the units that share each."""
    out = []
    for d in W2_SETS:
        for snr in (20, 10):
            for pct in (50, 25):
                units = ["u1_%s_s%d_r%d" % (d, snr, pct)] + (["u1c_%s_s20_r%d" % (d, pct)] if snr == 20 else [])
                out.append(("WiFo-2", d, snr, pct, units))
    for d in W1_SETS:
        out.append(("WiFo", d, 20, 50, ["u3_%s" % d, "u3b_%s" % d]))
    return out


def group_of(unit, d):
    return unit.replace("_" + d, "") if unit.startswith(("u1_", "u1c_")) else unit.split("_")[0] + "_s20_r50"


def local_path(data, family, d):
    return os.path.join(data, "w2", d, "X_test.pt") if family == "WiFo-2" else os.path.join(data, "w1", d, "X_test.mat")


def load_clean(data, family, d, pin, download):
    """(x, mean square of the whole file): x float32 [n, 2, T, A, K] (WiFo-2) or a baselines_wifo.CleanSource (WiFo), as in the Task 25 notebook."""
    path = local_path(data, family, d)
    rel, size, sha = pin
    if download:
        repo, rev = (W2_REPO, W2_REV) if family == "WiFo-2" else (W1_REPO, W1_REV)
        t15.download("https://huggingface.co/datasets/%s/resolve/%s/%s" % (repo, rev, rel), path, size, sha, log=log)
    if not os.path.exists(path):
        raise RuntimeError("STOP: %s is missing (use --download)" % path)
    if os.path.getsize(path) != size or t15.sha256_file(path) != sha:
        raise RuntimeError("STOP: content differs: %s is not the pinned file (%d bytes, sha256 %s)" % (path, size, sha))
    if family == "WiFo-2":
        f = t15.FileFetcher(path)
        hdr = t15.read_pt_header(f)
        x = t15.read_pt_samples(f, hdr, 0, hdr["shape"][0])
        return x, t15.mean_square(x)
    we.DATA_DIR = os.path.join(data, "w1")                    # wifo_eval.mat_path(d) = DATA_DIR/d/X_test.mat
    src = bw.CleanSource(d)
    return src, src.mean_square()


def run_cell(x, ms, meta):
    """ar_vp and hold on the noisy stream of the cell. Returns the per-sample test-half errors of ar_vp, the powers, and the multi-user result."""
    n, n_sel, T, A, K, L = (int(meta[k]) for k in ("n", "n_sel", "T", "A", "K", "L"))
    fut = T - L
    if tuple(x.shape) != (n, 2, T, A, K):
        raise RuntimeError("STOP: the file has shape %s, the unit says %s" % (tuple(x.shape), (n, 2, T, A, K)))
    err_vp, pw = np.empty((n, fut)), np.empty((n, fut))
    keep = {"cfut": [], "last": [], "vp": []}
    nonfinite = 0
    for i, clean, noisy, _noise in t15.noisy_stream(x, ms, int(meta["noise_seed"]), int(meta["block"]), float(meta["snr_db"]), meta["noise_mode"]):
        j = i + clean.shape[0]
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        xs = bw.to_series(noisy[:, :, :L])
        pr = bw.from_series(t25.vp_predict(xs, fut), A, K)
        nonfinite += int((~np.isfinite(pr).all(axis=(1, 2, 3, 4))).sum())
        _, err_vp[i:j], _, pw[i:j] = bw.score(pr, cf, nf)
        if j > n_sel:
            lo = max(n_sel - i, 0)
            keep["cfut"].append(cf[lo:].copy())
            keep["last"].append(noisy[lo:, :, L - 1].copy())
            keep["vp"].append(pr[lo:].astype(np.float32))      # float32, as Task 25 keeps the predictions of every classical method
    cfut, last, pvp = (np.concatenate(keep[k], axis=0) for k in ("cfut", "last", "vp"))
    fns = {"hold": lambda: np.repeat(last[:, :, None], fut, axis=2), "ar_vp": lambda: pvp}
    U0, users_list = t17.mu_users(A)
    if list(users_list) != list(meta["mu_users"]):
        raise RuntimeError("STOP: group sizes %s here, %s in the unit" % (users_list, meta["mu_users"]))
    mu = t17.mu_cell(cfut, fns, ms, users_list, seed=int(meta["mu_seed"]))
    sg = {m: t25.sgcs(fn(), cfut) for m, fn in fns.items()}          # [n_test, fut], against the clean channel, as in Task 25
    return err_vp[n_sel:], pw[n_sel:], mu, nonfinite, sg


def rel_max(mine, stored):
    stored = np.asarray(stored, np.float64)
    return float(np.max(np.abs(np.asarray(mine, np.float64) - stored) / np.abs(stored)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="set names (file names of the repositories); default: all 25")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pin = pins()
    plan = [c for c in cells() if args.only is None or c[1] in args.only]
    gam = [int(g) for g in t17.MU_GAMMAS_DB]
    rate_rows, diff_rows, step_rows, sgcs_rows, check_rows, groups_out = [], [], [], [], [], {}
    loaded = {}
    t_all = time.time()
    for family, d, snr, pct, units in plan:
        t0 = time.time()
        unit_data = {u: t15.load_unit(os.path.join(args.units, u + ".npz")) for u in units}
        meta = unit_data[units[0]][1]
        for u in units[1:]:                                    # the units that share the cell must describe the same cell
            for k in SAME_KEYS:
                if unit_data[u][1][k] != meta[k]:
                    raise RuntimeError("STOP: %s and %s differ in %s" % (units[0], u, k))
        if (family, d) not in loaded:
            loaded.clear()
            loaded[(family, d)] = load_clean(args.data, family, d, pin[(family, d)], args.download)
        x, ms = loaded[(family, d)]
        ms_rel = abs(ms / float(meta["power_reference"]) - 1.0)
        e_vp, pw, mu, nonfinite, sg = run_cell(x, ms, meta)
        chk = dict(family=family, set=d, snr_db=snr, ratio_percent=pct, units=" ".join(units), n_test=e_vp.shape[0], power_reference=ms,
                   power_reference_rel_diff=ms_rel, vp_nonfinite_samples=nonfinite, vp_e1_rel=0.0, vp_eo_rel=0.0, pow1_rel=0.0, powo_rel=0.0,
                   groups_equal=True, perfect_abs=0.0, hold_loss_abs=0.0, hold_sgcs_abs=0.0, oracle_loss_max=max(r["oracle_loss_max"] for r in mu.values()))
        for u in units:
            a = unit_data[u][0]
            chk["vp_e1_rel"] = max(chk["vp_e1_rel"], rel_max(e_vp[:, 0], a["e1.ar_vp"]))
            chk["vp_eo_rel"] = max(chk["vp_eo_rel"], rel_max(e_vp.mean(axis=1), a["eo.ar_vp"]))
            chk["pow1_rel"] = max(chk["pow1_rel"], rel_max(pw[:, 0], a["pow1"]))
            chk["powo_rel"] = max(chk["powo_rel"], rel_max(pw.mean(axis=1), a["powo"]))
            chk["hold_sgcs_abs"] = max(chk["hold_sgcs_abs"], float(np.abs(sg["hold"][:, 0] - a["sgcs.s1.hold"]).max()),
                                       float(np.abs(sg["hold"].mean(axis=1) - a["sgcs.so.hold"]).max()), float(np.abs(sg["hold"].mean(axis=0) - a["sgcs.step.hold"]).max()))
            for U, r in mu.items():
                chk["groups_equal"] = chk["groups_equal"] and bool(np.array_equal(r["idx"], a["mu.u%d.groups" % U]))
                for g in gam:
                    key = "mu.u%d.g%d." % (U, g)
                    chk["perfect_abs"] = max(chk["perfect_abs"], float(np.abs(r["perfect"][float(g)] - a[key + "perfect"]).max()))
                    chk["hold_loss_abs"] = max(chk["hold_loss_abs"], float(np.abs(r["loss"]["hold"][float(g)] - a[key + "hold"]).max()))
        ok = (ms_rel <= 1e-12 and nonfinite == int(meta["vp_nonfinite_samples"]) and chk["groups_equal"] and chk["oracle_loss_max"] == 0.0
              and max(chk["vp_e1_rel"], chk["vp_eo_rel"], chk["pow1_rel"], chk["powo_rel"]) <= TOL_F32
              and max(chk["perfect_abs"], chk["hold_loss_abs"], chk["hold_sgcs_abs"]) <= TOL_RATE)
        chk["ok"] = ok
        check_rows.append(chk)
        if not ok:
            raise RuntimeError("STOP: the rebuild of %s does not reproduce Task 25: %s" % (units[0], chk))
        cell = "%s|%s|s%d|r%d" % (family, d, snr, pct)
        for U, r in mu.items():
            ng = r["idx"].shape[0]
            idx = t15.boot_indices(ng)
            for g in gam:
                l_vp = r["loss"]["ar_vp"][float(g)].astype(np.float32)
                groups_out["%s|u%d|g%d" % (cell, U, g)] = l_vp
                l_vp = l_vp.astype(np.float64)
                pf = r["perfect"][float(g)]
                for u in units:
                    a = unit_data[u][0]
                    rate_rows.append((group_of(u, d), u, d, U, g, "ar_vp", ng, float(l_vp[:, 0].mean()), float(l_vp[:, 1].mean()),
                                      float(pf[:, 0].mean()), float(pf[:, 1].mean())))
                    for si, stat in ((0, "step1"), (1, "avg")):
                        ba = l_vp[:, si][idx].mean(axis=1)
                        for m in OTHERS:
                            lb = np.asarray(a["mu.u%d.g%d.%s" % (U, g, m)], np.float64)
                            dd = ba - lb[:, si][idx].mean(axis=1)
                            lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
                            diff_rows.append((group_of(u, d), u, d, U, g, stat, "ar_vp", m, float(l_vp[:, si].mean() - lb[:, si].mean()), lo, hi,
                                              t15.verdict(lo, hi)))
            for u in units:
                for k, v in enumerate(r["loss_step"]["ar_vp"]):
                    step_rows.append((group_of(u, d), u, d, U, int(t17.MU_PRIMARY_DB), "ar_vp", k + 1, float(v), float(r["perfect_step"][k])))
        st = sg["ar_vp"].mean(axis=0)
        for u in units:
            sgcs_rows.extend((group_of(u, d), u, d, "ar_vp", k, float(v)) for k, v in [(k + 1, v) for k, v in enumerate(st)] + [(0, st.mean())])
        groups_out["%s|sgcs_s1" % cell] = sg["ar_vp"][:, 0].astype(np.float32)
        groups_out["%s|sgcs_so" % cell] = sg["ar_vp"].mean(axis=1).astype(np.float32)
        log("%-34s ok: power reference rel %.1e; ar_vp error rel %.1e / %.1e; hold rate loss abs %.1e; perfect abs %.1e; hold SGCS abs %.1e; %.0f s"
            % (cell, ms_rel, chk["vp_e1_rel"], chk["vp_eo_rel"], chk["hold_loss_abs"], chk["perfect_abs"], chk["hold_sgcs_abs"], time.time() - t0))

    def write(name, header, rows):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("task34_vp_rate.csv", ["group", "unit", "set", "users", "gamma_db", "method", "n_groups", "rate_loss_step1", "rate_loss_horizon_average",
                                 "rate_perfect_step1", "rate_perfect_horizon_average"],
          [r[:7] + tuple("%.9g" % v for v in r[7:]) for r in rate_rows])
    write("task34_vp_rate_diffs.csv", ["group", "unit", "set", "users", "gamma_db", "statistic", "method_a", "method_b", "a_minus_b", "lo", "hi", "verdict"],
          [r[:8] + tuple("%.9g" % v for v in r[8:11]) + (r[11],) for r in diff_rows])
    write("task34_vp_rate_steps.csv", ["group", "unit", "set", "users", "gamma_db", "method", "step", "rate_loss", "rate_perfect"],
          [r[:7] + tuple("%.9g" % v for v in r[7:]) for r in step_rows])
    write("task34_vp_sgcs.csv", ["group", "unit", "set", "method", "step_0_is_the_mean_over_steps", "sgcs_mean_over_test_half"],
          [r[:5] + ("%.6f" % r[5],) for r in sgcs_rows])
    keys = list(check_rows[0].keys())
    write("task34_checks.csv", keys, [[("%.6g" % c[k]) if isinstance(c[k], float) else c[k] for k in keys] for c in check_rows])
    np.savez(os.path.join(args.out, "task34_vp_groups.npz"), **groups_out)
    log("%d cells, all checks passed; %d rate rows, %d difference rows; %.1f min" % (len(check_rows), len(rate_rows), len(diff_rows), (time.time() - t_all) / 60))


if __name__ == "__main__":
    main()

"""Task 38: vector Prony with the Tufts-Kumaresan truncation ("VP-TK"). CPU only, no model is run.

Yin et al. 2020 (the source of the vector Prony predictor, Algorithm 1) propose to combine it, for noisy samples, with a denoising method whose first
ingredient is the Tufts-Kumaresan method: take the singular value decomposition of the sample matrix of the linear prediction equations and remove the
contributions of the small singular values (their Section IV). ar_vp of Task 25 is Algorithm 1 without it: w = pinv(A) y with all L - 1 singular values.

Here, for every distinct test cell of Task 25 (46 cells), the coefficients are computed from the r largest singular values of A only,
    A = U S V^H (per sample; A: [series, L - 1]),   w_r = V_r S_r^-1 U_r^H y,   r = 1 ... L - 1,
and rolled forward exactly as ar_vp (task20_core.ar_roll). r = L - 1 is ar_vp. One rank per cell is chosen WITHOUT CLEAN DATA: the r with the lowest mean
noisy overall error ratio on the selection half (the rule of task25_core.pick_ar_order; ties: the smaller r). The second ingredient of Yin et al. (a noise
power estimate from the long-term covariance of the samples) is not used.

A second variant, "vp_tk99", applies the rule that Yin et al. give for the truncation (their Eq. (61)): per sample, the smallest number of singular
values whose sum is at least gamma_tk = 0.99 of the sum of all. It has nothing to choose. NMSE only.

The script
  1. rebuilds the noisy stream of Task 25 (as task34_vp_rate.py) and scores every rank on every sample (pass 1);
  2. CHECKS that r = L - 1 reproduces the stored per-sample errors of ar_vp (float32, relative 2e-6) and the stored powers; a failed check stops it;
  3. recomputes the predictions of the chosen rank on the test half (pass 2) and computes their multi-user rate loss (task17_core.mu_cell, same groups,
     precoder, gammas) and SGCS; checks the rate loss and SGCS of hold against the unit files;
  4. compares VP-TK with the stored methods of every unit that shares the cell: NMSE by the rule of task27_numbers.py (paired and circular block bootstrap,
     blocks of 50, 2,000 resamples, seed 1234, the wider 95% interval), rate loss by the paired bootstrap over groups of task25_core.mu_diff_rows25.

Outputs (in --out):
  task38_ranks.csv        per cell and rank: the selection score (noisy, selection half), whether chosen, and the test-half NMSE (dB, clean) at step 1 and overall
  task38_nmse.csv         per unit: step-1 and overall NMSE (dB) of vp_tk, of vp_tk99 and of ar_vp as recomputed here; the mean rank of vp_tk99
  task38_nmse_diffs.csv   per unit and statistic: vp_tk and vp_tk99 minus ar_vp, model, hold, ar_dds_nz, blend_dds_nz_fit, with intervals and verdict
  task38_steps.csv        per unit and future step: NMSE (dB) of vp_tk on the test half (the definition of kaggle_task25_steps.csv)
  task38_rate.csv, task38_rate_diffs.csv, task38_rate_steps.csv, task38_sgcs.csv     as the files of Task 34, for vp_tk (differences also against ar_vp)
  task38_checks.csv       the checks of steps 2 and 3, one row per cell
  task38_arrays.npz       per cell: the per-sample test-half errors of vp_tk and vp_tk99 (step 1, overall) and the per-group rate loss of vp_tk, float32

Usage:  python task38_vp_rank.py --data DATA --units UNITS --vp-groups results/task34_vp_groups.npz --out OUT [--only SET ...]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import baselines_wifo as bw          # noqa: E402
import task15b_core as t15           # noqa: E402
import task17_core as t17            # noqa: E402
import task20_core as t20            # noqa: E402
import task25_core as t25            # noqa: E402
import task34_vp_rate as t34         # noqa: E402

NMSE_OTHERS = ["ar_vp", "model", "hold", "ar_dds_nz", "blend_dds_nz_fit"]
RATE_OTHERS = ["model", "hold", "ar_dds", "blend_dds_nz_fit", "blend_holddd_nz_fit"]
TOL_F32, TOL_RATE = t34.TOL_F32, t34.TOL_RATE
GAMMA_TK = 0.99          # Yin et al. 2020, Eq. (61)
log = t34.log


def db(x):
    return 10.0 * np.log10(x)


def coefficients(xs):
    """([rank r = 1 .. L-1] -> w_r [b, L-1] from the r largest singular values of A = xs[:, :, :L-1]; w of the 0.99 rule; its rank per sample).
    The target is xs[:, :, L-1] (as task25_core.vp_fit)."""
    L = xs.shape[2]
    A, y = xs[:, :, :L - 1], xs[:, :, L - 1]
    U, s, Vh = np.linalg.svd(A, full_matrices=False)                       # U [b, S, L-1], s [b, L-1] descending, Vh [b, L-1, L-1]
    proj = np.einsum("bsk,bs->bk", U.conj(), y) / s
    cs = np.cumsum(s, axis=1)
    r99 = np.minimum((cs < GAMMA_TK * cs[:, -1:]).sum(axis=1) + 1, L - 1)   # the smallest r with s_1 + ... + s_r >= 0.99 (s_1 + ... + s_{L-1})
    w99 = np.einsum("bkp,bk->bp", Vh.conj(), proj * (np.arange(L - 1)[None, :] < r99[:, None]))
    return [np.einsum("bkp,bk->bp", Vh[:, :r, :].conj(), proj[:, :r]) for r in range(1, L)], w99, r99


def nmse_diff(ra, rb, idxs):
    point = db(float(ra.mean())) - db(float(rb.mean()))
    ci = []
    for idx in idxs:
        d = db(ra[idx].mean(axis=1)) - db(rb[idx].mean(axis=1))
        ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
    return point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)


def run_cell(x, ms, meta):
    n, n_sel, T, A, K, L = (int(meta[k]) for k in ("n", "n_sel", "T", "A", "K", "L"))
    fut, R = T - L, L - 1
    if tuple(x.shape) != (n, 2, T, A, K):
        raise RuntimeError("STOP: the file has shape %s, the unit says %s" % (tuple(x.shape), (n, 2, T, A, K)))
    stream = lambda: t15.noisy_stream(x, ms, int(meta["noise_seed"]), int(meta["block"]), float(meta["snr_db"]), meta["noise_mode"])
    e_c, ovn, pw = np.empty((R, n, fut)), np.empty((R, n)), np.empty((n, fut))
    e99, r99_all = np.empty((n, fut)), np.empty(n, int)
    nonfinite = 0
    for i, clean, noisy, _ in stream():                                    # pass 1: every rank on every sample
        j = i + clean.shape[0]
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        xs = bw.to_series(noisy[:, :, :L])
        ws, w99, r99_all[i:j] = coefficients(xs)
        e99[i:j] = bw.score(bw.from_series(t20.ar_roll(xs, w99, fut), A, K), cf, nf)[1]
        for r, w in enumerate(ws):
            pr = bw.from_series(t20.ar_roll(xs, w, fut), A, K)
            if r == R - 1:
                nonfinite += int((~np.isfinite(pr).all(axis=(1, 2, 3, 4))).sum())
            e_n, e_c[r, i:j], p_n, pw[i:j] = bw.score(pr, cf, nf)
            ovn[r, i:j] = t15.overall_ratio(e_n, p_n)
    score = [float(ovn[r, :n_sel].mean()) for r in range(R)]
    r_sel = min(range(R), key=lambda r: (score[r], r))                     # ties: the smaller rank
    keep = {"cfut": [], "last": [], "tk": []}
    worst = 0.0
    for i, clean, noisy, _ in stream():                                    # pass 2: the chosen rank on the test half
        j = i + clean.shape[0]
        if j <= n_sel:
            continue
        lo = max(n_sel - i, 0)
        cf, nf = clean[lo:, :, L:], noisy[lo:, :, L:]
        xs = bw.to_series(noisy[lo:, :, :L])
        pr = bw.from_series(t20.ar_roll(xs, coefficients(xs)[0][r_sel], fut), A, K)
        worst = max(worst, float(np.abs(bw.score(pr, cf, nf)[1] - e_c[r_sel, i + lo:j]).max() / e_c[r_sel, i + lo:j].max()))
        keep["cfut"].append(cf.copy())
        keep["last"].append(noisy[lo:, :, L - 1].copy())
        keep["tk"].append(pr.astype(np.float32))
    cfut, last, ptk = (np.concatenate(keep[k], axis=0) for k in ("cfut", "last", "tk"))
    fns = {"hold": lambda: np.repeat(last[:, :, None], fut, axis=2), "vp_tk": lambda: ptk}
    _, users_list = t17.mu_users(A)
    if list(users_list) != list(meta["mu_users"]):
        raise RuntimeError("STOP: group sizes %s here, %s in the unit" % (users_list, meta["mu_users"]))
    mu = t17.mu_cell(cfut, fns, ms, users_list, seed=int(meta["mu_seed"]))
    sg = {m: t25.sgcs(fn(), cfut) for m, fn in fns.items()}
    return dict(e=e_c[:, n_sel:], pw=pw[n_sel:], score=score, r_sel=r_sel, mu=mu, sg=sg, nonfinite=nonfinite, pass2_rel=worst, R=R,
                e99=e99[n_sel:], r99=r99_all[n_sel:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--vp-groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pin = t34.pins()
    vpg = np.load(args.vp_groups, allow_pickle=False)
    plan = [c for c in t34.cells() if args.only is None or c[1] in args.only]
    gam = [int(g) for g in t17.MU_GAMMAS_DB]
    rank_rows, nmse_rows, nd_rows, step_rows, rate_rows, rd_rows, rs_rows, sgcs_rows, check_rows, store = [], [], [], [], [], [], [], [], [], {}
    loaded, idx_cache = {}, {}
    t_all = time.time()
    for family, d, snr, pct, units in plan:
        t0 = time.time()
        unit_data = {u: t15.load_unit(os.path.join(args.units, u + ".npz")) for u in units}
        meta = unit_data[units[0]][1]
        for u in units[1:]:
            for k in t34.SAME_KEYS:
                if unit_data[u][1][k] != meta[k]:
                    raise RuntimeError("STOP: %s and %s differ in %s" % (units[0], u, k))
        if (family, d) not in loaded:
            loaded.clear()
            loaded[(family, d)] = t34.load_clean(args.data, family, d, pin[(family, d)], False)
        x, ms = loaded[(family, d)]
        res = run_cell(x, ms, meta)
        e, pw, R, r_sel = res["e"], res["pw"], res["R"], res["r_sel"]
        n_test = e.shape[1]
        cell = "%s|%s|s%d|r%d" % (family, d, snr, pct)
        chk = dict(family=family, set=d, snr_db=snr, ratio_percent=pct, units=" ".join(units), n_test=n_test, history=R + 1, ranks=R, chosen_rank=r_sel + 1,
                   power_reference_rel_diff=abs(ms / float(meta["power_reference"]) - 1.0), vp_nonfinite_samples=res["nonfinite"],
                   full_rank_e1_rel=0.0, full_rank_eo_rel=0.0, pow1_rel=0.0, powo_rel=0.0, pass2_rel=res["pass2_rel"], groups_equal=True,
                   hold_loss_abs=0.0, hold_sgcs_abs=0.0)
        for u in units:
            a = unit_data[u][0]
            chk["full_rank_e1_rel"] = max(chk["full_rank_e1_rel"], t34.rel_max(e[R - 1][:, 0], a["e1.ar_vp"]))
            chk["full_rank_eo_rel"] = max(chk["full_rank_eo_rel"], t34.rel_max(e[R - 1].mean(axis=1), a["eo.ar_vp"]))
            chk["pow1_rel"] = max(chk["pow1_rel"], t34.rel_max(pw[:, 0], a["pow1"]))
            chk["powo_rel"] = max(chk["powo_rel"], t34.rel_max(pw.mean(axis=1), a["powo"]))
            chk["hold_sgcs_abs"] = max(chk["hold_sgcs_abs"], float(np.abs(res["sg"]["hold"][:, 0] - a["sgcs.s1.hold"]).max()))
            for U, r in res["mu"].items():
                chk["groups_equal"] = chk["groups_equal"] and bool(np.array_equal(r["idx"], a["mu.u%d.groups" % U]))
                for g in gam:
                    chk["hold_loss_abs"] = max(chk["hold_loss_abs"], float(np.abs(r["loss"]["hold"][float(g)] - a["mu.u%d.g%d.hold" % (U, g)]).max()))
        ok = (chk["power_reference_rel_diff"] <= 1e-12 and res["nonfinite"] == int(meta["vp_nonfinite_samples"]) and chk["groups_equal"]
              and max(chk["full_rank_e1_rel"], chk["full_rank_eo_rel"], chk["pow1_rel"], chk["powo_rel"]) <= TOL_F32 and chk["pass2_rel"] <= 1e-9
              and max(chk["hold_loss_abs"], chk["hold_sgcs_abs"]) <= TOL_RATE)
        chk["ok"] = ok
        check_rows.append(chk)
        if not ok:
            raise RuntimeError("STOP: the rebuild of %s does not reproduce Task 25: %s" % (units[0], chk))
        p1, po = pw[:, 0], pw.mean(axis=1)
        for r in range(R):
            rank_rows.append((family, d, snr, pct, R + 1, r + 1, "%.9g" % res["score"][r], int(r == r_sel),
                              "%.4f" % db(float((e[r][:, 0] / p1).mean())), "%.4f" % db(float((e[r].mean(axis=1) / po).mean()))))
        tk1, tko = np.float32(e[r_sel][:, 0]), np.float32(e[r_sel].mean(axis=1))
        store[cell + "|e1.vp_tk"], store[cell + "|eo.vp_tk"] = tk1, tko
        g1, go = np.float32(res["e99"][:, 0]), np.float32(res["e99"].mean(axis=1))
        store[cell + "|e1.vp_tk99"], store[cell + "|eo.vp_tk99"] = g1, go
        chk["tk99_mean_rank"], chk["tk99_share_full_rank"] = float(res["r99"].mean()), float((res["r99"] == R).mean())
        if n_test not in idx_cache:
            idx_cache[n_test] = (t15.boot_indices(n_test), t15.boot_indices_block(n_test))
        idxs = idx_cache[n_test]
        step_db = db((e[r_sel] / pw).mean(axis=0))
        for u in units:
            a = unit_data[u][0]
            a1, ao = np.asarray(a["pow1"], np.float64), np.asarray(a["powo"], np.float64)
            r1, ro = np.asarray(tk1, np.float64) / a1, np.asarray(tko, np.float64) / ao
            q1, qo = np.asarray(g1, np.float64) / a1, np.asarray(go, np.float64) / ao
            nmse_rows.append((t34.group_of(u, d), u, d, "%.4f" % db(float(r1.mean())), "%.4f" % db(float(ro.mean())),
                              "%.4f" % db(float((e[R - 1][:, 0] / p1).mean())), "%.4f" % db(float((e[R - 1].mean(axis=1) / po).mean())), r_sel + 1, R,
                              "%.4f" % db(float(q1.mean())), "%.4f" % db(float(qo.mean())), "%.3f" % float(res["r99"].mean())))
            for name, s1, so in (("vp_tk", r1, ro), ("vp_tk99", q1, qo)):
                for m in NMSE_OTHERS:
                    for stat, ra, key, pp in (("step1", s1, "e1.", a1), ("overall", so, "eo.", ao)):
                        v = nmse_diff(ra, np.asarray(a[key + m], np.float64) / pp, idxs)
                        nd_rows.append((t34.group_of(u, d), u, d, stat, name, m) + tuple("%.4f" % z for z in v[:7]) + (v[7],))
            step_rows.extend((t34.group_of(u, d), u, d, "vp_tk", k + 1, "%.4f" % v) for k, v in enumerate(step_db))
        for U, r in res["mu"].items():
            ng = r["idx"].shape[0]
            idx = t15.boot_indices(ng)
            for g in gam:
                l_tk = r["loss"]["vp_tk"][float(g)].astype(np.float32)
                store["%s|u%d|g%d" % (cell, U, g)] = l_tk
                l_tk = l_tk.astype(np.float64)
                pf = r["perfect"][float(g)]
                l_vp = np.asarray(vpg["%s|u%d|g%d" % (cell, U, g)], np.float64)
                for u in units:
                    a = unit_data[u][0]
                    rate_rows.append((t34.group_of(u, d), u, d, U, g, "vp_tk", ng) + tuple("%.9g" % z for z in (
                        l_tk[:, 0].mean(), l_tk[:, 1].mean(), pf[:, 0].mean(), pf[:, 1].mean())))
                    for si, stat in ((0, "step1"), (1, "avg")):
                        ba = l_tk[:, si][idx].mean(axis=1)
                        for m in ["ar_vp"] + RATE_OTHERS:
                            lb = l_vp if m == "ar_vp" else np.asarray(a["mu.u%d.g%d.%s" % (U, g, m)], np.float64)
                            dd = ba - lb[:, si][idx].mean(axis=1)
                            lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
                            rd_rows.append((t34.group_of(u, d), u, d, U, g, stat, "vp_tk", m, "%.9g" % float(l_tk[:, si].mean() - lb[:, si].mean()),
                                            "%.9g" % lo, "%.9g" % hi, t15.verdict(lo, hi)))
            for u in units:
                rs_rows.extend((t34.group_of(u, d), u, d, U, int(t17.MU_PRIMARY_DB), "vp_tk", k + 1, "%.9g" % float(v), "%.9g" % float(r["perfect_step"][k]))
                               for k, v in enumerate(r["loss_step"]["vp_tk"]))
        st = res["sg"]["vp_tk"].mean(axis=0)
        for u in units:
            sgcs_rows.extend((t34.group_of(u, d), u, d, "vp_tk", k, "%.6f" % float(v)) for k, v in [(k + 1, v) for k, v in enumerate(st)] + [(0, st.mean())])
        log("%-34s ok: rank %d of %d chosen; full rank reproduces ar_vp to %.1e / %.1e; step-1 NMSE %.2f dB (ar_vp %.2f; 0.99 rule %.2f, mean rank %.2f); %.0f s"
            % (cell, r_sel + 1, R, chk["full_rank_e1_rel"], chk["full_rank_eo_rel"], db(float((e[r_sel][:, 0] / p1).mean())),
               db(float((e[R - 1][:, 0] / p1).mean())), db(float((res["e99"][:, 0] / p1).mean())), float(res["r99"].mean()), time.time() - t0))

    def write(name, header, rows):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("task38_ranks.csv", ["family", "set", "snr_db", "ratio_percent", "history", "rank", "selection_score_noisy_overall_ratio", "chosen",
                               "test_step1_db", "test_overall_db"], rank_rows)
    write("task38_nmse.csv", ["group", "unit", "set", "vp_tk_step1_db", "vp_tk_overall_db", "ar_vp_step1_db", "ar_vp_overall_db", "chosen_rank", "ranks",
                              "vp_tk99_step1_db", "vp_tk99_overall_db", "vp_tk99_mean_rank"], nmse_rows)
    write("task38_nmse_diffs.csv", ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi",
                                    "wide_lo", "wide_hi", "verdict"], nd_rows)
    write("task38_steps.csv", ["group", "unit", "set", "method", "step", "nmse_db"], step_rows)
    write("task38_rate.csv", ["group", "unit", "set", "users", "gamma_db", "method", "n_groups", "rate_loss_step1", "rate_loss_horizon_average",
                              "rate_perfect_step1", "rate_perfect_horizon_average"], rate_rows)
    write("task38_rate_diffs.csv", ["group", "unit", "set", "users", "gamma_db", "statistic", "method_a", "method_b", "a_minus_b", "lo", "hi", "verdict"], rd_rows)
    write("task38_rate_steps.csv", ["group", "unit", "set", "users", "gamma_db", "method", "step", "rate_loss", "rate_perfect"], rs_rows)
    write("task38_sgcs.csv", ["group", "unit", "set", "method", "step_0_is_the_mean_over_steps", "sgcs_mean_over_test_half"], sgcs_rows)
    keys = list(check_rows[0].keys())
    write("task38_checks.csv", keys, [[("%.6g" % c[k]) if isinstance(c[k], float) else c[k] for k in keys] for c in check_rows])
    np.savez(os.path.join(args.out, "task38_arrays.npz"), **store)
    log("%d cells, all checks passed; %.1f min" % (len(check_rows), (time.time() - t_all) / 60))


if __name__ == "__main__":
    main()

"""Task 40: the two measured sets with the four noisy antenna copies averaged (the "averaged" input of Task 36), for the classical predictors that Task 36
did not run: vector Prony with the Tufts-Kumaresan truncation (vp_tk, Task 38) and PAD with its order and tap threshold chosen on noisy data (pad_n, pad_4,
pad_s1, pad_ps, Task 39; only the transform "1d", because the four antennas of these sets are copies of one link). CPU only, no model is run.

For the 8 cells of RM_070703 and RM_070704 the script rebuilds the noisy stream of Task 25, replaces the four noisy copies by their mean (as
task36_measured_copies.py), and runs the grids of task38_vp_rank.py and task39_pad.py with their selection rules (noisy future of the selection half only).
CHECKS before anything is written: the per-sample errors of hold and of the full-rank vector Prony (ar_vp), and the powers, must equal the "averaged" arrays
of results/task36_arrays.npz (float32, relative 2e-6).
Comparisons: vp_tk, pad_ps, pad_n, pad_4 and pad_s1 minus model, ar_vp, ar_dds_nz, blend_dds_nz_fit of the averaged input of Task 36, by the rule of task27_numbers.py.

Outputs (in --out): task40_nmse.csv, task40_diffs.csv, task40_checks.csv, task40_arrays.npz.
Usage: python task40_measured_avg_classical.py --data DATA --units UNITS --task36 results/task36_arrays.npz --out OUT
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import baselines_wifo as bw          # noqa: E402
import task15b_core as t15           # noqa: E402
import task20_core as t20            # noqa: E402
import task34_vp_rate as t34         # noqa: E402
import task38_vp_rank as t38         # noqa: E402
import task39_pad as t39             # noqa: E402

SETS = ["RM_070703", "RM_070704"]
OTHERS = ["model", "ar_vp", "ar_dds_nz", "blend_dds_nz_fit", "hold"]
TOL = 2e-6
log = t34.log


def db(x):
    return 10.0 * np.log10(x)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--data", "--units", "--task36", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pin = t34.pins()
    A36 = np.load(args.task36, allow_pickle=False)
    nmse_rows, diff_rows, check_rows, store = [], [], [], {}
    for d in SETS:
        x, ms = t34.load_clean(args.data, "WiFo-2", d, pin[("WiFo-2", d)], False)
        for snr in (20, 10):
            for pct in (50, 25):
                unit = "u1_%s_s%d_r%d" % (d, snr, pct)
                _, meta = t15.load_unit(os.path.join(args.units, unit + ".npz"))
                n, n_sel, T, A, K, L = (int(meta[k]) for k in ("n", "n_sel", "T", "A", "K", "L"))
                fut, R = T - L, L - 1
                combos = [("1d", N, g) for N in t39.ORDERS[L] for g in t39.GS]
                e_tk, ov_tk = np.empty((R, n, fut)), np.empty((R, n))
                e_pd, ov_pd, s1_pd = {c: np.empty((n, fut)) for c in combos}, {c: np.empty(n) for c in combos}, {c: np.empty((n, fut)) for c in combos}
                e_hold, pw = np.empty((n, fut)), np.empty((n, fut))
                for i, clean, noisy, _ in t15.noisy_stream(x, ms, int(meta["noise_seed"]), int(meta["block"]), float(meta["snr_db"]), meta["noise_mode"]):
                    j = i + clean.shape[0]
                    noisy = np.ascontiguousarray(np.broadcast_to(noisy.mean(axis=3, keepdims=True, dtype=np.float64).astype(np.float32), noisy.shape))
                    cf, nf = clean[:, :, L:], noisy[:, :, L:]
                    xs = bw.to_series(noisy[:, :, :L])
                    e_hold[i:j] = bw.score(bw.from_series(bw.predict_hold(xs, fut), A, K), cf, nf)[1]
                    for r, w in enumerate(t38.coefficients(xs)[0]):
                        e_n, e_tk[r, i:j], p_n, pw[i:j] = bw.score(bw.from_series(t20.ar_roll(xs, w, fut), A, K), cf, nf)
                        ov_tk[r, i:j] = t15.overall_ratio(e_n, p_n)
                    for c, pr in t39.predictions(noisy[:, :, :L], fut, t39.ORDERS[L]).items():
                        e_n, e_pd[c][i:j], p_n, _ = bw.score(pr, cf, nf)
                        with np.errstate(invalid="ignore", over="ignore"):
                            ov_pd[c][i:j] = t15.overall_ratio(e_n, p_n)
                            s1_pd[c][i:j] = e_n / p_n
                r_sel = min(range(R), key=lambda r: (float(ov_tk[r, :n_sel].mean()), r))

                def scores(q):
                    v = {c: float(np.mean(q[c][:n_sel])) for c in combos}
                    return {c: (w if np.isfinite(w) else float("inf")) for c, w in v.items()}
                sc = scores(ov_pd)
                best = min(combos, key=lambda c: (sc[c], c[1], c[2]))
                best4 = min([c for c in combos if c[1] == 4], key=lambda c: (sc[c], c[2]))
                sck = [scores({c: s1_pd[c][:, k] for c in combos}) for k in range(fut)]
                best_k = [min(combos, key=lambda c: (sck[k][c], c[1], c[2])) for k in range(fut)]          # pad_ps: one setting per future step
                best1 = best_k[0]
                e_ps = np.stack([e_pd[best_k[k]][:, k] for k in range(fut)], axis=1)
                key = unit + "|averaged|"
                p1, po = np.asarray(A36[key + "pow1"], np.float64), np.asarray(A36[key + "powo"], np.float64)
                rel = lambda mine, name: float(np.max(np.abs(np.asarray(mine, np.float64) - np.asarray(A36[key + name], np.float64)) / np.abs(np.asarray(A36[key + name], np.float64))))
                chk = dict(unit=unit, hold_e1_rel=rel(e_hold[n_sel:, 0], "e1.hold"), hold_eo_rel=rel(e_hold[n_sel:].mean(axis=1), "eo.hold"),
                           ar_vp_e1_rel=rel(e_tk[R - 1, n_sel:, 0], "e1.ar_vp"), ar_vp_eo_rel=rel(e_tk[R - 1, n_sel:].mean(axis=1), "eo.ar_vp"),
                           pow1_rel=rel(pw[n_sel:, 0], "pow1"), powo_rel=rel(pw[n_sel:].mean(axis=1), "powo"))
                chk["ok"] = max(v for k, v in chk.items() if k != "unit") <= TOL
                check_rows.append(chk)
                if not chk["ok"]:
                    raise RuntimeError("STOP: %s does not reproduce the averaged arrays of Task 36: %s" % (unit, chk))
                nt = n - n_sel
                idxs = (t15.boot_indices(nt), t15.boot_indices_block(nt))
                mine = {"vp_tk": e_tk[r_sel, n_sel:], "pad_ps": e_ps[n_sel:], "pad_n": e_pd[best][n_sel:], "pad_4": e_pd[best4][n_sel:], "pad_s1": e_pd[best1][n_sel:]}
                choice = {"vp_tk": "rank %d of %d" % (r_sel + 1, R), "pad_n": "order %d g %.2f" % best[1:], "pad_4": "order 4 g %.2f" % best4[2],
                          "pad_s1": "order %d g %.2f" % best1[1:], "pad_ps": " ".join("%d/%.2f" % c[1:] for c in best_k)}
                for name, e in mine.items():
                    a1, ao = np.float32(e[:, 0]), np.float32(e.mean(axis=1))
                    store[key + "e1." + name], store[key + "eo." + name] = a1, ao
                    r1, ro = np.asarray(a1, np.float64) / p1, np.asarray(ao, np.float64) / po
                    nmse_rows.append((unit, d, snr, pct, name, "%.4f" % db(float(r1.mean())), "%.4f" % db(float(ro.mean())), choice[name]))
                    for m in OTHERS:
                        for stat, ra, kk, pp in (("step1", r1, "e1.", p1), ("overall", ro, "eo.", po)):
                            v = t39.nmse_diff(ra, np.asarray(A36[key + kk + m], np.float64) / pp, idxs)
                            diff_rows.append((unit, d, snr, pct, stat, name, m) + tuple("%.4f" % z for z in v[:7]) + (v[7],))
                log("%-24s copies averaged: vp_tk %s, pad_n %s, pad_4 g %.2f, pad_s1 %s; hold and ar_vp reproduce Task 36 to %.1e"
                    % (unit, choice["vp_tk"], choice["pad_n"], best4[2], choice["pad_s1"], max(chk["hold_e1_rel"], chk["ar_vp_e1_rel"])))

    def write(name, header, rows):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("task40_nmse.csv", ["unit", "set", "snr_db", "ratio_percent", "method", "step1_db", "overall_db", "choice"], nmse_rows)
    write("task40_diffs.csv", ["unit", "set", "snr_db", "ratio_percent", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo", "paired_hi", "block_lo",
                               "block_hi", "wide_lo", "wide_hi", "verdict"], diff_rows)
    keys = list(check_rows[0].keys())
    write("task40_checks.csv", keys, [[("%.6g" % c[k]) if isinstance(c[k], float) else c[k] for k in keys] for c in check_rows])
    np.savez(os.path.join(args.out, "task40_arrays.npz"), **store)
    log("%d cells, all checks passed" % len(check_rows))


if __name__ == "__main__":
    main()

"""Task 39: the PAD predictor (Yin et al. 2020, Algorithm 2) with its angular transform, its order and its tap threshold chosen on noisy data.
CPU only, no model is run. (Version 3 of this script. Version 1 used only the one-dimensional transform; version 2 had no per-step choice.)

Why. Task 25 ran PAD with the order N = L / 2 (L history samples), for which the Prony system of every angle-delay tap is square (N equations, N unknowns),
and reported that it is far behind a joint AR. A fourth review pointed out that the WiFo-2 preprint (arXiv:2511.22222v1, Supplementary Note 4) uses N = 4
for PAD on every set, so that with 12 history samples every tap has 8 equations for 4 unknowns, and that PAD is then competitive one step ahead. The WiFo
paper uses N = 4 with 8 history samples and N = 6 with 12, which are the square systems of Task 25.

Here, for every distinct test cell of Task 25 (46 cells), PAD is run for every angular transform, every order N and every tap threshold g of a grid:
    angle-delay transform of the noisy history: inverse DFT over the subcarriers and
        "1d"    a DFT over the stored antenna index (task25_core.to_angle_delay, the transform of Task 25), or
        "axb"   for a planar array, a two-dimensional DFT over the antenna index reshaped to a x b; both orders of the published array size are tried
                (LAYOUT below: WiFo Table 1 and WiFo-2 preprint Tables 7 to 9), because the files do not say which array dimension is stored first;
    per tap, the least-squares Prony coefficients of order N from the tap's own L - N equations x[t + N] = sum_k c[k] x[t + k] (for N = L / 2 exactly
    task25_core.pad_forecast); roll-forward; the strongest taps that hold the fraction g of the history energy are kept (task25_core.pad_mask), the others
    set to zero; inverse transform.
    orders: 1, 2, 3, 4 (L = 8) and 1, 2, 3, 4, 6 (L = 12);  thresholds g: 0.75, 0.90, 0.99, 1.00.
Four predictors are formed WITHOUT CLEAN DATA on the selection half (ties: the earlier transform in the list, then the smaller order, then the smaller g):
    pad_ps   PER STEP: for every future step k, the transform, order and threshold with the lowest mean noisy error ratio AT STEP k; the prediction of step
             k is taken from that setting. This is "PAD-N" in version 8.0 of the letter;
    pad_n    one setting for all steps: the lowest mean noisy overall error ratio (the rule of task25_core.pick_ar_order, as for AR-N);
    pad_4    order 4, the value of the WiFo-2 preprint; transform and threshold chosen by the overall rule;
    pad_s1   one setting for all steps: the one that pad_ps uses at step 1 (so pad_s1 and pad_ps are the same predictor at step 1).

The script
  1. rebuilds the noisy stream of Task 25 (as task34_vp_rate.py) and scores every setting on every sample (pass 1);
  2. CHECKS that the transform "1d" with N = L / 2 and g = 0.90, 0.99, 1.00 reproduces the stored per-sample errors of ar_pad_g90, ar_pad_g99, ar_pad_g100
     of Task 25 on the samples where the stored value is finite (relative 2e-6), and the stored powers; a failed check stops it;
  3. recomputes the predictions of pad_ps and pad_n on the test half (pass 2) and computes their multi-user rate loss (task17_core.mu_cell) and SGCS;
     checks the rate loss and SGCS of hold against the unit files;
  4. compares pad_ps, pad_n, pad_4 and pad_s1 with the stored methods of every unit that shares the cell: NMSE by the rule of task27_numbers.py, rate loss
     (pad_ps, pad_n) by the paired bootstrap over groups of task25_core.mu_diff_rows25.

Outputs (in --out): task39_grid.csv (per cell and setting: the two selection scores, chosen flags, test NMSE at step 1 and overall), task39_nmse.csv,
task39_nmse_diffs.csv, task39_steps.csv, task39_rate.csv, task39_rate_diffs.csv, task39_sgcs.csv, task39_checks.csv, task39_arrays.npz.

Usage:  python task39_pad.py --data DATA --units UNITS --vp-groups results/task34_vp_groups.npz --out OUT [--only SET ...] [--family WiFo|WiFo-2]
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
import task25_core as t25            # noqa: E402
import task34_vp_rate as t34         # noqa: E402

ORDERS = {8: (1, 2, 3, 4), 12: (1, 2, 3, 4, 6)}
GS = (0.75, 0.90, 0.99, 1.00)
# published array sizes (rows x columns as printed): WiFo Table 1 (D1 to D18) and WiFo-2 preprint Tables 7 to 9; None = linear array or single antenna
LAYOUT = {("WiFo", "D1"): None, ("WiFo", "D2"): (2, 4), ("WiFo", "D3"): None, ("WiFo", "D4"): (4, 8), ("WiFo", "D5"): (2, 2), ("WiFo", "D6"): (2, 4),
          ("WiFo", "D7"): (4, 8), ("WiFo", "D8"): (4, 4), ("WiFo", "D9"): None, ("WiFo", "D10"): (2, 4), ("WiFo", "D11"): (4, 4), ("WiFo", "D12"): (4, 8),
          ("WiFo", "D13"): (2, 8), ("WiFo", "D14"): (2, 4), ("WiFo", "D15"): (4, 4), ("WiFo", "D16"): (4, 8), ("WiFo", "D17"): (4, 8), ("WiFo", "D18"): (4, 4),
          ("WiFo-2", "D17"): (2, 4), ("WiFo-2", "D18"): (4, 4), ("WiFo-2", "D19"): (2, 8), ("WiFo-2", "O1drone"): (2, 8), ("WiFo-2", "SionnaRT15"): None,
          ("WiFo-2", "RM_070703"): None, ("WiFo-2", "RM_070704"): None}
STORED = {0.90: "ar_pad_g90", 0.99: "ar_pad_g99", 1.00: "ar_pad_g100"}
NMSE_OTHERS = ["ar_vp", "model", "hold", "ar_dds_nz", "blend_dds_nz_fit"]
NAMES = ("pad_ps", "pad_n", "pad_4", "pad_s1")
RATE_NAMES = ("pad_ps", "pad_n")
RATE_OTHERS = ["model", "hold", "ar_dds", "blend_dds_nz_fit", "blend_holddd_nz_fit"]
TOL_F32, TOL_RATE = t34.TOL_F32, t34.TOL_RATE
log = t34.log


def db(x):
    return 10.0 * np.log10(x)


def tap_forecast(x, horizon, N):
    """Prony forecast of every tap series x complex [b, S, L] with order N: least squares over the tap's L - N equations; N = L / 2 is task25_core.pad_forecast."""
    b, s, L = x.shape
    if 2 * N == L:
        return t25.pad_forecast(x, horizon)
    idx = np.arange(L - N)[:, None] + np.arange(N)[None, :]                 # [L-N, N]: row t, column k -> t + k
    M = x[:, :, idx]                                                        # [b, S, L-N, N]
    y = x[:, :, N:]                                                         # [b, S, L-N]
    G = np.einsum("bstn,bstm->bsnm", M.conj(), M)
    r = np.einsum("bstn,bst->bsn", M.conj(), y)
    c = np.einsum("bsnm,bsm->bsn", np.linalg.pinv(G, hermitian=True), r)    # the least-squares solution (minimum norm where a tap is rank deficient)
    buf = x[:, :, -N:].copy()
    out = np.empty((b, s, horizon), dtype=complex)
    for h in range(horizon):
        nxt = np.einsum("bsn,bsn->bs", buf, c)
        out[:, :, h] = nxt
        buf = np.concatenate([buf[:, :, 1:], nxt[:, :, None]], axis=2)
    return out


def transforms(layout, A):
    """The angular transforms tried for an array: "1d" and, for a planar array a x b, "axb" and "bxa"."""
    if layout is None:
        return ["1d"]
    a, b = layout
    if a * b != A:
        raise RuntimeError("STOP: the published array %dx%d does not have %d antennas" % (a, b, A))
    return ["1d", "%dx%d" % (a, b)] + (["%dx%d" % (b, a)] if a != b else [])


def to_ad(z, tr):
    """Unitary angle-delay transform of complex [b, t, A, K]; "1d" is task25_core.to_angle_delay."""
    if tr == "1d":
        return t25.to_angle_delay(z)
    a, b = (int(v) for v in tr.split("x"))
    zd = np.fft.ifft(z, axis=3, norm="ortho")
    return np.fft.fft2(zd.reshape(zd.shape[0], zd.shape[1], a, b, zd.shape[3]), axes=(2, 3), norm="ortho").reshape(zd.shape)


def from_ad(x, tr):
    """The inverse of to_ad."""
    if tr == "1d":
        return t25.from_angle_delay(x)
    a, b = (int(v) for v in tr.split("x"))
    z = np.fft.ifft2(x.reshape(x.shape[0], x.shape[1], a, b, x.shape[3]), axes=(2, 3), norm="ortho").reshape(x.shape)
    return np.fft.fft(z, axis=3, norm="ortho")


def predictions(hist, fut, orders, combos=None, trs=("1d",)):
    """{(tr, N, g): float64 [b, 2, fut, A, K]} for the noisy history hist [b, 2, L, A, K]; combos limits the (tr, N, g) triples."""
    z = t17.hist_complex(hist)
    b, L, A, K = z.shape
    out = {}
    for tr in trs:
        if combos is not None and not any(c[0] == tr for c in combos):
            continue
        x = to_ad(z, tr).transpose(0, 2, 3, 1).reshape(b, A * K, L)
        masks = {g: t25.pad_mask(x, g) for g in GS}
        for N in orders:
            if combos is not None and not any(c[0] == tr and c[1] == N for c in combos):
                continue
            f = tap_forecast(x, fut, N)
            for g in GS:
                if combos is not None and (tr, N, g) not in combos:
                    continue
                zf = from_ad((f * masks[g][:, :, None]).reshape(b, A, K, fut).transpose(0, 3, 1, 2), tr)
                out[(tr, N, g)] = np.stack([zf.real, zf.imag], axis=1)
    return out


def nmse_diff(ra, rb, idxs):
    point = db(float(ra.mean())) - db(float(rb.mean()))
    ci = []
    for idx in idxs:
        d = db(ra[idx].mean(axis=1)) - db(rb[idx].mean(axis=1))
        ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
    return point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)


def run_cell(x, ms, meta, layout):
    n, n_sel, T, A, K, L = (int(meta[k]) for k in ("n", "n_sel", "T", "A", "K", "L"))
    fut, orders = T - L, ORDERS[L]
    trs = transforms(layout, A)
    combos = [(tr, N, g) for tr in trs for N in orders for g in GS]
    stream = lambda: t15.noisy_stream(x, ms, int(meta["noise_seed"]), int(meta["block"]), float(meta["snr_db"]), meta["noise_mode"])
    e_c = {c: np.empty((n, fut)) for c in combos}
    ovn = {c: np.empty(n) for c in combos}
    skn = {c: np.empty((n, fut)) for c in combos}
    pw = np.empty((n, fut))
    for i, clean, noisy, _ in stream():                                    # pass 1: every transform, order and threshold on every sample
        j = i + clean.shape[0]
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        for c, pr in predictions(noisy[:, :, :L], fut, orders, trs=trs).items():
            e_n, e_c[c][i:j], p_n, pw[i:j] = bw.score(pr, cf, nf)
            with np.errstate(invalid="ignore", over="ignore"):
                ovn[c][i:j] = t15.overall_ratio(e_n, p_n)
                skn[c][i:j] = e_n / p_n

    def scores(sc):
        v = {c: float(np.mean(sc[c][:n_sel])) for c in combos}
        return {c: (w if np.isfinite(w) else float("inf")) for c, w in v.items()}
    score = scores(ovn)
    rank = lambda sc: (lambda c: (sc[c], trs.index(c[0]), c[1], c[2]))
    best = min(combos, key=rank(score))
    best4 = min([c for c in combos if c[1] == 4], key=rank(score))
    score_k = [scores({c: skn[c][:, k] for c in combos}) for k in range(fut)]          # per step
    best_k = [min(combos, key=rank(score_k[k])) for k in range(fut)]
    best1, score1 = best_k[0], score_k[0]
    e_ps = np.stack([e_c[best_k[k]][:, k] for k in range(fut)], axis=1)                # pad_ps: step k from the setting chosen for step k
    need = list(dict.fromkeys([best] + best_k))
    keep = {"cfut": [], "last": [], "pad": [], "ps": []}
    worst = 0.0
    for i, clean, noisy, _ in stream():                                    # pass 2: pad_n on the test half
        j = i + clean.shape[0]
        if j <= n_sel:
            continue
        lo = max(n_sel - i, 0)
        cf, nf = clean[lo:, :, L:], noisy[lo:, :, L:]
        prs = predictions(noisy[lo:, :, :L], fut, orders, combos=need, trs=trs)
        pr = prs[best]
        ps = np.stack([prs[best_k[k]][:, :, k] for k in range(fut)], axis=2)
        for q, ref in ((pr, e_c[best][i + lo:j]), (ps, e_ps[i + lo:j])):
            worst = max(worst, float(np.abs(bw.score(q, cf, nf)[1] - ref).max() / ref.max()))
        keep["cfut"].append(cf.copy())
        keep["last"].append(noisy[lo:, :, L - 1].copy())
        keep["pad"].append(pr.astype(np.float32))
        keep["ps"].append(ps.astype(np.float32))
    cfut, last, ppad, pps = (np.concatenate(keep[k], axis=0) for k in ("cfut", "last", "pad", "ps"))
    fns = {"hold": lambda: np.repeat(last[:, :, None], fut, axis=2), "pad_n": lambda: ppad, "pad_ps": lambda: pps}
    _, users_list = t17.mu_users(A)
    if list(users_list) != list(meta["mu_users"]):
        raise RuntimeError("STOP: group sizes %s here, %s in the unit" % (users_list, meta["mu_users"]))
    mu = t17.mu_cell(cfut, fns, ms, users_list, seed=int(meta["mu_seed"]))
    sg = {m: t25.sgcs(fn(), cfut) for m, fn in fns.items()}
    return dict(e={c: v[n_sel:] for c, v in e_c.items()}, e_ps=e_ps[n_sel:], pw=pw[n_sel:], score=score, score1=score1, best=best, best4=best4, best1=best1,
                best_k=best_k, mu=mu, sg=sg, pass2_rel=worst, combos=combos, L=L, trs=trs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--vp-groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--family", default=None, help="WiFo or WiFo-2: only the cells of that family (two runs can then share the work; task39_merge.py joins them)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pin = t34.pins()
    vpg = np.load(args.vp_groups, allow_pickle=False)
    plan = [c for c in t34.cells() if (args.only is None or c[1] in args.only) and (args.family is None or c[0] == args.family)]
    gam = [int(g) for g in t17.MU_GAMMAS_DB]
    grid_rows, nmse_rows, nd_rows, step_rows, rate_rows, rd_rows, sgcs_rows, check_rows, store = [], [], [], [], [], [], [], [], {}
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
        res = run_cell(x, ms, meta, LAYOUT[(family, d)])
        e, pw, L, best, best4, best1 = res["e"], res["pw"], res["L"], res["best"], res["best4"], res["best1"]
        n_test = pw.shape[0]
        cell = "%s|%s|s%d|r%d" % (family, d, snr, pct)
        chk = dict(family=family, set=d, snr_db=snr, ratio_percent=pct, units=" ".join(units), n_test=n_test, history=L,
                   transforms=" ".join(res["trs"]), pad_n_transform=best[0], pad_n_order=best[1], pad_n_g=best[2], pad_4_transform=best4[0],
                   pad_4_g=best4[2], pad_s1_transform=best1[0], pad_s1_order=best1[1], pad_s1_g=best1[2],
                   pad_ps_settings=" ".join("%s/%d/%.2f" % c for c in res["best_k"]), pad_ps_distinct_settings=len(set(res["best_k"])), power_reference_rel_diff=abs(ms / float(meta["power_reference"]) - 1.0),
                   square_rel=0.0, square_samples_compared=0, square_samples_not_finite_in_task25=0, pow1_rel=0.0, powo_rel=0.0, pass2_rel=res["pass2_rel"],
                   groups_equal=True, hold_loss_abs=0.0, hold_sgcs_abs=0.0)
        a0 = unit_data[units[0]][0]
        for g, name in STORED.items():                                     # the square system of Task 25
            mine1, mineo = e[("1d", L // 2, g)][:, 0], e[("1d", L // 2, g)].mean(axis=1)
            for mine, key in ((mine1, "e1." + name), (mineo, "eo." + name)):
                st = np.asarray(a0[key], np.float64)
                ok_s = np.isfinite(st) & np.isfinite(np.float32(mine))
                chk["square_samples_compared"] += int(ok_s.sum())
                chk["square_samples_not_finite_in_task25"] += int((~ok_s).sum())
                if ok_s.any():
                    chk["square_rel"] = max(chk["square_rel"], float(np.max(np.abs(mine[ok_s] - st[ok_s]) / np.abs(st[ok_s]))))
        for u in units:
            a = unit_data[u][0]
            chk["pow1_rel"] = max(chk["pow1_rel"], t34.rel_max(pw[:, 0], a["pow1"]))
            chk["powo_rel"] = max(chk["powo_rel"], t34.rel_max(pw.mean(axis=1), a["powo"]))
            chk["hold_sgcs_abs"] = max(chk["hold_sgcs_abs"], float(np.abs(res["sg"]["hold"][:, 0] - a["sgcs.s1.hold"]).max()))
            for U, r in res["mu"].items():
                chk["groups_equal"] = chk["groups_equal"] and bool(np.array_equal(r["idx"], a["mu.u%d.groups" % U]))
                for g in gam:
                    chk["hold_loss_abs"] = max(chk["hold_loss_abs"], float(np.abs(r["loss"]["hold"][float(g)] - a["mu.u%d.g%d.hold" % (U, g)]).max()))
        ok = (chk["power_reference_rel_diff"] <= 1e-12 and chk["groups_equal"] and chk["square_rel"] <= TOL_F32 and max(chk["pow1_rel"], chk["powo_rel"]) <= TOL_F32
              and chk["pass2_rel"] <= 1e-9 and max(chk["hold_loss_abs"], chk["hold_sgcs_abs"]) <= TOL_RATE)
        chk["ok"] = ok
        check_rows.append(chk)
        if not ok:
            raise RuntimeError("STOP: the rebuild of %s does not reproduce Task 25: %s" % (units[0], chk))
        p1, po = pw[:, 0], pw.mean(axis=1)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            for c in res["combos"]:
                grid_rows.append((family, d, snr, pct, L, c[0], c[1], "%.2f" % c[2], "%.9g" % res["score"][c], "%.9g" % res["score1"][c], int(c == best),
                                  int(c == best4), int(c == best1), " ".join(str(k + 1) for k, b in enumerate(res["best_k"]) if b == c),
                                  "%.4f" % db(float((e[c][:, 0] / p1).mean())), "%.4f" % db(float((e[c].mean(axis=1) / po).mean()))))
        arrs = {"pad_ps": res["e_ps"], "pad_n": e[best], "pad_4": e[best4], "pad_s1": e[best1]}
        if n_test not in idx_cache:
            idx_cache[n_test] = (t15.boot_indices(n_test), t15.boot_indices_block(n_test))
        idxs = idx_cache[n_test]
        f32 = {}
        for name, ee in arrs.items():
            f32[name] = (np.float32(ee[:, 0]), np.float32(ee.mean(axis=1)))
            store["%s|e1.%s" % (cell, name)], store["%s|eo.%s" % (cell, name)] = f32[name]
        for u in units:
            a = unit_data[u][0]
            a1, ao = np.asarray(a["pow1"], np.float64), np.asarray(a["powo"], np.float64)
            row = [t34.group_of(u, d), u, d]
            for name in NAMES:
                r1, ro = np.asarray(f32[name][0], np.float64) / a1, np.asarray(f32[name][1], np.float64) / ao
                row += ["%.4f" % db(float(r1.mean())), "%.4f" % db(float(ro.mean()))]
                for m in NMSE_OTHERS:
                    for stat, ra, key, pp in (("step1", r1, "e1.", a1), ("overall", ro, "eo.", ao)):
                        v = nmse_diff(ra, np.asarray(a[key + m], np.float64) / pp, idxs)
                        nd_rows.append((t34.group_of(u, d), u, d, stat, name, m) + tuple("%.4f" % z for z in v[:7]) + (v[7],))
                step_rows.extend((t34.group_of(u, d), u, d, name, k + 1, "%.4f" % v) for k, v in enumerate(db((arrs[name] / pw).mean(axis=0))))
            nmse_rows.append(tuple(row) + (best[0], best[1], "%.2f" % best[2], best4[0], "%.2f" % best4[2], best1[0], best1[1], "%.2f" % best1[2],
                                           chk["pad_ps_settings"]))
        for U, r in res["mu"].items():
            ng = r["idx"].shape[0]
            idx = t15.boot_indices(ng)
            for g in gam:
              for name in RATE_NAMES:
                l_p = r["loss"][name][float(g)].astype(np.float32)
                store["%s|u%d|g%d|%s" % (cell, U, g, name)] = l_p
                l_p = l_p.astype(np.float64)
                pf = r["perfect"][float(g)]
                l_vp = np.asarray(vpg["%s|u%d|g%d" % (cell, U, g)], np.float64)
                for u in units:
                    a = unit_data[u][0]
                    rate_rows.append((t34.group_of(u, d), u, d, U, g, name, ng) + tuple("%.9g" % z for z in (
                        l_p[:, 0].mean(), l_p[:, 1].mean(), pf[:, 0].mean(), pf[:, 1].mean())))
                    for si, stat in ((0, "step1"), (1, "avg")):
                        ba = l_p[:, si][idx].mean(axis=1)
                        for m in ["ar_vp"] + RATE_OTHERS:
                            lb = l_vp if m == "ar_vp" else np.asarray(a["mu.u%d.g%d.%s" % (U, g, m)], np.float64)
                            dd = ba - lb[:, si][idx].mean(axis=1)
                            lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
                            rd_rows.append((t34.group_of(u, d), u, d, U, g, stat, name, m, "%.9g" % float(l_p[:, si].mean() - lb[:, si].mean()),
                                            "%.9g" % lo, "%.9g" % hi, t15.verdict(lo, hi)))
        for name in RATE_NAMES:
            st = res["sg"][name].mean(axis=0)
            for u in units:
                sgcs_rows.extend((t34.group_of(u, d), u, d, name, k, "%.6f" % float(v)) for k, v in [(k + 1, v) for k, v in enumerate(st)] + [(0, st.mean())])
        log("%-30s ok: pad_ps step 1 %s order %d g %.2f, %.2f dB, overall %.2f dB, %d settings; pad_n %s order %d g %.2f, %.2f dB, overall %.2f dB; pad_4 %s g %.2f, %.2f dB; "
            "square 1d reproduces Task 25 to %.1e; %.0f s"
            % (cell, best1[0], best1[1], best1[2], db(float((res["e_ps"][:, 0] / p1).mean())), db(float((res["e_ps"].mean(axis=1) / po).mean())), len(set(res["best_k"])),
               best[0], best[1], best[2], db(float((e[best][:, 0] / p1).mean())), db(float((e[best].mean(axis=1) / po).mean())),
               best4[0], best4[2], db(float((e[best4][:, 0] / p1).mean())), chk["square_rel"], time.time() - t0))

    def write(name, header, rows):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("task39_grid.csv", ["family", "set", "snr_db", "ratio_percent", "history", "transform", "order", "g", "selection_score_noisy_overall_ratio",
                              "selection_score_noisy_step1_ratio", "chosen_pad_n", "chosen_pad_4", "chosen_pad_s1", "chosen_by_pad_ps_at_steps", "test_step1_db",
                              "test_overall_db"], grid_rows)
    write("task39_nmse.csv", ["group", "unit", "set", "pad_ps_step1_db", "pad_ps_overall_db", "pad_n_step1_db", "pad_n_overall_db", "pad_4_step1_db",
                              "pad_4_overall_db", "pad_s1_step1_db", "pad_s1_overall_db", "pad_n_transform", "pad_n_order", "pad_n_g", "pad_4_transform", "pad_4_g",
                              "pad_s1_transform", "pad_s1_order", "pad_s1_g", "pad_ps_setting_per_step"], nmse_rows)
    write("task39_nmse_diffs.csv", ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi",
                                    "wide_lo", "wide_hi", "verdict"], nd_rows)
    write("task39_steps.csv", ["group", "unit", "set", "method", "step", "nmse_db"], step_rows)
    write("task39_rate.csv", ["group", "unit", "set", "users", "gamma_db", "method", "n_groups", "rate_loss_step1", "rate_loss_horizon_average",
                              "rate_perfect_step1", "rate_perfect_horizon_average"], rate_rows)
    write("task39_rate_diffs.csv", ["group", "unit", "set", "users", "gamma_db", "statistic", "method_a", "method_b", "a_minus_b", "lo", "hi", "verdict"], rd_rows)
    write("task39_sgcs.csv", ["group", "unit", "set", "method", "step_0_is_the_mean_over_steps", "sgcs_mean_over_test_half"], sgcs_rows)
    keys = list(check_rows[0].keys())
    write("task39_checks.csv", keys, [[("%.6g" % c[k]) if isinstance(c[k], float) else c[k] for k in keys] for c in check_rows])
    np.savez(os.path.join(args.out, "task39_arrays.npz"), **store)
    log("%d cells, all checks passed; %.1f min" % (len(check_rows), (time.time() - t_all) / 60))


if __name__ == "__main__":
    main()

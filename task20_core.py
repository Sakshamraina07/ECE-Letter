"""Task 20: the functions behind kaggle/task20_kaggle.ipynb. Imported by the notebook, by the laptop dry run (kaggle/run_task20_locally.py) and by
task20_summary_tables.py. Nothing here runs a model on import. It sits on top of task17_core (noise-aware AR, multi-user rate) and task15b_core
(noise, hold, joint AR, blend, link metrics, bootstrap helpers), neither of which is changed.

What is new: a stabilised joint AR. For every sample the fitted AR(p) (one complex model per sample, fitted on all its series together, ridge 1e-3, the
predictor of baselines_wifo.predict_ar_joint) has the characteristic polynomial z^p - a_1 z^(p-1) - ... - a_p, a_j = w[p-j]. Its roots are computed (the
eigenvalues of the companion matrix); every root with modulus above 1 is moved radially onto the unit circle (r -> r / |r|); the coefficients are rebuilt
from the roots; the AR is then rolled forward as before. A sample without a root outside keeps its coefficients bit for bit.

  ar_dds         ar_dd (Task 17b: noise-aware, q in QS, order grid, joint choice of (q, order) on the selection half) with this projection in the fit,
                 in the roll-forward and in the scoring of the selection. blend_dds_fit / blend_dds_w16: the blends of ar_dds with the model.
  ar_sel_s       (NMSE only) the plain joint AR with the same projection, at the order that ar_sel selects (no selection of its own).
  ar_dds_refl    (NMSE only) as ar_dds, but roots outside are reflected, r -> 1 / conj(r); it has its own joint choice of (q, order) with its own recursion.

Everything else (the 13 methods and 3 diagnostics of Task 17b, the multi-user rate, the statistics) is as in task17_core; run_cell20 contains the whole
cell computation of run_cell17 (same calls, same order of arithmetic) so that one pass over the data gives all methods, and gate G13 shows that the
Task 17 methods come out unchanged.
"""
import math
import time

import numpy as np

import baselines_wifo as bw
import task15b_core as t15
import task17_core as t17

VERSION = "task20"
QS, QLAB, DD_DIAG = t17.QS, t17.QLAB, t17.DD_DIAG
NEW_NMSE = ["ar_dds", "blend_dds_fit", "blend_dds_w16", "ar_sel_s", "ar_dds_refl"]
NMSE_METHODS20 = list(t17.NMSE_METHODS) + NEW_NMSE
NEW_MU = ["ar_dds", "blend_dds_fit", "blend_dds_w16"]
MU_METHODS20 = list(t17.MU_METHODS) + NEW_MU
NEW_NMSE_PAIRS = [("ar_dds", "ar_dd"), ("ar_dds", "ar_sel"), ("ar_dds", "model"), ("blend_dds_fit", "model"), ("blend_dds_w16", "model"),
                  ("blend_dds_fit", "blend_dd_fit"), ("blend_dds_fit", "blend_fit"), ("blend_dds_fit", "ar_dds"), ("ar_sel_s", "ar_sel")]
NMSE_PAIRS20 = list(t17.NMSE_PAIRS) + NEW_NMSE_PAIRS
MU_PAIRS20 = list(t17.MU_PAIRS) + [p for p in NEW_NMSE_PAIRS if p[0] in NEW_MU and p[1] != "ar_sel_s"]
G12_MODULUS = 1e-9                  # after the projection every root has modulus at most 1 + this
G12_REBUILD_REL = 1e-9              # rebuilding the coefficients from unmodified roots reproduces them (relative)
G13_LIMIT_DB = 0.01                 # the Task 17 methods reproduce the imported Task 17 NMSE (step 1 and overall) within this
G13_PERFECT_ABS = 1e-5              # rate with perfect CSI against the (6-decimal) Task 17 csv
T17_METHODS = list(t17.NMSE_METHODS)
T17_MU_METHODS = list(t17.MU_METHODS)

log_default = t17.log_default
db = t17.db


# ============================================================================================ A. the stabilised AR
def ar_fit(x, p, ridge=bw.RIDGE):
    """The fit of baselines_wifo.predict_ar_joint (same statements), returned as the coefficient array w [b, p]: x[t] ~ sum_k w[k] x[t-p+k]."""
    b, s, L = x.shape
    idx = np.arange(p)[None, :] + np.arange(L - p)[:, None]                      # [L-p, p]
    A = x[:, :, idx].reshape(b, s * (L - p), p)
    y = x[:, :, p:].reshape(b, s * (L - p))
    G = np.einsum("bnp,bnq->bpq", A.conj(), A) + ridge * np.eye(p)
    r = np.einsum("bnp,bn->bp", A.conj(), y)
    return np.linalg.solve(G, r[..., None])[..., 0]                              # [b, p]


def ar_roll(x, w, horizon):
    """The roll-forward of baselines_wifo.predict_ar_joint (same statements) with coefficients w [b, p]: complex [b, s, horizon]."""
    b, s, L = x.shape
    p = w.shape[1]
    buf = x[:, :, -p:].copy()
    out = np.empty((b, s, horizon), dtype=complex)
    for h in range(horizon):
        nxt = np.einsum("bsp,bp->bs", buf, w)
        out[:, :, h] = nxt
        buf = np.concatenate([buf[:, :, 1:], nxt[:, :, None]], axis=2)
    return out


def companion_roots(w):
    """Roots of z^p - a_1 z^(p-1) - ... - a_p with a_j = w[p-j], per row of w [b, p]: the eigenvalues of the companion matrix (first row a_1 ... a_p,
    ones below the diagonal). Complex [b, p]."""
    b, p = w.shape
    C = np.zeros((b, p, p), dtype=complex)
    C[:, 0, :] = w[:, ::-1]
    if p > 1:
        C[:, np.arange(1, p), np.arange(0, p - 1)] = 1.0
    return np.linalg.eigvals(C)


def poly_from_roots(r):
    """Coefficients c [b, p+1] (highest power first, c[:, 0] = 1) of prod_i (z - r_i) for roots r [b, p]."""
    b, p = r.shape
    c = np.zeros((b, p + 1), dtype=complex)
    c[:, 0] = 1.0
    for i in range(p):
        c[:, 1:i + 2] = c[:, 1:i + 2] - r[:, i:i + 1] * c[:, 0:i + 1]
    return c


def coef_to_w(c):
    """w [b, p] from the coefficients of z^p + c_1 z^(p-1) + ... + c_p: a_j = -c_j, w[p-j] = a_j."""
    return -c[:, 1:][:, ::-1]


def w_to_coef(w):
    """The coefficients [b, p+1] of z^p - a_1 z^(p-1) - ... - a_p (the inverse of coef_to_w, c[:, 0] = 1)."""
    c = np.empty((w.shape[0], w.shape[1] + 1), dtype=complex)
    c[:, 0] = 1.0
    c[:, 1:] = -w[:, ::-1]
    return c


def reroot(roots, mode):
    """Roots with modulus above 1 moved: 'project' r -> r / |r| (onto the unit circle), 'reflect' r -> 1 / conj(r) (modulus 1 / |r|); the others unchanged."""
    out = np.abs(roots) > 1.0
    safe = np.where(out, roots, 1.0)
    if mode == "project":
        return np.where(out, safe / np.abs(safe), roots)
    if mode == "reflect":
        return np.where(out, 1.0 / np.conj(safe), roots)
    raise ValueError(mode)


def rebuild_w(w, roots, changed, mode):
    """w with the rows `changed` (a root outside the unit circle) rebuilt from their moved roots; the other rows are the same bits as w.
    Returns (w_new [b, p], moved roots of the changed rows, coefficients of the changed rows)."""
    w_new = w.copy()
    if not changed.any():
        return w_new, roots[:0], np.zeros((0, w.shape[1] + 1), dtype=complex)
    rn = reroot(roots[changed], mode)
    c = poly_from_roots(rn)
    w_new[changed] = coef_to_w(c)
    return w_new, rn, c


def poly_residual(c, r):
    """Largest |P(r)| / (sum_k |c_k| |r|^(p-k)) over rows and roots (Horner): the rebuilt polynomial vanishes at the roots it was built from."""
    p = r.shape[1]
    val = np.zeros(r.shape, dtype=complex)
    scale = np.zeros(r.shape)
    for k in range(p + 1):
        val = val * r + c[:, k:k + 1]
        scale = scale * np.abs(r) + np.abs(c[:, k:k + 1])
    return float((np.abs(val) / scale).max())


def dd_back(pred, fut, A, K):
    """The back-transformation of task17_core.dd_predict (same statements): joint-AR forecast on the delay-domain series [b, A*K, fut] -> float64
    [b, 2, fut, A, K] on the subcarriers."""
    b = pred.shape[0]
    z = t17.to_subcarrier(pred.reshape(b, A, K, fut).transpose(0, 3, 1, 2))
    return np.stack([z.real, z.imag], axis=1)


def rows_unequal(a, b_, mask):
    """Number of rows (first axis) selected by `mask` in which the arrays a and b_ are not equal bit for bit."""
    m = int(mask.sum())
    if m == 0:
        return 0
    x, y = a[mask], b_[mask]
    bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
    return int(bad.reshape(m, -1).any(axis=1).sum())


def g12_selftest(seed=20):
    """Gate G12 on random data: (a) the companion roots equal numpy.roots of the characteristic polynomial; (b) rebuilding the coefficients from the unmodified
    roots reproduces them (relative, every order of the grid; numpy.poly as a second reference); (c) after the projection every root has modulus at most
    1 + 1e-9, for the moved roots and, for rows whose moved roots are well separated, for the roots of the rebuilt polynomial; the reflection stays inside;
    the rows without a root outside are the same bits; (d) ar_fit + ar_roll equal baselines_wifo.predict_ar_joint bit for bit, and with the projection the
    rows without a root outside equal it bit for bit, on random series with growing and with stationary samples (both kinds of row occur)."""
    rng = np.random.default_rng(seed)
    orders = sorted({p for L in (8, 12) for p in bw.AR_ORDERS[L]})
    out = {"orders": orders, "roots_vs_numpy_roots": 0.0, "rebuild_rel": 0.0, "rebuild_rel_numpy_poly": 0.0, "proj_modulus_excess": -1.0,
           "proj_recomputed_excess": -1.0, "proj_recomputed_rows": 0, "refl_modulus_excess": -1.0, "unmodified_rows_equal": True, "share_changed_min": 1.0,
           "share_changed_max": 0.0, "residual": 0.0, "fit_roll_equal": True, "series_rows_unmodified": 0, "series_rows_modified": 0, "series_mismatch_rows": 0,
           "cases": 0}
    for p in orders:
        b = 3000
        scale = rng.choice([0.35, 0.7, 1.1], size=(b, 1))
        w = scale * (rng.standard_normal((b, p)) + 1j * rng.standard_normal((b, p))) / math.sqrt(p)
        roots = companion_roots(w)
        c_true = w_to_coef(w)
        for k in range(0, b, 10):                                              # (a) 300 rows against numpy.roots
            ref = np.roots(c_true[k])
            d = np.abs(roots[k][:, None] - ref[None, :]).min(axis=1).max()
            out["roots_vs_numpy_roots"] = max(out["roots_vs_numpy_roots"], float(d) / max(1.0, float(np.abs(ref).max())))
        c = poly_from_roots(roots)                                              # (b)
        out["rebuild_rel"] = max(out["rebuild_rel"], float((np.abs(c - c_true).max(axis=1) / np.abs(c_true).max(axis=1)).max()))
        for k in range(0, b, 10):
            cp = np.poly(roots[k])
            out["rebuild_rel_numpy_poly"] = max(out["rebuild_rel_numpy_poly"], float(np.abs(cp - c_true[k]).max() / np.abs(c_true[k]).max()))
        ch = np.abs(roots).max(axis=1) > 1.0
        share = float(ch.mean())
        out["share_changed_min"], out["share_changed_max"] = min(out["share_changed_min"], share), max(out["share_changed_max"], share)
        for mode in ("project", "reflect"):
            w_new, rn, cn = rebuild_w(w, roots, ch, mode)
            excess = float(np.abs(rn).max() - 1.0) if rn.size else -1.0
            out["proj_modulus_excess" if mode == "project" else "refl_modulus_excess"] = max(out["proj_modulus_excess" if mode == "project" else "refl_modulus_excess"], excess)
            out["unmodified_rows_equal"] = out["unmodified_rows_equal"] and bool(np.array_equal(w_new[~ch], w[~ch]))
            if mode == "project":
                out["residual"] = max(out["residual"], poly_residual(cn, rn))
                if p > 1:
                    sep = np.full(rn.shape[0], np.inf)
                    for i1 in range(p):
                        for i2 in range(i1 + 1, p):
                            sep = np.minimum(sep, np.abs(rn[:, i1] - rn[:, i2]))
                    good = sep > 1e-3
                else:
                    good = np.ones(rn.shape[0], dtype=bool)
                if good.any():
                    rec = companion_roots(w_new[ch][good])
                    out["proj_recomputed_excess"] = max(out["proj_recomputed_excess"], float(np.abs(rec).max() - 1.0))
                    out["proj_recomputed_rows"] += int(good.sum())
            out["cases"] += 1
    # (d) series: half of the samples grow, half are stationary, so that the projection changes some rows and not others
    for L, s, fut in ((8, 10, 4), (12, 7, 4)):
        b = 60
        t = np.arange(L)[None, None, :]
        grow = np.where(np.arange(b) % 2 == 0, 1.3, 1.0)[:, None, None]
        base = (rng.standard_normal((b, s, 1)) + 1j * rng.standard_normal((b, s, 1)))
        x = base * grow ** t + 0.05 * (rng.standard_normal((b, s, L)) + 1j * rng.standard_normal((b, s, L)))
        for p in bw.AR_ORDERS[L]:
            ref = bw.predict_ar_joint(x, fut, p)
            w = ar_fit(x, p)
            out["fit_roll_equal"] = out["fit_roll_equal"] and bool(np.array_equal(ar_roll(x, w, fut), ref))
            roots = companion_roots(w)
            ch = np.abs(roots).max(axis=1) > 1.0
            w_s, rn, cn = rebuild_w(w, roots, ch, "project")
            got = ar_roll(x, w_s, fut)
            out["series_rows_unmodified"] += int((~ch).sum())
            out["series_rows_modified"] += int(ch.sum())
            out["series_mismatch_rows"] += rows_unequal(got, ref, ~ch)
            if rn.size:
                out["proj_modulus_excess"] = max(out["proj_modulus_excess"], float(np.abs(rn).max() - 1.0))
    out["ok"] = bool(out["roots_vs_numpy_roots"] <= 1e-8 and out["rebuild_rel"] <= G12_REBUILD_REL and out["rebuild_rel_numpy_poly"] <= G12_REBUILD_REL
                     and out["proj_modulus_excess"] <= G12_MODULUS and out["proj_recomputed_excess"] <= G12_MODULUS and out["refl_modulus_excess"] <= 0.0 + G12_MODULUS
                     and out["unmodified_rows_equal"] and out["fit_roll_equal"] and out["series_mismatch_rows"] == 0 and out["series_rows_modified"] > 0
                     and out["series_rows_unmodified"] > 0 and out["share_changed_min"] > 0.0 and out["share_changed_max"] < 1.0 and out["residual"] <= 1e-9)
    return out


# ============================================================================================ B. one cell
def _err_clean(pred, cf, nf):
    return bw.score(pred, cf, nf)[1]


def _cat(parts):
    return np.concatenate(parts, axis=0)


def run_cell20(blocks, n, T, A, K, L, model_fn, n_sel, ms, snr_db, log=log_default, tag="", keep_model=False):
    """One set at one SNR and prediction ratio: everything of task17_core.run_cell17 plus ar_dds, blend_dds_fit, blend_dds_w16, ar_sel_s, ar_dds_refl and the
    root diagnostics. Same arguments and conventions as run_cell17. Returns (arrays, meta, extra).
    Order of the work per block: the model, then the classical predictors, the noise-aware predictors of Task 17b, then the stabilised ones; every prediction is
    scored and (if the test half needs it) kept as soon as it is made, so that only one prediction per candidate is in memory at a time."""
    t_start = time.time()
    fut = T - L
    grid = tuple(bw.AR_ORDERS[L])
    n_test = n - n_sel
    s2_true = 2.0 * t15.noise_std_snr(ms, snr_db) ** 2
    kdd = lambda lab, p: "dd_%s_p%d" % (lab, p)
    kds = lambda lab, p: "dds_%s_p%d" % (lab, p)
    kdr = lambda lab, p: "ddr_%s_p%d" % (lab, p)
    dd_keys = [(lab, p) for lab in QLAB for p in grid]
    keys = (["hold", "model"] + ["hold_dd_" + lab for lab in QLAB] + ["ar_p%d" % p for p in grid] + [kdd(l, p) for l, p in dd_keys]
            + ["ddk_p%d" % p for p in grid] + ["ars_p%d" % p for p in grid] + [kds(l, p) for l, p in dd_keys] + [kdr(l, p) for l, p in dd_keys])
    err = {k: np.empty((n, fut)) for k in keys}
    pw = np.empty((n, fut))
    com = {"WW": np.empty((n, fut)), "Wy_noisy": np.empty((n, fut), np.complex128), "Wy_clean": np.empty((n, fut), np.complex128),
           "yy_noisy": np.empty((n, fut)), "yy_clean": np.empty((n, fut))}

    def new_ar_stats():
        return {"AA": np.empty((n, fut)), "AW": np.empty((n, fut), np.complex128), "Ay_noisy": np.empty((n, fut), np.complex128),
                "Ay_clean": np.empty((n, fut), np.complex128)}

    ars = {"ar": {p: new_ar_stats() for p in grid}, "dd": {c: new_ar_stats() for c in dd_keys}, "dds": {c: new_ar_stats() for c in dd_keys}}
    keep = {"cfut": [], "last": [], "pmod": []}
    for p in grid:
        keep["ar_p%d" % p] = []
    for lab, p in dd_keys:
        keep[kdd(lab, p)] = []
        keep[kds(lab, p)] = []
    modmax = {"ar_p%d" % p: np.empty(n) for p in grid}                      # largest root modulus of the fitted AR before the projection, per sample
    for lab, p in dd_keys:
        modmax[kdd(lab, p)] = np.empty(n)
    pm_all = []
    s2hat = {lab: np.empty(n) for lab in QLAB}
    fzero = {lab: np.empty(n) for lab in QLAB}
    mgain = {lab: np.empty(n) for lab in QLAB}
    tm = {}                                                         # seconds of each part of the predictors (fit + forecast + root step only, no scoring)
    bk = {"cls": 0.0, "dd": 0.0, "stab": 0.0, "mod": 0.0}
    g12 = {"rows_unmodified": 0, "rows_modified": 0, "mismatch_rows": 0, "max_projected_excess": -1.0, "max_reflected_excess": -1.0, "max_residual": 0.0,
           "candidate_blocks": 0}

    def tk(bucket, key, t0):
        dt = time.time() - t0
        if key is not None:
            tm[key] = tm.get(key, 0.0) + dt
        bk[bucket] += dt

    seen = 0
    for i, clean, noisy, noise in blocks:
        b = clean.shape[0]
        j = i + b
        if j > n or noisy.shape[2:] != (T, A, K):
            raise RuntimeError("STOP: block %d..%d does not fit the cell (n %d, shape %s)" % (i, j, n, noisy.shape))
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        hist = noisy[:, :, :L]
        lo = max(n_sel - i, 0)
        test_part = j > n_sel

        def consume(key, pred, bucket, stats=None, keep_as=None):
            """Score a prediction, add its blend statistics, keep its test half; the seconds go to `bucket` (as in run_cell17, whose classical and noise-aware seconds
            include the scoring) and not to the seconds of the predictor itself (timing_ar)."""
            t_s = time.time()
            err[key][i:j] = _err_clean(pred, cf, nf)
            if stats is not None:
                for f_, v in t15.stats_ar(pred, pm64, cf, nf).items():
                    ars[stats[0]][stats[1]][f_][i:j] = v
            if keep_as is not None and test_part:
                keep[keep_as].append(pred[lo:].astype(np.float32))
            bk[bucket] += time.time() - t_s

        t0 = time.time()
        pm = np.asarray(model_fn(noisy), dtype=np.float32)
        bk["mod"] += time.time() - t0
        if pm.shape != (b, 2, fut, A, K):
            raise RuntimeError("STOP: the model returned shape %s, expected %s" % (pm.shape, (b, 2, fut, A, K)))
        pm64 = pm.astype(np.float64)
        _, err["model"][i:j], _, pw[i:j] = bw.score(pm64, cf, nf)
        for f_, v in t15.stats_common(pm64, cf, nf).items():
            com[f_][i:j] = v
        if keep_model:
            pm_all.append(pm)
        if test_part:
            keep["cfut"].append(cf[lo:].copy())
            keep["last"].append(noisy[lo:, :, L - 1].copy())
            keep["pmod"].append(pm[lo:].copy())

        # ---- classical: hold, the joint AR at every order (ar_sel), and its stabilised version (ar_sel_s)
        t0 = time.time()
        ta = time.time()
        x = bw.to_series(hist)
        tk("cls", "ar_pre", ta)
        pr = bw.from_series(bw.predict_hold(x, fut), A, K)
        tk("cls", None, t0)
        consume("hold", pr, "cls")
        ar_pred = {}
        for p in grid:
            ta = time.time()
            ar_pred[p] = bw.from_series(bw.predict_ar_joint(x, fut, p), A, K)
            tk("cls", "ar_p%d" % p, ta)
            consume("ar_p%d" % p, ar_pred[p], "cls", stats=("ar", p), keep_as="ar_p%d" % p)
        for p in grid:
            ta = time.time()
            w = ar_fit(x, p)
            tk("stab", "ars_fit_p%d" % p, ta)
            ta = time.time()
            rts = companion_roots(w)
            mod = np.abs(rts).max(axis=1)
            ch = mod > 1.0
            w_s, rn, cn = rebuild_w(w, rts, ch, "project")
            tk("stab", "ars_roots_p%d" % p, ta)
            ta = time.time()
            pr = bw.from_series(ar_roll(x, w_s, fut), A, K)
            tk("stab", "ars_roll_p%d" % p, ta)
            modmax["ar_p%d" % p][i:j] = mod
            g12["rows_unmodified"] += int((~ch).sum())
            g12["rows_modified"] += int(ch.sum())
            g12["mismatch_rows"] += rows_unequal(pr, ar_pred[p], ~ch)
            if rn.size:
                g12["max_projected_excess"] = max(g12["max_projected_excess"], float(np.abs(rn).max() - 1.0))
                if i == 0:
                    g12["max_residual"] = max(g12["max_residual"], poly_residual(cn, rn))
            consume("ars_p%d" % p, pr, "stab")
        del ar_pred

        # ---- noise-aware: ar_dd (Task 17b) and the stabilised ar_dds / ar_dds_refl on the same series, per q and order
        ta = time.time()
        Z = t17.to_delay(t17.hist_complex(hist))
        P = t17.tap_power(Z)
        tk("dd", "dd_pre", ta)
        if i == 0:                                                   # gate G9 on the real history of the first block
            g9 = t17.g9_block(hist, Z, fut, grid, A, K)
        for q, lab in zip(QS, QLAB):
            ta = time.time()
            s2 = t17.noise_estimate(P, q)
            g_est = t17.dd_gain(P, s2)
            ser = t17.dd_series(Z, g_est)
            tk("dd", "dd_%s_gain" % lab, ta)
            s2hat[lab][i:j], fzero[lab][i:j], mgain[lab][i:j] = s2, (g_est == 0).mean(axis=1), g_est.mean(axis=1)
            for p in grid:
                ta = time.time()
                pr_dd = t17.dd_predict(ser, fut, p, A, K)
                tk("dd", kdd(lab, p), ta)
                ta = time.time()
                w = ar_fit(ser, p)
                tk("stab", "dds_fit_%s_p%d" % (lab, p), ta)
                ta = time.time()
                rts = companion_roots(w)
                mod = np.abs(rts).max(axis=1)
                ch = mod > 1.0
                w_s, rn, cn = rebuild_w(w, rts, ch, "project")
                tk("stab", "dds_roots_%s_p%d" % (lab, p), ta)
                ta = time.time()
                pr_s = dd_back(ar_roll(ser, w_s, fut), fut, A, K)
                tk("stab", "dds_roll_%s_p%d" % (lab, p), ta)
                ta = time.time()
                w_r, rr, _ = rebuild_w(w, rts, ch, "reflect")
                pr_r = dd_back(ar_roll(ser, w_r, fut), fut, A, K)
                tk("stab", "ddr_extra_%s_p%d" % (lab, p), ta)
                modmax[kdd(lab, p)][i:j] = mod
                g12["rows_unmodified"] += int((~ch).sum())
                g12["rows_modified"] += int(ch.sum())
                g12["candidate_blocks"] += 1
                g12["mismatch_rows"] += rows_unequal(pr_s, pr_dd, ~ch)
                if rn.size:
                    g12["max_projected_excess"] = max(g12["max_projected_excess"], float(np.abs(rn).max() - 1.0))
                    g12["max_reflected_excess"] = max(g12["max_reflected_excess"], float(np.abs(rr).max() - 1.0))
                    if i == 0:
                        g12["max_residual"] = max(g12["max_residual"], poly_residual(cn, rn))
                consume(kdd(lab, p), pr_dd, "dd", stats=("dd", (lab, p)), keep_as=kdd(lab, p))
                consume(kds(lab, p), pr_s, "stab", stats=("dds", (lab, p)), keep_as=kds(lab, p))
                consume(kdr(lab, p), pr_r, "stab")
                del pr_dd, pr_s, pr_r
            ta = time.time()
            pr = t17.dd_hold(Z * g_est[:, None, None, :], fut)
            tk("dd", None, ta)
            consume("hold_dd_" + lab, pr, "dd")
        ta = time.time()
        ser = t17.dd_series(Z, t17.dd_gain(P, np.full(b, s2_true)))          # ar_ddk: the true noise variance, unchanged
        tk("dd", None, ta)
        for p in grid:
            ta = time.time()
            pr = t17.dd_predict(ser, fut, p, A, K)
            tk("dd", None, ta)
            consume("ddk_p%d" % p, pr, "dd")
        seen += b
        if (i // max(b, 1)) % 20 == 0:
            log("%s: %d/%d samples (model %.0f s, classical %.0f s, noise-aware %.0f s, stabilised %.0f s)" % (tag, seen, n, bk["mod"], bk["cls"], bk["dd"], bk["stab"]))
    if seen != n:
        raise RuntimeError("STOP: %d samples came from the stream, %d expected" % (seen, n))
    t_cls, t_dd, t_stab, t_mod = bk["cls"], bk["dd"], bk["stab"], bk["mod"]

    # ---- selection: ar_sel and ar_ddk by order; ar_dd, ar_dds and ar_dds_refl by (q, order) jointly; ar_sel_s uses the order of ar_sel
    ov = {k: t15.overall_ratio(err[k], pw) for k in keys}
    sel_ar = {p: float(ov["ar_p%d" % p][:n_sel].mean()) for p in grid}
    sel_ars = {p: float(ov["ars_p%d" % p][:n_sel].mean()) for p in grid}
    sel_ddk = {p: float(ov["ddk_p%d" % p][:n_sel].mean()) for p in grid}
    sel = {"dd": {c: float(ov[kdd(*c)][:n_sel].mean()) for c in dd_keys}, "dds": {c: float(ov[kds(*c)][:n_sel].mean()) for c in dd_keys},
           "ddr": {c: float(ov[kdr(*c)][:n_sel].mean()) for c in dd_keys}}
    p_ar = min(grid, key=lambda p: sel_ar[p])
    p_ddk = min(grid, key=lambda p: sel_ddk[p])
    p_q = {f: {lab: min(grid, key=lambda p: sel[f][(lab, p)]) for lab in QLAB} for f in sel}      # the order selected for each q (ties: the smaller order)
    choice = {}
    for f in sel:                                                 # joint choice: lowest score; on ties the larger q, then the smaller order
        score, _negq, p_f, lab_f = min((sel[f][(lab, p)], -q, p, lab) for q, lab in zip(QS, QLAB) for p in grid)
        assert p_f == p_q[f][lab_f]
        choice[f] = (score, lab_f, p_f)
    score_dd, lab_dd, p_dd = choice["dd"]
    score_dds, lab_dds, p_dds = choice["dds"]
    score_ddr, lab_ddr, p_ddr = choice["ddr"]
    q_dd, q_dds, q_ddr = QS[QLAB.index(lab_dd)], QS[QLAB.index(lab_dds)], QS[QLAB.index(lab_ddr)]
    n16 = min(16, n_sel)
    st = {"ar": t15.merge_stats(com, ars["ar"][p_ar]), "dd": t15.merge_stats(com, ars["dd"][(lab_dd, p_dd)]), "dds": t15.merge_stats(com, ars["dds"][(lab_dds, p_dds)])}
    w, berr = {}, {}
    for f, name in (("ar", "std"), ("dd", "dd"), ("dds", "dds")):
        w["fit_" + name], w["w16_" + name] = t15.fit_weight(st[f], n_sel), t15.fit_weight(st[f], n16)
        berr["fit_" + name], berr["w16_" + name] = t15.blend_err(st[f], "clean", w["fit_" + name]), t15.blend_err(st[f], "clean", w["w16_" + name])
    e_ar, e_dd, e_dds = err["ar_p%d" % p_ar], err[kdd(lab_dd, p_dd)], err[kds(lab_dds, p_dds)]
    rel = {}
    for f, name, e in (("ar", "std", e_ar), ("dd", "dd", e_dd), ("dds", "dds", e_dds)):
        rel["w0_" + name] = float(np.max(np.abs(t15.blend_err(st[f], "clean", np.zeros(fut)) / err["model"] - 1.0)))
        rel["w1_" + name] = float(np.max(np.abs(t15.blend_err(st[f], "clean", np.ones(fut)) / e - 1.0)))
    score_std = sel_ar[p_ar]
    auto = "ar_dd" if score_dd < score_std else "ar_sel"
    suffix = "dd" if auto == "ar_dd" else "std"
    me = {"hold": err["hold"], "ar_sel": e_ar, "ar_dd": e_dd, "ar_auto": e_dd if auto == "ar_dd" else e_ar, "model": err["model"],
          "blend_fit": berr["fit_std"], "blend_w16": berr["w16_std"], "blend_dd_fit": berr["fit_dd"], "blend_dd_w16": berr["w16_dd"],
          "blend_auto_fit": berr["fit_" + suffix], "blend_auto_w16": berr["w16_" + suffix], "ar_ddk": err["ddk_p%d" % p_ddk],
          "hold_dd": err["hold_dd_" + lab_dd],
          "ar_dds": e_dds, "blend_dds_fit": berr["fit_dds"], "blend_dds_w16": berr["w16_dds"], "ar_sel_s": err["ars_p%d" % p_ar],
          "ar_dds_refl": err[kdr(lab_ddr, p_ddr)]}
    for lab in QLAB:
        me["ar_dd_" + lab] = err[kdd(lab, p_q["dd"][lab])]
    arrays = {"pow1": pw[n_sel:, 0], "powo": pw[n_sel:].mean(axis=1)}
    for m in NMSE_METHODS20:
        arrays["e1." + m] = me[m][n_sel:, 0]
        arrays["eo." + m] = me[m][n_sel:].mean(axis=1)
    for k, v in w.items():
        arrays["w." + k] = v
    arrays["root.ar_sel"] = modmax["ar_p%d" % p_ar][n_sel:]
    arrays["root.ar_dd"] = modmax[kdd(lab_dd, p_dd)][n_sel:]
    arrays["root.ar_dds"] = modmax[kdd(lab_dds, p_dds)][n_sel:]
    roots_meta = {}
    for name, key, lab_, p_ in (("ar_sel", "ar_p%d" % p_ar, "", p_ar), ("ar_dd", kdd(lab_dd, p_dd), lab_dd, p_dd), ("ar_dds", kdd(lab_dds, p_dds), lab_dds, p_dds)):
        v = modmax[key][n_sel:]
        roots_meta[name] = dict(q_label=lab_, order=int(p_), n_test=int(v.shape[0]), share_outside=float((v > 1.0).mean()), median_max_modulus=float(np.median(v)),
                                max_max_modulus=float(v.max()), share_outside_all_samples=float((modmax[key] > 1.0).mean()))
    # per step (all predicted steps): set values of every method and the error correlation between the model and the joint AR (test half and selection half)
    step_nmse = {m: [db(float((me[m][n_sel:, k] / pw[n_sel:, k]).mean())) for k in range(fut)] for m in NMSE_METHODS20}
    for name, e in (("ar_sel", e_ar), ("ar_dd", e_dd), ("ar_dds", e_dds)):
        arrays["corr.test." + name] = np.array([t15._corr(e[n_sel:, k], err["model"][n_sel:, k]) for k in range(fut)])
        arrays["corr.fit." + name] = np.array([t15._corr(e[:n_sel, k], err["model"][:n_sel, k]) for k in range(fut)])

    # ---- multi-user rate on the test half
    t0 = time.time()
    cfut, last, pmod = _cat(keep["cfut"]), _cat(keep["last"]), _cat(keep["pmod"])
    pa, pdd, pdds = _cat(keep["ar_p%d" % p_ar]), _cat(keep[kdd(lab_dd, p_dd)]), _cat(keep[kds(lab_dds, p_dds)])
    for k in list(keep):
        keep[k] = None
    wf = {k: w[k][None, None, :, None, None] for k in w}

    def blend(wk, a):
        return wf[wk] * a.astype(np.float64) + (1.0 - wf[wk]) * pmod.astype(np.float64)

    fns = {"hold": lambda: np.repeat(last[:, :, None], fut, axis=2), "ar_sel": lambda: pa, "ar_dd": lambda: pdd, "model": lambda: pmod,
           "blend_fit": lambda: blend("fit_std", pa), "blend_w16": lambda: blend("w16_std", pa),
           "blend_dd_fit": lambda: blend("fit_dd", pdd), "blend_dd_w16": lambda: blend("w16_dd", pdd),
           "ar_dds": lambda: pdds, "blend_dds_fit": lambda: blend("fit_dds", pdds), "blend_dds_w16": lambda: blend("w16_dds", pdds)}
    U0, users_list = t17.mu_users(A)
    mu = t17.mu_cell(cfut, {m: fns[m] for m in MU_METHODS20}, ms, users_list)
    meta_mu, mu_steps = {}, {}
    for U, r in mu.items():
        arrays["mu.u%d.groups" % U] = r["idx"]
        for g in t17.MU_GAMMAS_DB:
            arrays["mu.u%d.g%d.perfect" % (U, int(g))] = r["perfect"][g]
            for m in MU_METHODS20:
                arrays["mu.u%d.g%d.%s" % (U, int(g), m)] = r["loss"][m][g]
        meta_mu[str(U)] = dict(n_groups=int(r["idx"].shape[0]), dropped=int(n_test - r["idx"].shape[0] * U), oracle_loss_max=r["oracle_loss_max"])
        mu_steps[str(U)] = dict(perfect=[float(v) for v in r["perfect_step"]], loss={m: [float(v) for v in r["loss_step"][m]] for m in MU_METHODS20})
    # gate G11: U = 1 against the single-user metric of Task 15b, on the same arrays
    u1_preds = {m: fns[m]() for m in t17.G11_METHODS}
    g11_diff, g11_loss = t17.mu_u1_check(cfut, u1_preds)
    del u1_preds
    gz = t17.to_complex(cfut)
    g_fut = (gz.real ** 2 + gz.imag ** 2).mean(axis=(1, 2, 3)) / (2.0 * ms)       # clean-future power of each test sample / file reference (per complex entry)
    del gz
    t_mu = time.time() - t0

    # ---- noise-estimate diagnostics for every q, timing of the predictors
    noise = {}
    for q, lab in zip(QS, QLAB):
        ratio = s2hat[lab] / s2_true
        noise[lab] = dict(q=q, s2_ratio_mean=float(ratio.mean()), s2_ratio_median=float(np.median(ratio)), s2_ratio_p5=float(np.percentile(ratio, 5)),
                          s2_ratio_p95=float(np.percentile(ratio, 95)), frac_taps_zero_gain=float(fzero[lab].mean()), mean_gain=float(mgain[lab].mean()))
    per1000 = 1000.0 / n
    ar_all = tm["ar_pre"] + sum(tm["ar_p%d" % p] for p in grid)
    ar_chosen = tm["ar_pre"] + tm["ar_p%d" % p_ar]
    dd_all = tm["dd_pre"] + sum(tm["dd_%s_gain" % lab] for lab in QLAB) + sum(tm[kdd(lab, p)] for lab, p in dd_keys)
    dd_chosen = tm["dd_pre"] + tm["dd_%s_gain" % lab_dd] + tm[kdd(lab_dd, p_dd)]
    fr = lambda lab, p: tm["dds_fit_%s_p%d" % (lab, p)] + tm["dds_roll_%s_p%d" % (lab, p)]           # fit + forecast of ar_dds without the root step
    rt = lambda lab, p: tm["dds_roots_%s_p%d" % (lab, p)]
    dds_all = tm["dd_pre"] + sum(tm["dd_%s_gain" % lab] for lab in QLAB) + sum(fr(lab, p) for lab, p in dd_keys)
    dds_chosen = tm["dd_pre"] + tm["dd_%s_gain" % lab_dds] + fr(lab_dds, p_dds)
    ars_chosen = tm["ar_pre"] + tm["ars_fit_p%d" % p_ar] + tm["ars_roll_p%d" % p_ar]
    timing_ar = dict(n=n, ar_sel_fit_forecast=ar_chosen * per1000, ar_sel_search=(ar_all - ar_chosen) * per1000,
                     ar_dd_fit_forecast=dd_chosen * per1000, ar_dd_search=(dd_all - dd_chosen) * per1000,
                     ar_dd_transform_part=(tm["dd_pre"] + tm["dd_%s_gain" % lab_dd]) * per1000,
                     ar_dds_fit_forecast=dds_chosen * per1000, ar_dds_search=(dds_all - dds_chosen) * per1000,
                     ar_dds_root_step=rt(lab_dds, p_dds) * per1000, ar_dds_search_root_step=(sum(rt(lab, p) for lab, p in dd_keys) - rt(lab_dds, p_dds)) * per1000,
                     ar_sel_s_fit_forecast=ars_chosen * per1000, ar_sel_s_root_step=tm["ars_roots_p%d" % p_ar] * per1000,
                     candidates_ar_sel=len(grid), candidates_ar_dd=len(dd_keys), candidates_ar_dds=len(dd_keys),
                     parts_seconds={k: float(v) for k, v in sorted(tm.items())})
    meta = dict(version=VERSION, n=n, T=T, A=A, K=K, L=L, fut=fut, n_sel=n_sel, n_test=n_test, n16=n16, grid=list(grid),
                selected_p=int(p_ar), selected_p_dd=int(p_dd), selected_p_ddk=int(p_ddk), selected_q_dd=float(q_dd), selected_q_label=lab_dd,
                selected_p_dds=int(p_dds), selected_q_dds=float(q_dds), selected_q_label_dds=lab_dds,
                selected_p_ddr=int(p_ddr), selected_q_ddr=float(q_ddr), selected_q_label_ddr=lab_ddr,
                selected_p_by_q={lab: int(p_q["dd"][lab]) for lab in QLAB}, selected_p_by_q_dds={lab: int(p_q["dds"][lab]) for lab in QLAB},
                selected_p_by_q_ddr={lab: int(p_q["ddr"][lab]) for lab in QLAB},
                sel_scores={"ar": {str(p): v for p, v in sel_ar.items()}, "ars": {str(p): v for p, v in sel_ars.items()},
                            "dd": {lab: {str(p): sel["dd"][(lab, p)] for p in grid} for lab in QLAB},
                            "dds": {lab: {str(p): sel["dds"][(lab, p)] for p in grid} for lab in QLAB},
                            "ddr": {lab: {str(p): sel["ddr"][(lab, p)] for p in grid} for lab in QLAB},
                            "ddk": {str(p): v for p, v in sel_ddk.items()}},
                auto_choice=auto, score_ar_sel=score_std, score_ar_dd=score_dd, score_ar_dds=score_dds, score_ar_dds_refl=score_ddr,
                s2_true=s2_true, noise=noise, s2_ratio_mean=noise[lab_dd]["s2_ratio_mean"], s2_ratio_median=noise[lab_dd]["s2_ratio_median"],
                s2_ratio_p5=noise[lab_dd]["s2_ratio_p5"], s2_ratio_p95=noise[lab_dd]["s2_ratio_p95"],
                frac_taps_zero_gain=noise[lab_dd]["frac_taps_zero_gain"], mean_gain=noise[lab_dd]["mean_gain"],
                g9_equal_rel=g9["equal_rel"], g9_roundtrip=g9["roundtrip"], g9_hold_equal_rel=g9["hold_equal_rel"],
                g12=g12, roots=roots_meta,
                selftest=rel, mu_users=list(users_list), mu_primary_users=int(U0), mu=meta_mu, mu_steps=mu_steps, mu_seed=t17.MU_SEED,
                g11_same_run_max_diff=g11_diff, g11_loss=g11_loss, step_nmse_db=step_nmse, timing_ar=timing_ar,
                model_seconds=t_mod, classical_seconds=t_cls, noise_aware_seconds=t_dd, stabilised_seconds=t_stab, mu_seconds=t_mu, seconds=time.time() - t_start,
                ms=ms, snr_db=snr_db, noise_variance_true=s2_true, future_power_over_reference_min=float(g_fut.min()),
                future_power_over_reference_max=float(g_fut.max()), future_power_over_reference_mean=float(g_fut.mean()))
    extra = {"pw": pw}
    if keep_model:
        extra["pm_all"] = np.concatenate(pm_all, axis=0)
    return arrays, meta, extra


def replay_task15b(blocks, n, T, A, K, L, pm_all, n_sel, link=True):
    """As task17_core.replay_task15b (Task 15b's own run_cell with the model predictions of this run replayed): the Task 15b numbers on the same blocks."""
    return t17.replay_task15b(blocks, n, T, A, K, L, pm_all, n_sel, link=link)


def replay_task17(blocks, n, T, A, K, L, pm_all, n_sel, ms, snr_db):
    """Gate G13 in TINY mode: task17_core.run_cell17 on the same blocks with the model predictions of this run replayed. Returns (arrays, meta)."""
    state = {"pos": 0}

    def fn(noisy):
        b = noisy.shape[0]
        out = pm_all[state["pos"]:state["pos"] + b]
        state["pos"] += b
        return out

    arrays, meta, _ = t17.run_cell17(blocks, n, T, A, K, L, fn, n_sel, ms, snr_db, log=lambda m: None, tag="replay17", keep_model=False)
    return arrays, meta


# ============================================================================================ C. tables and bootstrap
def nmse_ratios20(arrays):
    """{method: (step-1 ratios [n_test], overall ratios [n_test])} on the test half, float64, for every method of NMSE_METHODS20."""
    p1, po = np.asarray(arrays["pow1"], np.float64), np.asarray(arrays["powo"], np.float64)
    return {m: (np.asarray(arrays["e1." + m], np.float64) / p1, np.asarray(arrays["eo." + m], np.float64) / po) for m in NMSE_METHODS20}


def cell_rows20(arrays, meta):
    """[(method, step1_db, overall_db)] on the test half."""
    r = nmse_ratios20(arrays)
    return [(m, db(float(r[m][0].mean())), db(float(r[m][1].mean()))) for m in NMSE_METHODS20]


def nmse_diff_rows20(arrays, meta, cache):
    """As task17_core.nmse_diff_rows with the methods and pairs of Task 20 (paired bootstrap over samples and circular block bootstrap of 50, 2,000 resamples,
    seed 1234; verdict from the wider interval)."""
    r = nmse_ratios20(arrays)
    n = r["hold"][0].shape[0]
    if n not in cache:
        cache[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    rows = []
    for si, stat in ((0, "step1"), (1, "overall")):
        dbs = {m: [10.0 * np.log10(r[m][si][idx].mean(axis=1)) for idx in cache[n]] for m in NMSE_METHODS20}
        for a, b in NMSE_PAIRS20:
            point = db(float(r[a][si].mean())) - db(float(r[b][si].mean()))
            ci = []
            for k in range(2):
                d = dbs[a][k] - dbs[b][k]
                ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
            rows.append((stat, a, b, point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)))
    return rows


def mu_point_rows20(arrays, meta):
    """Per (users U, gamma, method): (U, gamma, method, n_groups, loss step 1, loss horizon average, perfect-CSI rate step 1, average), means over the groups."""
    rows = []
    for U in meta["mu_users"]:
        for g in t17.MU_GAMMAS_DB:
            pf = np.asarray(arrays["mu.u%d.g%d.perfect" % (U, int(g))], np.float64)
            for m in MU_METHODS20:
                l = np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64)
                rows.append((U, int(g), m, l.shape[0], float(l[:, 0].mean()), float(l[:, 1].mean()), float(pf[:, 0].mean()), float(pf[:, 1].mean())))
    return rows


def mu_diff_rows20(arrays, meta):
    """As task17_core.mu_diff_rows with the methods and pairs of Task 20 (paired bootstrap over groups, 2,000 resamples, seed 1234)."""
    rows = []
    for U in meta["mu_users"]:
        ng = np.asarray(arrays["mu.u%d.groups" % U]).shape[0]
        idx = t15.boot_indices(ng)
        for g in t17.MU_GAMMAS_DB:
            loss = {m: np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64) for m in MU_METHODS20}
            for si, stat in ((0, "step1"), (1, "avg")):
                boots = {m: loss[m][:, si][idx].mean(axis=1) for m in MU_METHODS20}
                for a, b in MU_PAIRS20:
                    point = float(loss[a][:, si].mean() - loss[b][:, si].mean())
                    d = boots[a] - boots[b]
                    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
                    rows.append((U, int(g), stat, a, b, point, lo, hi, t15.verdict(lo, hi)))
    return rows


def order_rows20(meta):
    """Rows (predictor, q label, q, order p, selection score = mean overall ratio on the selection half, selected, selected within its q): ar_sel, ar_sel_s (the
    order of ar_sel is used; its own scores are listed for information), ar_dd, ar_dds and ar_dds_refl (one row per (q, order)), ar_ddk."""
    sc, grid = meta["sel_scores"], meta["grid"]
    rows = [("ar_sel", "", "", p, sc["ar"][str(p)], int(p == meta["selected_p"]), int(p == meta["selected_p"])) for p in grid]
    rows += [("ar_sel_s", "", "", p, sc["ars"][str(p)], int(p == meta["selected_p"]), int(p == meta["selected_p"])) for p in grid]
    for pred, tag, sufx in (("ar_dd", "dd", ""), ("ar_dds", "dds", "_dds"), ("ar_dds_refl", "ddr", "_ddr")):
        for q, lab in zip(QS, QLAB):
            rows += [(pred, lab, q, p, sc[tag][lab][str(p)], int(lab == meta["selected_q_label" + ("" if tag == "dd" else sufx)] and p == meta["selected_p" + ("_dd" if tag == "dd" else sufx)]),
                      int(p == meta["selected_p_by_q" + sufx][lab])) for p in grid]
    rows += [("ar_ddk", "", "", p, sc["ddk"][str(p)], int(p == meta["selected_p_ddk"]), int(p == meta["selected_p_ddk"])) for p in grid]
    return rows


def step_rows20(meta):
    return [(m, k + 1, v) for m in NMSE_METHODS20 for k, v in enumerate(meta["step_nmse_db"][m])]


def rate_step_rows20(meta):
    rows = []
    for U in meta["mu_users"]:
        st = meta["mu_steps"][str(U)]
        for m in MU_METHODS20:
            rows += [(U, m, k + 1, v, st["perfect"][k]) for k, v in enumerate(st["loss"][m])]
    return rows


def corr_rows20(arrays, meta):
    rows = []
    for name in ("ar_sel", "ar_dd", "ar_dds"):
        te, fi = np.asarray(arrays["corr.test." + name], np.float64), np.asarray(arrays["corr.fit." + name], np.float64)
        rows += [("model_vs_" + name, k + 1, float(te[k]), float(fi[k])) for k in range(len(te))]
    return rows


def timing_ar_row20(meta):
    """(n, candidates ar_sel, ar_dd, ar_dds, then seconds per 1,000 samples: ar_sel fit + forecast, ar_sel order search, ar_dd fit + forecast, ar_dd (q, order)
    search, the transform and gain part of ar_dd, ar_dds fit + forecast (root step excluded), ar_dds search (root step excluded), ar_dds root step of the
    chosen candidate, root step of the other candidates, ar_sel_s fit + forecast, ar_sel_s root step)."""
    t = meta["timing_ar"]
    return (t["n"], t["candidates_ar_sel"], t["candidates_ar_dd"], t["candidates_ar_dds"], t["ar_sel_fit_forecast"], t["ar_sel_search"], t["ar_dd_fit_forecast"],
            t["ar_dd_search"], t["ar_dd_transform_part"], t["ar_dds_fit_forecast"], t["ar_dds_search"], t["ar_dds_root_step"], t["ar_dds_search_root_step"],
            t["ar_sel_s_fit_forecast"], t["ar_sel_s_root_step"])


def robust_rows(arrays):
    """Per method of NMSE_METHODS20: (method, median over the test samples of the per-sample overall NMSE in dB, number of test samples whose overall error
    exceeds the signal power (per-sample overall ratio above 1), number of test samples)."""
    r = nmse_ratios20(arrays)
    return [(m, db(float(np.median(r[m][1]))), int((r[m][1] > 1.0).sum()), int(r[m][1].shape[0])) for m in NMSE_METHODS20]


def root_rows(meta):
    """Per method (ar_sel, ar_dd, ar_dds): (method, q label, order, test samples, share of test samples with at least one root outside the unit circle before
    the projection, median and maximum over the test samples of the largest root modulus)."""
    return [(m, v["q_label"], v["order"], v["n_test"], v["share_outside"], v["median_max_modulus"], v["max_max_modulus"]) for m, v in meta["roots"].items()]


# ============================================================================================ D. gate G13: the Task 17 values
def g13_values(arrays, meta, version):
    """The values that gate G13 compares, from a Task 17 or a Task 20 run of one cell: {'methods': {m: [step1, overall]} for the 16 methods of Task 17,
    'rate': {'U|gamma|method': [loss step 1, loss average]} for the 8 methods of Task 17 and {'U|gamma|perfect': [rate step 1, rate average]}, 'choice': ...}."""
    if version == 17:
        rows, prow = t17.cell_rows17(arrays, meta), t17.mu_point_rows(arrays, meta)
    else:
        rows, prow = cell_rows20(arrays, meta), mu_point_rows20(arrays, meta)
    vals = dict(methods={m: [s1, ov] for m, s1, ov in rows if m in T17_METHODS}, rate={},
                choice=dict(selected_p_ar_sel=meta["selected_p"], selected_p_ar_dd=meta["selected_p_dd"], selected_q_ar_dd=round(meta["selected_q_dd"], 2),
                            selected_p_ar_ddk=meta["selected_p_ddk"], ar_auto_choice=meta["auto_choice"]))
    for U, g, m, ng, l1, la, p1, pa in prow:
        if m in T17_MU_METHODS:
            vals["rate"]["%d|%d|%s" % (U, g, m)] = [l1, la]
        vals["rate"]["%d|%d|perfect" % (U, g)] = [p1, pa]
    return vals


def g13_compare(ref, mine, ref_name):
    """Gate G13: every Task 17 method of this cell against the reference values (Task 17 csv in FULL; Task 17's own run_cell17 replayed in TINY).
    NMSE (step 1 and overall) within G13_LIMIT_DB; rate loss within the Task 17 tolerance (task17_core.G11_REF_ABS + G11_REF_REL * |value|), perfect-CSI rate
    within G13_PERFECT_ABS; the selected order of ar_sel equal. Returns (ok, detail dict with the lists of every compared value)."""
    nmse_list, rate_list = [], []
    worst_n, where_n = -1.0, ""                                                  # -1: the first value compared sets "where", even when every difference is 0
    for m in T17_METHODS:
        for k, nm in enumerate(("step1", "overall")):
            d = mine["methods"][m][k] - ref["methods"][m][k]
            nmse_list.append((m, nm, mine["methods"][m][k], ref["methods"][m][k], d))
            if abs(d) > worst_n:
                worst_n, where_n = abs(d), f"{m} {nm}"
    worst_r, where_r, worst_ratio = 0.0, "", -1.0
    ok_rate = True
    for key, rv in ref["rate"].items():
        mv = mine["rate"][key]
        perfect = key.endswith("|perfect")
        for k in (0, 1):
            tol = G13_PERFECT_ABS if perfect else t17.G11_REF_ABS + t17.G11_REF_REL * abs(rv[k])
            d = mv[k] - rv[k]
            rate_list.append((key, "step1" if k == 0 else "avg", mv[k], rv[k], d, tol))
            ok_rate = ok_rate and abs(d) <= tol
            if abs(d) / tol > worst_ratio:
                worst_ratio, worst_r, where_r = abs(d) / tol, abs(d), f"{key} {'step1' if k == 0 else 'avg'}"
    worst_n, worst_ratio = max(worst_n, 0.0), max(worst_ratio, 0.0)
    p_equal = int(mine["choice"]["selected_p_ar_sel"]) == int(ref["choice"]["selected_p_ar_sel"])
    other_equal = {k: (mine["choice"][k] == ref["choice"][k]) for k in ("selected_p_ar_dd", "selected_q_ar_dd", "selected_p_ar_ddk", "ar_auto_choice")}
    ok = worst_n <= G13_LIMIT_DB and ok_rate and p_equal
    return ok, dict(worst_nmse_db=worst_n, where_nmse=where_n, worst_rate=worst_r, where_rate=where_r, worst_rate_over_tolerance=worst_ratio, n_rate_values=len(rate_list),
                    n_nmse_values=len(nmse_list), p_ar_sel_equal=p_equal, other_choices_equal=other_equal, reference=ref_name, nmse=nmse_list, rate=rate_list)

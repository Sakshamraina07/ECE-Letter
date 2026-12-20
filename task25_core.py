"""Task 25: the functions behind kaggle/task25_kaggle.ipynb (a control run on top of Task 20). Imported by the notebook, by the laptop dry run
(kaggle/run_task25_locally.py) and by task25_summary_tables.py. Nothing here runs a model on import. It sits on task20_core, task17_core and task15b_core,
none of which is changed.

How it is built. run_cell25 first calls task20_core.run_cell20 on the cell (the Task 20 cell computation, unchanged: 21 NMSE methods, 11 multi-user rate methods,
all gates of Task 20), keeping the model predictions of the cell. It then makes a SECOND pass over the same noisy stream (same seed, same blocks, so the same
noisy history) with the model predictions replayed, and computes the new methods:

  blend_hold_fit, blend_hold_w16   the blend procedure of blend_fit (weights per future step, clipped to [0, 1], fitted on the selection half against the noisy
                                   future) with the hold predictor in place of the joint AR
  blend_holddd_fit                 the same with hold_dd (the denoised hold) at the q that ar_dds chose in this cell
  model_gain_fit, model_gain_w16   the model times one real gain per future step, least squares on the selection half (w16: its first 16 samples) against the
                                   noisy future, no clipping; the gains are stored
  ar_ext                           (NMSE only) joint AR with the order grid extended to {1,2,4,5,6,7} (8 history samples) and {1,2,4,6,8,10,11} (12), order chosen
                                   as for ar_sel (lowest mean overall error ratio against the clean future on the selection half)
  ar_vp                            (NMSE only) the vector Prony predictor (Yin et al. 2020, Algorithm 1, as specified in the task text): order = history length - 1,
                                   one target per series (the last history sample), one coefficient vector shared by all series, pseudo-inverse, no ridge, rolled forward
  rate                             of blend_hold_fit and blend_holddd_fit (all gammas and user counts), on the same groups as Task 20

Gates added here (the gates of Task 20 stay): G14 every Task 20 method reproduces the imported Task 20 values; G15 the second pass reproduces model, hold,
hold_dd and ar_sel errors, powers, groups and perfect-CSI rates of the first pass; G16 blend with weight 0 equals the model, with weight 1 the predictor, gain 1
equals the model, the gain solves its normal equation; G17 (no data) ar_vp is exact on noise-free exponentials.

Revision 25b (the same files, rebuilt in place; the first pass and every Task 25 value are unchanged). The second pass gains, in all units:

  A. selection without clean data   ar_sel_nz, ar_dds_nz (and the 16-sample versions ar_sel_nz16, ar_dds_nz16): the order (and q) are chosen as in Task 20 but on the
                                   NOISY future of the selection half, error and power both noisy (the selection score of a candidate is the mean over the first n_use
                                   selection samples of the per-sample ratio mean_steps |pred - noisy future|^2 / mean_steps |noisy future|^2; n_use = n_sel or 16).
                                   Blends with the model (weights as in blend_fit: noisy future, clipped, n_sel or the same first 16 samples), hold_dd with the q of
                                   ar_dds_nz / ar_dds_nz16 blended with the model, and the fixed settings ar_fix (joint AR, order = history / 2) and ar_dds_fq10 / fq25 /
                                   fq50 (ar_dds with order = history / 2 and q fixed). Orders and q are recorded beside the Task 20 choice.
  B. controls                       blend_ar_hold_fit (ar_sel + hold), blend_dds_holddd_fit (ar_dds + hold_dd), blend_ext_fit (ar_ext + model); the PAD predictor of Yin
                                   et al. 2020, Algorithm 2 (ar_pad_g90, g99, g100); SGCS against the clean channel of hold, ar_sel, ar_dds, model, blend_fit, blend_dds_fit
                                   and blend_hold_fit (per sample: step 1 and horizon mean; per step: mean over the test half).
  C. rate                           of blend_dds_nz_fit, blend_dds_nz16, blend_holddd_nz_fit, blend_holddd_nz16, blend_hold_w16 and model_gain_fit.
Gates added: G19 (where a method selected on noisy data coincides with the Task 20 method, its per-sample errors are equal; the same for ar_fix and the fq versions;
the recomputed candidates at the Task 20 choices reproduce Task 20), G20 (no data: ar_pad_g100 is exact on noise-free taps of at most N exponentials), G21 (no data:
SGCS of the clean channel with itself is 1, invariant to a complex scalar per subcarrier).
"""
import math
import time

import numpy as np

import baselines_wifo as bw
import task15b_core as t15
import task17_core as t17
import task20_core as t20

VERSION = "task25"
REVISION = "25b"                       # the second pass of revision 25b is the one described above; units of an older revision are not reused
QS, QLAB = t17.QS, t17.QLAB
AR_EXT_ORDERS = {8: (1, 2, 4, 5, 6, 7), 12: (1, 2, 4, 6, 8, 10, 11)}        # the orders of ar_ext by history length (bw.AR_ORDERS: {8: (1, 2, 4), 12: (1, 2, 4, 6)})
NEW_NMSE = ["blend_hold_fit", "blend_hold_w16", "blend_holddd_fit", "model_gain_fit", "model_gain_w16", "ar_ext", "ar_vp"]
NEW_NMSE_B = ["ar_sel_nz", "ar_dds_nz", "ar_sel_nz16", "ar_dds_nz16", "blend_nz_fit", "blend_dds_nz_fit", "blend_nz16", "blend_dds_nz16",
              "blend_holddd_nz_fit", "blend_holddd_nz16", "ar_fix", "ar_dds_fq10", "ar_dds_fq25", "ar_dds_fq50",
              "blend_ar_hold_fit", "blend_dds_holddd_fit", "blend_ext_fit", "ar_pad_g90", "ar_pad_g99", "ar_pad_g100"]
NMSE_METHODS25 = list(t20.NMSE_METHODS20) + NEW_NMSE + NEW_NMSE_B
NEW_MU = ["blend_hold_fit", "blend_holddd_fit"]
NEW_MU_B = ["blend_dds_nz_fit", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16", "blend_hold_w16", "model_gain_fit"]
MU_METHODS25 = list(t20.MU_METHODS20) + NEW_MU + NEW_MU_B
NEW_NMSE_PAIRS = [("blend_hold_fit", "model"), ("blend_holddd_fit", "model"), ("model_gain_fit", "model"), ("blend_fit", "blend_hold_fit"),
                  ("blend_dds_fit", "blend_holddd_fit"), ("blend_dds_fit", "blend_hold_fit"), ("blend_fit", "model_gain_fit"), ("blend_dds_fit", "model_gain_fit"),
                  ("ar_ext", "ar_sel"), ("ar_vp", "ar_sel")]
NEW_NMSE_PAIRS_B = [("ar_sel_nz", "ar_sel"), ("ar_dds_nz", "ar_dds"), ("ar_sel_nz16", "ar_sel"), ("ar_dds_nz16", "ar_dds"),
                    ("blend_nz_fit", "model"), ("blend_dds_nz_fit", "model"), ("blend_nz16", "model"), ("blend_dds_nz16", "model"),
                    ("blend_nz_fit", "blend_fit"), ("blend_dds_nz_fit", "blend_dds_fit"),
                    ("blend_dds_nz_fit", "blend_holddd_nz_fit"), ("blend_dds_nz16", "blend_holddd_nz16"),
                    ("blend_nz16", "blend_hold_w16"), ("blend_nz16", "model_gain_w16"), ("blend_dds_nz16", "model_gain_w16"),
                    ("blend_holddd_nz_fit", "model"), ("blend_holddd_nz16", "model"), ("blend_ar_hold_fit", "model"), ("blend_dds_holddd_fit", "model"),
                    ("blend_ext_fit", "blend_fit"),
                    ("ar_fix", "ar_sel"), ("ar_dds_fq10", "ar_dds"), ("ar_dds_fq25", "ar_dds"), ("ar_dds_fq50", "ar_dds"),
                    ("ar_pad_g90", "ar_sel"), ("ar_pad_g99", "ar_sel"), ("ar_pad_g100", "ar_sel"), ("ar_vp", "ar_pad_g100")]
NMSE_PAIRS25 = list(t20.NMSE_PAIRS20) + NEW_NMSE_PAIRS + NEW_NMSE_PAIRS_B
PAIR_METHODS25 = sorted({m for pair in NMSE_PAIRS25 for m in pair}, key=NMSE_METHODS25.index)
NEW_MU_PAIRS = [("blend_hold_fit", "model"), ("blend_hold_fit", "blend_dds_fit"), ("blend_holddd_fit", "model"), ("blend_holddd_fit", "blend_dds_fit")]
NEW_MU_PAIRS_B = [(m, "model") for m in NEW_MU_B] + [("blend_dds_nz_fit", "blend_dds_fit"), ("blend_dds_nz_fit", "blend_holddd_nz_fit"),
                                                      ("blend_dds_nz16", "blend_holddd_nz16")]
MU_PAIRS25 = list(t20.MU_PAIRS20) + NEW_MU_PAIRS + NEW_MU_PAIRS_B
PAD_G = {"ar_pad_g90": 0.90, "ar_pad_g99": 0.99, "ar_pad_g100": 1.00}      # the fraction of the history energy that the kept angle-delay taps hold
FQ_LABELS = {"ar_dds_fq10": "q10", "ar_dds_fq25": "q25", "ar_dds_fq50": "q50"}
SGCS_METHODS = ["hold", "ar_sel", "ar_dds", "model", "blend_fit", "blend_dds_fit", "blend_hold_fit"]
NEW_WEIGHTS = ["fit_hold", "w16_hold", "fit_holddd", "fit_nz", "w16_nz", "fit_dds_nz", "w16_dds_nz", "fit_holddd_nz", "w16_holddd_nz", "fit_ar_hold", "fit_dds_holddd",
               "fit_ext"]
SELFTEST_REL = 1e-8                    # blend with forced weights / gain 1 against the model and the predictor (relative, per sample and step)
VP_EXACT_REL = 1e-8                    # G17: ar_vp on noise-free exponentials, relative error of the forecast
PAD_EXACT_REL = 1e-8                   # G20: ar_pad_g100 on noise-free taps of at most N exponentials, relative error of the forecast
SGCS_TOL = 1e-12                       # G21: SGCS of the clean channel with itself = 1; invariance to a complex scalar per subcarrier
G19_ABS = 0.0                          # G19: methods that coincide with a Task 20 method have exactly the same per-sample errors (absolute difference)
G14_LIMIT_DB = 0.01                    # every Task 20 method reproduces the imported Task 20 NMSE (step 1 and overall) within this
G14_PERFECT_ABS = 1e-5                 # rate with perfect CSI against the (6-decimal) Task 20 csv
G15_REL = 1e-12                        # second pass against first pass (relative; the two passes run the same statements on the same input, so 0 is expected)
T20_METHODS = list(t20.NMSE_METHODS20)
T20_MU_METHODS = list(t20.MU_METHODS20)

log_default = t20.log_default
db = t20.db


# ============================================================================================ A. the new predictors
def vp_fit(x):
    """Vector Prony coefficients of a history x complex [b, S, L] (S series): the last sample of every series is the target (S equations), the L - 1 earlier samples are
    the regressors, one coefficient vector w [b, L - 1] shared by all series, w = pinv(A) y, no ridge. x[L-1] ~ sum_k w[k] x[k] (the convention of ar_roll with p = L - 1)."""
    b, s, L = x.shape
    A = x[:, :, :L - 1]
    y = x[:, :, L - 1]
    return np.einsum("bpn,bn->bp", np.linalg.pinv(A), y)


def vp_predict(x, horizon):
    """ar_vp: complex [b, S, horizon]; rolled forward with the roll of baselines_wifo.predict_ar_joint."""
    return t20.ar_roll(x, vp_fit(x), horizon)


def gain_fit(com, n_fit):
    """One real gain per future step, least squares against the noisy future on the first n_fit samples: g = sum Re(conj(W) y) / sum |W|^2 (sums over samples; the
    means over antennas and subcarriers of stats_common have the same weight for every sample). No clipping. A step where the model is zero everywhere gets 1."""
    num = com["Wy_noisy"][:n_fit].real.sum(axis=0)
    den = com["WW"][:n_fit].sum(axis=0)
    ok = den > 0
    return np.where(ok, num / np.where(ok, den, 1.0), 1.0)


def gain_err(com, g):
    """Per-sample error [n, fut] of g W against the clean future, from the sums of products (g real, [fut])."""
    g = np.asarray(g, dtype=np.float64)[None, :]
    return g ** 2 * com["WW"] - 2.0 * g * com["Wy_clean"].real + com["yy_clean"]


def new_stats(n, fut):
    return {"AA": np.empty((n, fut)), "AW": np.empty((n, fut), np.complex128), "Ay_noisy": np.empty((n, fut), np.complex128), "Ay_clean": np.empty((n, fut), np.complex128)}


def new_com(n, fut):
    return {"WW": np.empty((n, fut)), "Wy_noisy": np.empty((n, fut), np.complex128), "Wy_clean": np.empty((n, fut), np.complex128),
            "yy_noisy": np.empty((n, fut)), "yy_clean": np.empty((n, fut))}


# ---- revision 25b: the PAD predictor (Yin et al. 2020, Algorithm 2) ----------------------------------------------------------------------------------------------------
def to_angle_delay(z):
    """Unitary transform of complex [b, t, A, K] (history or forecast, antenna axis 2 as stored, subcarrier axis 3): DFT over the antenna axis and inverse DFT over the
    subcarrier axis (the delay axis of task17_core.to_delay), both with norm='ortho'."""
    return np.fft.fft(np.fft.ifft(z, axis=3, norm="ortho"), axis=2, norm="ortho")


def from_angle_delay(zad):
    """The inverse of to_angle_delay."""
    return np.fft.fft(np.fft.ifft(zad, axis=2, norm="ortho"), axis=3, norm="ortho")


def pad_forecast(x, horizon):
    """The Prony step of PAD for every tap series x complex [b, S, L] (L even, N = L / 2): the square N-by-N Prony system of the tap's own samples, x[N + t] = sum_k c[k]
    x[t + k] for t = 0..N-1, solved with the pseudo-inverse (no ridge), then rolled forward (x[L + h] = sum_k c[k] x[L - N + h + k]). Returns complex [b, S, horizon]."""
    b, s, L = x.shape
    if L % 2:
        raise ValueError("PAD needs an even history length, got %d" % L)
    N = L // 2
    idx = np.arange(N)[:, None] + np.arange(N)[None, :]                         # [N, N]: row t, column k -> t + k
    M = x[:, :, idx]                                                             # [b, S, N, N]
    y = x[:, :, N:2 * N]                                                         # [b, S, N]
    c = np.einsum("bsnm,bsm->bsn", np.linalg.pinv(M), y)                         # [b, S, N]
    buf = x[:, :, -N:].copy()
    out = np.empty((b, s, horizon), dtype=complex)
    for h in range(horizon):
        nxt = np.einsum("bsn,bsn->bs", buf, c)
        out[:, :, h] = nxt
        buf = np.concatenate([buf[:, :, 1:], nxt[:, :, None]], axis=2)
    return out


def pad_mask(x, g):
    """bool [b, S]: the strongest taps (energy = sum over the history of |x|^2) that together hold at least the fraction g of the history energy of the sample: the
    smallest number of taps (at least one) whose sorted energies sum to g of the total; ties in energy are ordered by tap index. g >= 1 keeps every tap."""
    b, s, _ = x.shape
    if g >= 1.0:
        return np.ones((b, s), dtype=bool)
    e = x.real ** 2 + x.imag ** 2
    e = e.sum(axis=2)
    order = np.argsort(-e, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(e, order, axis=1), axis=1)
    k = np.minimum((cum < g * cum[:, -1:]).sum(axis=1) + 1, s)                  # the number of taps kept per sample
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(s)[None, :], (b, s)), axis=1)
    return rank < k[:, None]


def pad_predict(hist, fut):
    """The PAD forecasts of a noisy history hist [b, 2, L, A, K]: angle-delay transform, Prony forecast of every tap, the taps kept by pad_mask for each g of PAD_G (the
    others zero), inverse transform. Returns ({name: float64 [b, 2, fut, A, K]}, {name: fraction of taps kept per sample [b]})."""
    z = t17.hist_complex(hist)                                                   # [b, L, A, K]
    b, L, A, K = z.shape
    x = to_angle_delay(z).transpose(0, 2, 3, 1).reshape(b, A * K, L)
    f = pad_forecast(x, fut)                                                     # [b, S, fut]
    outs, kept = {}, {}
    for name, g in PAD_G.items():
        m = pad_mask(x, g)
        zf = from_angle_delay((f * m[:, :, None]).reshape(b, A, K, fut).transpose(0, 3, 1, 2))
        outs[name] = np.stack([zf.real, zf.imag], axis=1)
        kept[name] = m.mean(axis=1)
    return outs, kept


# ---- revision 25b: SGCS --------------------------------------------------------------------------------------------------------------------------------------------
def sgcs(pred, truth, chunk=128):
    """Squared generalised cosine similarity of the prediction with the truth, both float [m, 2, fut, A, K]: per sample, step and subcarrier |h_pred^H h|^2 /
    (|h_pred|^2 |h|^2) over the antenna axis, averaged over the subcarriers. A subcarrier where either vector is zero counts 0. Returns float64 [m, fut]."""
    out = np.empty((pred.shape[0], pred.shape[2]))
    for a in range(0, pred.shape[0], chunk):
        p, h = t17.to_complex(pred[a:a + chunk]), t17.to_complex(truth[a:a + chunk])           # [c, fut, A, K]
        num = np.abs((np.conj(p) * h).sum(axis=2)) ** 2                                         # [c, fut, K]
        den = ((p.real ** 2 + p.imag ** 2).sum(axis=2)) * ((h.real ** 2 + h.imag ** 2).sum(axis=2))
        ok = den > 0
        out[a:a + chunk] = np.where(ok, num / np.where(ok, den, 1.0), 0.0).mean(axis=2)
    return out


def g20_selftest(seed=26):
    """G20, no data. (a) ar_pad_g100 is exact on noise-free angle-delay taps that are sums of at most N = L / 2 complex exponentials (distinct poles near the unit circle, a
    random number 1..N of them per tap), for 8 and 12 history samples, through the whole path (unitary transform of the antenna and subcarrier axes, Prony per tap, inverse
    transform): relative error (Frobenius norm of the error over the norm of the truth; the tap amplitudes are 0.5..2, because with Gaussian amplitudes a tap whose
    energy is at the level of the 1e-15 round-off of the transform pair has a rank-deficient Hankel matrix below the pseudo-inverse's own tolerance and its forecast is not defined); (b) the transform pair is a unitary round trip; (c) pad_mask keeps at least the fraction g
    of the energy, is minimal (dropping the weakest kept tap goes below g) and keeps every tap for g = 1; (d) the forecasts of g90 and g99 are the g100 forecast with the
    other taps zero; (e) the tap Prony solve equals a direct solve of the N-by-N system on one tap."""
    rng = np.random.default_rng(seed)
    out = {"pad_exact_rel_L8": 0.0, "pad_exact_rel_L12": 0.0, "roundtrip": 0.0, "mask_ok": True, "kept_all_g100": True, "masked_equal": 0.0, "direct_solve_rel": 0.0, "cases": 0}
    for L, fut in ((8, 8), (12, 12)):
        N = L // 2
        b, A, K = 3, 4, 16
        m_tap = rng.integers(1, N + 1, size=(b, A, K))                          # number of exponentials of every tap, 1..N
        ang = 2.0 * np.pi * (np.arange(N) + 0.5) / N + rng.uniform(-0.05, 0.05, size=(b, A, K, N))
        rad = rng.uniform(0.99, 1.01, size=(b, A, K, N))
        poles = rad * np.exp(1j * ang)                                           # [b, A, K, N] well separated
        coef = rng.uniform(0.5, 2.0, size=(b, A, K, N)) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(b, A, K, N)))      # amplitudes 0.5..2: a tap at the 1e-15
        coef = coef * (np.arange(N)[None, None, None, :] < m_tap[..., None])     # level of the transform round-off is not a test of the predictor; fewer than N exponentials
        t = np.arange(L + fut)
        full_ad = np.einsum("bakm,bakmt->btak", coef, poles[..., None] ** t[None, None, None, None, :])      # [b, L + fut, A, K] in the angle-delay domain
        full = from_angle_delay(full_ad)                                          # [b, L + fut, A, K] on antennas and subcarriers
        out["roundtrip"] = max(out["roundtrip"], float(np.abs(to_angle_delay(full) - full_ad).max() / np.abs(full_ad).max()))
        hist = np.stack([full[:, :L].real, full[:, :L].imag], axis=1)
        truth = np.stack([full[:, L:].real, full[:, L:].imag], axis=1)
        outs, kept = pad_predict(hist, fut)
        rel = float(np.linalg.norm(outs["ar_pad_g100"] - truth) / np.linalg.norm(truth))
        out["pad_exact_rel_L%d" % L] = rel
        out["kept_all_g100"] = out["kept_all_g100"] and bool(np.all(kept["ar_pad_g100"] == 1.0))
        # (d) g < 1 forecasts are the g100 forecast with the other taps zero
        x = to_angle_delay(t17.hist_complex(hist)).transpose(0, 2, 3, 1).reshape(b, A * K, L)
        f = pad_forecast(x, fut)
        for name, g in PAD_G.items():
            m = pad_mask(x, g)
            zf = from_angle_delay((f * m[:, :, None]).reshape(b, A, K, fut).transpose(0, 3, 1, 2))
            ref = np.stack([zf.real, zf.imag], axis=1)
            out["masked_equal"] = max(out["masked_equal"], float(np.abs(ref - outs[name]).max()))
            # (c) energy fraction and minimality
            e = (x.real ** 2 + x.imag ** 2).sum(axis=2)
            for r in range(b):
                kept_e = e[r][m[r]]
                out["mask_ok"] = out["mask_ok"] and bool(kept_e.sum() >= g * e[r].sum() * (1.0 - 1e-12))
                if g < 1.0:
                    out["mask_ok"] = out["mask_ok"] and bool(kept_e.sum() - kept_e.min() < g * e[r].sum() * (1.0 + 1e-12)) and bool(m[r].sum() < A * K)
        # (e) one tap, direct solve
        xs = x[0, 5]                                                              # [L]
        Mh = np.array([[xs[t_ + k] for k in range(N)] for t_ in range(N)])
        cd = np.linalg.pinv(Mh) @ xs[N:2 * N]
        buf = list(xs[-N:])
        direct = []
        for _h in range(fut):
            nxt = sum(cd[k] * buf[k] for k in range(N))
            direct.append(nxt)
            buf = buf[1:] + [nxt]
        out["direct_solve_rel"] = max(out["direct_solve_rel"], float(np.abs(np.array(direct) - f[0, 5]).max() / np.abs(f[0, 5]).max()))
        out["cases"] += 1
    out["ok"] = bool(out["pad_exact_rel_L8"] <= PAD_EXACT_REL and out["pad_exact_rel_L12"] <= PAD_EXACT_REL and out["roundtrip"] <= 1e-12 and out["mask_ok"]
                     and out["kept_all_g100"] and out["masked_equal"] <= 1e-12 and out["direct_solve_rel"] <= 1e-12)
    return out


def g21_selftest(seed=27):
    """G21, no data. SGCS of the clean channel with itself is 1; SGCS does not change when the prediction is multiplied by a different nonzero complex scalar on each
    subcarrier (the same for all samples and steps, and a different one for every sample, step and subcarrier); SGCS lies in [0, 1]; orthogonal antenna vectors give 0;
    a zero prediction gives 0; the function equals a plain loop on a small case."""
    rng = np.random.default_rng(seed)
    out = {"self_minus_1": 0.0, "scalar_per_subcarrier": 0.0, "scalar_per_entry": 0.0, "in_unit_interval": True, "orthogonal_zero": 0.0, "zero_prediction": 0.0, "loop_diff": 0.0,
           "cases": 0}
    for m, fut, A, K in ((7, 8, 8, 32), (5, 4, 4, 16)):
        h = rng.standard_normal((m, 2, fut, A, K))
        p = rng.standard_normal((m, 2, fut, A, K))
        s = sgcs(p, h)
        out["self_minus_1"] = max(out["self_minus_1"], float(np.abs(sgcs(h, h) - 1.0).max()))
        out["in_unit_interval"] = out["in_unit_interval"] and bool((s >= 0.0).all() and (s <= 1.0 + 1e-12).all())
        pc = t17.to_complex(p)
        c = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) * 3.0
        pc1 = pc * c[None, None, None, :]
        out["scalar_per_subcarrier"] = max(out["scalar_per_subcarrier"], float(np.abs(sgcs(np.stack([pc1.real, pc1.imag], axis=1), h) - s).max()))
        c2 = (rng.standard_normal((m, fut, 1, K)) + 1j * rng.standard_normal((m, fut, 1, K))) * 0.7
        pc2 = pc * c2
        out["scalar_per_entry"] = max(out["scalar_per_entry"], float(np.abs(sgcs(np.stack([pc2.real, pc2.imag], axis=1), h) - s).max()))
        out["zero_prediction"] = max(out["zero_prediction"], float(np.abs(sgcs(np.zeros_like(p), h)).max()))
        hc = t17.to_complex(h)
        loop = np.empty((m, fut))
        for a in range(m):
            for f_ in range(fut):
                v = []
                for k in range(K):
                    pp, hh = pc[a, f_, :, k], hc[a, f_, :, k]
                    v.append(abs(np.vdot(pp, hh)) ** 2 / (np.vdot(pp, pp).real * np.vdot(hh, hh).real))
                loop[a, f_] = np.mean(v)
        out["loop_diff"] = max(out["loop_diff"], float(np.abs(loop - s).max()))
        out["cases"] += 1
    ph = np.zeros((1, 2, 1, 2, 3))
    hh_ = np.zeros((1, 2, 1, 2, 3))
    ph[0, 0, 0, 0, :] = 1.0                                                      # prediction on antenna 0, truth on antenna 1: orthogonal
    hh_[0, 0, 0, 1, :] = 2.5
    out["orthogonal_zero"] = float(np.abs(sgcs(ph, hh_)).max())
    out["ok"] = bool(out["self_minus_1"] <= SGCS_TOL and out["scalar_per_subcarrier"] <= SGCS_TOL and out["scalar_per_entry"] <= SGCS_TOL and out["in_unit_interval"]
                     and out["orthogonal_zero"] <= SGCS_TOL and out["zero_prediction"] == 0.0 and out["loop_diff"] <= 1e-12)
    return out


def gram_diagonal(x, p):
    """The diagonal of the Gram matrix of the joint AR fit (task20_core.ar_fit / baselines_wifo.predict_ar_joint, before the ridge is added) for x complex [b, S, L] and
    order p: the sum, over all S * (L - p) equations (every series, every window), of |regressor|^2, per sample: float64 [b, p]."""
    b, s, L = x.shape
    idx = np.arange(p)[None, :] + np.arange(L - p)[:, None]
    A = x[:, :, idx].reshape(b, s * (L - p), p)
    return np.einsum("bnp,bnp->bp", A.conj(), A).real


# ============================================================================================ B. self-tests that need no data (G17) and the cell self-test (G16)
def g17_selftest(seed=25):
    """(a) ar_vp is exact on noise-free exponentials (several poles inside, on and outside the unit circle, vector coefficients of full column rank), for 8 and 12
    history samples; (b) on random full-rank data the pseudo-inverse solution equals the ridge-free normal-equation solution of task20_core.ar_fit with p = L - 1;
    (c) the extended order grids contain the standard grids, are increasing and use orders below the history length; (d) the blend weight 0, the weight 1 and the gain 1
    reproduce the model, the predictor and the model on random predictions; the fitted gain solves its normal equation and does not lose to its neighbours."""
    rng = np.random.default_rng(seed)
    out = {"vp_exact_rel_L8": 0.0, "vp_exact_rel_L12": 0.0, "vp_vs_normal_equations": 0.0, "grids_ok": True, "w0": 0.0, "w1": 0.0, "gain1": 0.0, "gain_normal_eq": 0.0,
           "gain_neighbours_ok": True, "cases": 0}
    for L, M, fut in ((8, 3, 5), (12, 4, 7)):
        b, S = 6, 40
        ang = np.linspace(0.3, 2.9, M) + rng.uniform(-0.05, 0.05, M)
        rad = np.array([1.0, 0.97, 1.02, 1.0][:M])
        z = rad * np.exp(1j * ang)                                              # [M] distinct poles, well separated
        C = rng.standard_normal((b, S, M)) + 1j * rng.standard_normal((b, S, M))
        t = np.arange(L + fut)
        full = np.einsum("bsm,tm->bst", C, z[None, :] ** t[:, None])             # [b, S, L + fut] exact exponentials
        pred = vp_predict(full[:, :, :L], fut)
        rel = float(np.abs(pred - full[:, :, L:]).max() / np.abs(full[:, :, L:]).max())
        out["vp_exact_rel_L%d" % L] = rel
        x = rng.standard_normal((b, S, L)) + 1j * rng.standard_normal((b, S, L))
        w_vp = vp_fit(x)
        w_ne = t20.ar_fit(x, L - 1, ridge=0.0)
        out["vp_vs_normal_equations"] = max(out["vp_vs_normal_equations"], float(np.abs(w_vp - w_ne).max() / np.abs(w_ne).max()))
        grid, ext = tuple(bw.AR_ORDERS[L]), AR_EXT_ORDERS[L]
        out["grids_ok"] = out["grids_ok"] and set(grid) <= set(ext) and list(ext) == sorted(set(ext)) and max(ext) <= L - 1
        out["cases"] += 1
    # blends and gain on random predictions (the functions run_cell25 uses)
    for fut, A, K in ((8, 4, 64), (4, 8, 16)):
        n = 50
        mk = lambda: rng.standard_normal((n, 2, fut, A, K))
        cf, nf, pm, pa = mk(), mk(), mk(), mk()
        com = t15.stats_common(pm, cf, nf)
        st = t15.merge_stats(com, t15.stats_ar(pa, pm, cf, nf))
        e_model, e_pred = bw.score(pm, cf, nf)[1], bw.score(pa, cf, nf)[1]
        out["w0"] = max(out["w0"], float(np.max(np.abs(t15.blend_err(st, "clean", np.zeros(fut)) / e_model - 1.0))))
        out["w1"] = max(out["w1"], float(np.max(np.abs(t15.blend_err(st, "clean", np.ones(fut)) / e_pred - 1.0))))
        out["gain1"] = max(out["gain1"], float(np.max(np.abs(gain_err(com, np.ones(fut)) / e_model - 1.0))))
        g = gain_fit(com, 30)
        out["gain_normal_eq"] = max(out["gain_normal_eq"], float(np.max(np.abs((g[None, :] * com["WW"][:30] - com["Wy_noisy"][:30].real).sum(axis=0)) / com["WW"][:30].sum(axis=0))))
        def noisy_err(gg):
            gg = np.asarray(gg)[None, :]
            return (gg ** 2 * com["WW"][:30] - 2.0 * gg * com["Wy_noisy"][:30].real + com["yy_noisy"][:30]).sum(axis=0)
        for d in (-1e-3, 1e-3):
            out["gain_neighbours_ok"] = out["gain_neighbours_ok"] and bool(np.all(noisy_err(g + d) >= noisy_err(g) - 1e-12))
        out["cases"] += 1
    out["ok"] = bool(out["vp_exact_rel_L8"] <= VP_EXACT_REL and out["vp_exact_rel_L12"] <= VP_EXACT_REL and out["vp_vs_normal_equations"] <= 1e-8 and out["grids_ok"]
                     and out["w0"] <= SELFTEST_REL and out["w1"] <= SELFTEST_REL and out["gain1"] <= SELFTEST_REL and out["gain_normal_eq"] <= 1e-9 and out["gain_neighbours_ok"])
    return out


# ============================================================================================ C. one cell
def _score(pred, cf, nf):
    return bw.score(pred, cf, nf)


def _concat(parts):
    return np.concatenate(parts, axis=0)


def pick_ar_order(ovn, grid, n_use):
    """The order of ar_sel_nz / ar_sel_nz16: the lowest mean over the first n_use samples of the per-sample noisy overall ratio; ties: the smaller order (as Task 20)."""
    sc = {p: float(ovn[p][:n_use].mean()) for p in grid}
    return min(grid, key=lambda p: sc[p]), sc


def pick_dds(ovn, grid, n_use):
    """The (q label, order) of ar_dds_nz / ar_dds_nz16: joint choice, lowest score; on ties the larger q, then the smaller order (as Task 20)."""
    keys = [(lab, p) for lab in QLAB for p in grid]
    sc = {c: float(ovn[c][:n_use].mean()) for c in keys}
    _score_, _negq, p_f, lab_f = min((sc[(lab, p)], -q, p, lab) for q, lab in zip(QS, QLAB) for p in grid)
    return lab_f, p_f, sc


def run_cell25(stream, n, T, A, K, L, model_fn, n_sel, ms, snr_db, log=log_default, tag="", keep_model=False):
    """One cell: the Task 20 computation (task20_core.run_cell20 on stream(), keeping the model predictions) and the second pass for the new methods. `stream` is a
    function that returns a new noisy stream of the cell each time it is called (task15b_core.noisy_stream over the same data, seed and block size). Returns
    (arrays, meta, extra) with the arrays and meta of run_cell20 plus the new ones; extra holds pw and, with keep_model, pm_all."""
    t_start = time.time()
    fut = T - L
    n_test = n - n_sel
    arrays, meta, extra = t20.run_cell20(stream(), n, T, A, K, L, model_fn, n_sel, ms, snr_db, log=log, tag=tag, keep_model=True)
    t_pass1 = time.time() - t_start
    pm_all, pw1 = extra["pm_all"], extra["pw"]
    grid = tuple(meta["grid"])
    grid_ext = tuple(AR_EXT_ORDERS[L])
    half = L // 2                                                 # the fixed order of ar_fix and of the fq versions: history / 2 (4 for 8 samples, 6 for 12)
    if half not in grid or half not in grid_ext:
        raise RuntimeError("STOP: order %d (history / 2) is not in the order grid %s" % (half, grid))
    dd_keys = [(lab, p) for lab in QLAB for p in grid]
    lab_q = meta["selected_q_label_dds"]                          # hold_dd at the q that ar_dds chose in this cell
    q_hd = QS[QLAB.index(lab_q)]
    lab_dd = meta["selected_q_label"]                             # the q of the hold_dd method of Task 20 (that ar_dd chose), for the identity check
    p_ar, p_dds = int(meta["selected_p"]), int(meta["selected_p_dds"])
    n16 = meta["n16"]
    users_list = meta["mu_users"]

    err_model, err_hold, pw = np.empty((n, fut)), np.empty((n, fut)), np.empty((n, fut))
    err_hd = {lab: np.empty((n, fut)) for lab in QLAB}
    err_ext = {p: np.empty((n, fut)) for p in grid_ext}
    err_vp = np.empty((n, fut))
    com = new_com(n, fut)
    ar_hold = new_stats(n, fut)
    st_hd = {lab: new_stats(n, fut) for lab in QLAB}              # hold_dd at every q against the model (the one of lab_q is the ar_hd of Task 25)
    com_hold, com_hdw = new_com(n, fut), new_com(n, fut)          # hold, and hold_dd at lab_q, as the second predictor of a blend (revision 25b)
    ar_ah, ar_dh = new_stats(n, fut), new_stats(n, fut)           # ar_sel against hold, ar_dds against hold_dd (lab_q)
    st_ar = {p: new_stats(n, fut) for p in grid_ext}              # ar candidates against the model
    st_dds = {c: new_stats(n, fut) for c in dd_keys}              # ar_dds candidates against the model
    err_dds = {c: np.empty((n, fut)) for c in dd_keys}
    ovn_ar = {p: np.empty(n) for p in grid}                       # per-sample noisy overall ratio of every candidate: the selection score without clean data
    ovn_dds = {c: np.empty(n) for c in dd_keys}
    err_pad = {name: np.full((n, fut), np.nan) for name in PAD_G}  # test half only
    pad_kept = {name: [] for name in PAD_G}
    gram_mean = {p: np.empty(n) for p in grid}
    gram_min = {p: np.empty(n) for p in grid}
    keep = {"cfut": [], "last": [], "pmod": [], "hd": {lab: [] for lab in QLAB}, "ar": {p: [] for p in grid}, "dds": {c: [] for c in dd_keys}}
    tm = {"hold": 0.0, "hold_dd": 0.0, "ar_ext": 0.0, "ar_vp": 0.0, "stats": 0.0, "score": 0.0, "dds": 0.0, "dds_stats": 0.0, "pad": 0.0, "pad_score": 0.0, "gram": 0.0}
    nonfinite_vp = 0
    nonfinite_pad = 0
    seen = 0
    for i, clean, noisy, noise in stream():
        b = clean.shape[0]
        j = i + b
        if j > n or noisy.shape[2:] != (T, A, K):
            raise RuntimeError("STOP: block %d..%d does not fit the cell (n %d, shape %s)" % (i, j, n, noisy.shape))
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        hist = noisy[:, :, :L]
        lo = max(n_sel - i, 0)
        test_part = j > n_sel
        pm = pm_all[i:j]
        pm64 = pm.astype(np.float64)
        t0 = time.time()
        _, err_model[i:j], _, pw[i:j] = _score(pm64, cf, nf)
        for f_, v in t15.stats_common(pm64, cf, nf).items():
            com[f_][i:j] = v
        tm["stats"] += time.time() - t0
        if test_part:
            keep["cfut"].append(cf[lo:].copy())
            keep["last"].append(noisy[lo:, :, L - 1].copy())
            keep["pmod"].append(pm[lo:].copy())
        x = bw.to_series(hist)
        t0 = time.time()
        pr_hold = bw.from_series(bw.predict_hold(x, fut), A, K)
        tm["hold"] += time.time() - t0
        t0 = time.time()
        err_hold[i:j] = _score(pr_hold, cf, nf)[1]
        for f_, v in t15.stats_ar(pr_hold, pm64, cf, nf).items():
            ar_hold[f_][i:j] = v
        for f_, v in t15.stats_common(pr_hold, cf, nf).items():
            com_hold[f_][i:j] = v
        tm["stats"] += time.time() - t0
        # hold_dd at every q (the q of ar_dd for the identity check, the q of ar_dds for the blend, every q for the blends of ar_dds_nz and ar_dds_nz16)
        t0 = time.time()
        Z = t17.to_delay(t17.hist_complex(hist))
        P = t17.tap_power(Z)
        tm["hold_dd"] += time.time() - t0
        gest, pr_hd = {}, {}
        for q, lab in zip(QS, QLAB):
            t0 = time.time()
            s2 = t17.noise_estimate(P, q)
            g_est = t17.dd_gain(P, s2)
            pr = t17.dd_hold(Z * g_est[:, None, None, :], fut)
            gest[lab], pr_hd[lab] = g_est, pr
            tm["hold_dd"] += time.time() - t0
            t0 = time.time()
            err_hd[lab][i:j] = _score(pr, cf, nf)[1]
            for f_, v in t15.stats_ar(pr, pm64, cf, nf).items():
                st_hd[lab][f_][i:j] = v
            if test_part:
                keep["hd"][lab].append(pr[lo:].astype(np.float32))
            tm["stats"] += time.time() - t0
        t0 = time.time()
        for f_, v in t15.stats_common(pr_hd[lab_q], cf, nf).items():
            com_hdw[f_][i:j] = v
        tm["stats"] += time.time() - t0
        # ar_dds on every (q, order) candidate: the statements of task20_core.run_cell20 (fit, roots, projection, roll, back-transformation)
        for lab in QLAB:
            ser = t17.dd_series(Z, gest[lab])
            for p in grid:
                t0 = time.time()
                w_ = t20.ar_fit(ser, p)
                rts = t20.companion_roots(w_)
                mod = np.abs(rts).max(axis=1)
                ch = mod > 1.0
                w_s, _rn, _cn = t20.rebuild_w(w_, rts, ch, "project")
                pr_s = t20.dd_back(t20.ar_roll(ser, w_s, fut), fut, A, K)
                tm["dds"] += time.time() - t0
                t0 = time.time()
                e_n, e_c, p_n, _p_c = _score(pr_s, cf, nf)
                err_dds[(lab, p)][i:j] = e_c
                ovn_dds[(lab, p)][i:j] = t15.overall_ratio(e_n, p_n)
                for f_, v in t15.stats_ar(pr_s, pm64, cf, nf).items():
                    st_dds[(lab, p)][f_][i:j] = v
                if lab == lab_q and p == p_dds:
                    for f_, v in t15.stats_ar(pr_s, pr_hd[lab_q], cf, nf).items():
                        ar_dh[f_][i:j] = v
                if test_part:
                    keep["dds"][(lab, p)].append(pr_s[lo:].astype(np.float32))
                tm["dds_stats"] += time.time() - t0
        for p in grid_ext:
            t0 = time.time()
            pr = bw.from_series(bw.predict_ar_joint(x, fut, p), A, K)
            tm["ar_ext"] += time.time() - t0
            t0 = time.time()
            e_n, e_c, p_n, _p_c = _score(pr, cf, nf)
            err_ext[p][i:j] = e_c
            tm["score"] += time.time() - t0
            t0 = time.time()
            if p in grid:
                ovn_ar[p][i:j] = t15.overall_ratio(e_n, p_n)
                if test_part:
                    keep["ar"][p].append(pr[lo:].astype(np.float32))
            for f_, v in t15.stats_ar(pr, pm64, cf, nf).items():
                st_ar[p][f_][i:j] = v
            if p == p_ar:
                for f_, v in t15.stats_ar(pr, pr_hold, cf, nf).items():
                    ar_ah[f_][i:j] = v
            tm["stats"] += time.time() - t0
        t0 = time.time()
        pr = bw.from_series(vp_predict(x, fut), A, K)
        tm["ar_vp"] += time.time() - t0
        nonfinite_vp += int((~np.isfinite(pr).all(axis=(1, 2, 3, 4))).sum())
        t0 = time.time()
        err_vp[i:j] = _score(pr, cf, nf)[1]
        tm["score"] += time.time() - t0
        # PAD (test half only)
        if test_part:
            t0 = time.time()
            outs, kept = pad_predict(hist[lo:], fut)
            tm["pad"] += time.time() - t0
            t0 = time.time()
            for name in PAD_G:
                err_pad[name][i + lo:j] = _score(outs[name], cf[lo:], nf[lo:])[1]
                pad_kept[name].append(kept[name])
                nonfinite_pad += int((~np.isfinite(outs[name]).all(axis=(1, 2, 3, 4))).sum()) if name == "ar_pad_g100" else 0
            tm["pad_score"] += time.time() - t0
            del outs
        # the diagonal of the Gram matrix of the joint AR fit on the noisy history (before the ridge), for the ridge fact
        t0 = time.time()
        for p in grid:
            d = gram_diagonal(x, p)
            gram_mean[p][i:j], gram_min[p][i:j] = d.mean(axis=1), d.min(axis=1)
        tm["gram"] += time.time() - t0
        seen += b
        if (i // max(b, 1)) % 20 == 0:
            log("%s: pass 2: %d/%d samples" % (tag, seen, n))
    if seen != n:
        raise RuntimeError("STOP: %d samples came from the second stream, %d expected" % (seen, n))

    # ---- selection of the order of ar_ext (as ar_sel: lowest mean overall error ratio, clean future, selection half; ties: the smaller order)
    ov = lambda e: t15.overall_ratio(e, pw)
    sel_ext = {p: float(ov(err_ext[p])[:n_sel].mean()) for p in grid_ext}
    p_ext = min(grid_ext, key=lambda p: sel_ext[p])
    # ---- selection without clean data (revision 25b): the noisy future of the selection half, on all of it and on its first 16 samples
    p_nz, sc_ar_nz = pick_ar_order(ovn_ar, grid, n_sel)
    p_nz16, sc_ar_nz16 = pick_ar_order(ovn_ar, grid, n16)
    lab_nz, pd_nz, sc_dds_nz = pick_dds(ovn_dds, grid, n_sel)
    lab_nz16, pd_nz16, sc_dds_nz16 = pick_dds(ovn_dds, grid, n16)
    # ---- blends and gains
    st_hold = t15.merge_stats(com, ar_hold)
    st_hdq = t15.merge_stats(com, st_hd[lab_q])
    w = {"fit_hold": t15.fit_weight(st_hold, n_sel), "w16_hold": t15.fit_weight(st_hold, n16), "fit_holddd": t15.fit_weight(st_hdq, n_sel)}
    gains = {"fit": gain_fit(com, n_sel), "w16": gain_fit(com, n16)}
    berr = {"blend_hold_fit": t15.blend_err(st_hold, "clean", w["fit_hold"]), "blend_hold_w16": t15.blend_err(st_hold, "clean", w["w16_hold"]),
            "blend_holddd_fit": t15.blend_err(st_hdq, "clean", w["fit_holddd"]),
            "model_gain_fit": gain_err(com, gains["fit"]), "model_gain_w16": gain_err(com, gains["w16"])}
    me = dict(berr, ar_ext=err_ext[p_ext], ar_vp=err_vp)

    def blend_with(st_c, com_w, n_fit):
        """Weight (per future step, clipped, noisy future, first n_fit samples) of the predictor of stats st_c against the second predictor of com_w, and the per-sample
        error of the blend against the clean future."""
        st = t15.merge_stats(com_w, st_c)
        wv = t15.fit_weight(st, n_fit)
        return wv, t15.blend_err(st, "clean", wv)

    wb, bb = {}, {}                                               # the weights and blend errors of revision 25b
    wb["fit_nz"], bb["blend_nz_fit"] = blend_with(st_ar[p_nz], com, n_sel)
    wb["w16_nz"], bb["blend_nz16"] = blend_with(st_ar[p_nz16], com, n16)
    wb["fit_dds_nz"], bb["blend_dds_nz_fit"] = blend_with(st_dds[(lab_nz, pd_nz)], com, n_sel)
    wb["w16_dds_nz"], bb["blend_dds_nz16"] = blend_with(st_dds[(lab_nz16, pd_nz16)], com, n16)
    wb["fit_holddd_nz"], bb["blend_holddd_nz_fit"] = blend_with(st_hd[lab_nz], com, n_sel)
    wb["w16_holddd_nz"], bb["blend_holddd_nz16"] = blend_with(st_hd[lab_nz16], com, n16)
    wb["fit_ext"], bb["blend_ext_fit"] = blend_with(st_ar[p_ext], com, n_sel)
    wb["fit_ar_hold"], bb["blend_ar_hold_fit"] = blend_with(ar_ah, com_hold, n_sel)
    wb["fit_dds_holddd"], bb["blend_dds_holddd_fit"] = blend_with(ar_dh, com_hdw, n_sel)
    me.update(bb)
    me.update(ar_sel_nz=err_ext[p_nz], ar_sel_nz16=err_ext[p_nz16], ar_dds_nz=err_dds[(lab_nz, pd_nz)], ar_dds_nz16=err_dds[(lab_nz16, pd_nz16)], ar_fix=err_ext[half])
    for m_, lab_ in FQ_LABELS.items():
        me[m_] = err_dds[(lab_, half)]
    me.update(err_pad)
    # ---- G16: the forced weights and the gain 1
    ones, zeros = np.ones(fut), np.zeros(fut)
    selftest = {"w0_hold": float(np.max(np.abs(t15.blend_err(st_hold, "clean", zeros) / err_model - 1.0))),
                "w1_hold": float(np.max(np.abs(t15.blend_err(st_hold, "clean", ones) / err_hold - 1.0))),
                "w0_holddd": float(np.max(np.abs(t15.blend_err(st_hdq, "clean", zeros) / err_model - 1.0))),
                "w1_holddd": float(np.max(np.abs(t15.blend_err(st_hdq, "clean", ones) / err_hd[lab_q] - 1.0))),
                "gain1": float(np.max(np.abs(gain_err(com, ones) / err_model - 1.0)))}
    gnorm = {k: float(np.max(np.abs((g[None, :] * com["WW"][:nn] - com["Wy_noisy"][:nn].real).sum(axis=0)) / com["WW"][:nn].sum(axis=0))) for k, g, nn in
             (("fit", gains["fit"], n_sel), ("w16", gains["w16"], n16))}
    selftest["gain_normal_eq"] = max(gnorm.values())
    # ---- arrays of the new NMSE methods
    new_arrays = {}
    for m in NEW_NMSE + NEW_NMSE_B:
        new_arrays["e1." + m] = me[m][n_sel:, 0]
        new_arrays["eo." + m] = me[m][n_sel:].mean(axis=1)
    for k_, v in w.items():
        new_arrays["w." + k_] = v
    for k_, v in wb.items():
        new_arrays["w." + k_] = v
    new_arrays["w.gain_fit"], new_arrays["w.gain_w16"] = gains["fit"], gains["w16"]
    step_new = {m: [db(float((me[m][n_sel:, k] / pw[n_sel:, k]).mean())) for k in range(fut)] for m in NEW_NMSE + NEW_NMSE_B}
    # ---- G15: the second pass reproduces the first
    ident = {"model_e1": float(np.max(np.abs(err_model[n_sel:, 0] - arrays["e1.model"]) / arrays["e1.model"])),
             "model_eo": float(np.max(np.abs(err_model[n_sel:].mean(axis=1) - arrays["eo.model"]) / arrays["eo.model"])),
             "hold_e1": float(np.max(np.abs(err_hold[n_sel:, 0] - arrays["e1.hold"]) / arrays["e1.hold"])),
             "hold_eo": float(np.max(np.abs(err_hold[n_sel:].mean(axis=1) - arrays["eo.hold"]) / arrays["eo.hold"])),
             "hold_dd_e1": float(np.max(np.abs(err_hd[lab_dd][n_sel:, 0] - arrays["e1.hold_dd"]) / arrays["e1.hold_dd"])),
             "hold_dd_eo": float(np.max(np.abs(err_hd[lab_dd][n_sel:].mean(axis=1) - arrays["eo.hold_dd"]) / arrays["eo.hold_dd"])),
             "ar_sel_e1": float(np.max(np.abs(err_ext[meta["selected_p"]][n_sel:, 0] - arrays["e1.ar_sel"]) / arrays["e1.ar_sel"])),
             "ar_sel_eo": float(np.max(np.abs(err_ext[meta["selected_p"]][n_sel:].mean(axis=1) - arrays["eo.ar_sel"]) / arrays["eo.ar_sel"])),
             "power_step1": float(np.max(np.abs(pw[n_sel:, 0] - arrays["pow1"]) / arrays["pow1"])),
             "power_overall": float(np.max(np.abs(pw[n_sel:].mean(axis=1) - arrays["powo"]) / arrays["powo"])),
             "power_all": float(np.max(np.abs(pw - pw1) / pw1))}
    # ---- G19: the methods of revision 25b that coincide with a Task 20 method have exactly its per-sample errors (step 1 and horizon mean, test half)
    same_ar_nz, same_ar_nz16 = p_nz == p_ar, p_nz16 == p_ar
    same_dds_nz, same_dds_nz16 = (lab_nz, pd_nz) == (meta["selected_q_label_dds"], p_dds), (lab_nz16, pd_nz16) == (meta["selected_q_label_dds"], p_dds)
    g19_items = [("ar_sel_nz", "ar_sel", same_ar_nz), ("ar_sel_nz16", "ar_sel", same_ar_nz16), ("ar_dds_nz", "ar_dds", same_dds_nz), ("ar_dds_nz16", "ar_dds", same_dds_nz16),
                 ("ar_fix", "ar_sel", p_ar == half), ("blend_nz_fit", "blend_fit", same_ar_nz), ("blend_nz16", "blend_w16", same_ar_nz16),
                 ("blend_dds_nz_fit", "blend_dds_fit", same_dds_nz), ("blend_dds_nz16", "blend_dds_w16", same_dds_nz16),
                 ("blend_holddd_nz_fit", "blend_holddd_fit", lab_nz == lab_q)]
    g19_items += [(m_, "ar_dds", meta["selected_q_label_dds"] == lab_ and p_dds == half) for m_, lab_ in FQ_LABELS.items()]
    g19 = {"compared": [], "worst": 0.0, "n_applicable": 0}
    for m_, base, applies in g19_items:
        d1 = np.abs(np.asarray(new_arrays["e1." + m_]) - np.asarray(arrays["e1." + base] if base in T20_METHODS else new_arrays["e1." + base]))
        do = np.abs(np.asarray(new_arrays["eo." + m_]) - np.asarray(arrays["eo." + base] if base in T20_METHODS else new_arrays["eo." + base]))
        g19["compared"].append(dict(method=m_, base=base, applies=bool(applies), max_abs_step1=float(d1.max()), max_abs_overall=float(do.max())))
        if applies:
            g19["n_applicable"] += 1
            g19["worst"] = max(g19["worst"], float(d1.max()), float(do.max()))
    # the weights of the blends that coincide are the weights of Task 20
    wsame = [("fit_nz", "fit_std", same_ar_nz), ("w16_nz", "w16_std", same_ar_nz16), ("fit_dds_nz", "fit_dds", same_dds_nz), ("w16_dds_nz", "w16_dds", same_dds_nz16)]
    g19["weights"] = [dict(kind=a, base=b_, applies=bool(ap), max_abs=float(np.abs(wb[a] - arrays["w." + b_]).max())) for a, b_, ap in wsame]
    for r_ in g19["weights"]:
        if r_["applies"]:
            g19["worst"] = max(g19["worst"], r_["max_abs"])
    # the candidates recomputed here, at the Task 20 choices, are the Task 20 methods (always applicable)
    rec = {"ar_sel": err_ext[p_ar], "ar_dds": err_dds[(meta["selected_q_label_dds"], p_dds)]}
    g19["recomputed"] = [dict(method=k_, max_abs_step1=float(np.abs(v[n_sel:, 0] - arrays["e1." + k_]).max()), max_abs_overall=float(np.abs(v[n_sel:].mean(axis=1) - arrays["eo." + k_]).max()))
                         for k_, v in rec.items()]
    for r_ in g19["recomputed"]:
        g19["worst"] = max(g19["worst"], r_["max_abs_step1"], r_["max_abs_overall"])
    g19["ok"] = bool(g19["worst"] <= G19_ABS)

    # ---- the test-half predictions that the rate and the SGCS need
    t0 = time.time()
    cfut = _concat(keep["cfut"])
    last = _concat(keep["last"])
    pmod = _concat(keep["pmod"])
    need_ar = sorted({p_ar, p_nz, p_nz16})
    need_dds = sorted({(meta["selected_q_label_dds"], p_dds), (lab_nz, pd_nz), (lab_nz16, pd_nz16)})
    need_hd = sorted({lab_q, lab_nz, lab_nz16})
    ar_k = {p: _concat(keep["ar"][p]) for p in need_ar}
    dds_k = {c: _concat(keep["dds"][c]) for c in need_dds}
    hd_k = {lab: _concat(keep["hd"][lab]) for lab in need_hd}
    keep.clear()
    hold_fn = lambda: np.repeat(last[:, :, None], fut, axis=2)
    wall = dict(w, **wb)
    wall["fit_std"], wall["fit_dds"] = arrays["w.fit_std"], arrays["w.fit_dds"]
    wf = {k_: np.asarray(v)[None, None, :, None, None] for k_, v in wall.items()}
    gf = np.asarray(gains["fit"])[None, None, :, None, None]

    def blend(wk, a):
        return wf[wk] * a.astype(np.float64) + (1.0 - wf[wk]) * pmod.astype(np.float64)

    pa_, pdds_ = ar_k[p_ar], dds_k[(meta["selected_q_label_dds"], p_dds)]
    fns = {"blend_hold_fit": lambda: blend("fit_hold", hold_fn()), "blend_holddd_fit": lambda: blend("fit_holddd", hd_k[lab_q]),
           "blend_dds_nz_fit": lambda: blend("fit_dds_nz", dds_k[(lab_nz, pd_nz)]), "blend_dds_nz16": lambda: blend("w16_dds_nz", dds_k[(lab_nz16, pd_nz16)]),
           "blend_holddd_nz_fit": lambda: blend("fit_holddd_nz", hd_k[lab_nz]), "blend_holddd_nz16": lambda: blend("w16_holddd_nz", hd_k[lab_nz16]),
           "blend_hold_w16": lambda: blend("w16_hold", hold_fn()), "model_gain_fit": lambda: gf * pmod.astype(np.float64)}
    mu = t17.mu_cell(cfut, fns, ms, users_list)
    ident["groups_equal"] = True
    ident["perfect_max_diff"] = 0.0
    ident["oracle_loss_max"] = 0.0
    mu_steps = {}
    for U, r in mu.items():
        ident["groups_equal"] = ident["groups_equal"] and bool(np.array_equal(r["idx"], arrays["mu.u%d.groups" % U]))
        ident["oracle_loss_max"] = max(ident["oracle_loss_max"], float(r["oracle_loss_max"]))
        for g in t17.MU_GAMMAS_DB:
            ident["perfect_max_diff"] = max(ident["perfect_max_diff"], float(np.abs(r["perfect"][g] - arrays["mu.u%d.g%d.perfect" % (U, int(g))]).max()))
            for m in NEW_MU + NEW_MU_B:
                new_arrays["mu.u%d.g%d.%s" % (U, int(g), m)] = r["loss"][m][g]
        mu_steps[str(U)] = {m: [float(v) for v in r["loss_step"][m]] for m in NEW_MU + NEW_MU_B}
    del mu
    t_mu = time.time() - t0
    # ---- SGCS against the clean channel (test half): per sample step 1 and horizon mean, per step the mean
    t0 = time.time()
    sg_fns = {"hold": hold_fn, "ar_sel": lambda: pa_, "ar_dds": lambda: pdds_, "model": lambda: pmod, "blend_fit": lambda: blend("fit_std", pa_),
              "blend_dds_fit": lambda: blend("fit_dds", pdds_), "blend_hold_fit": fns["blend_hold_fit"]}
    assert list(sg_fns) == SGCS_METHODS
    for m_, fn_ in sg_fns.items():
        s_ = sgcs(fn_(), cfut)
        new_arrays["sgcs.s1." + m_], new_arrays["sgcs.so." + m_], new_arrays["sgcs.step." + m_] = s_[:, 0], s_.mean(axis=1), s_.mean(axis=0)
    del cfut, last, pmod, ar_k, dds_k, hd_k, pa_, pdds_, fns, sg_fns
    t_sg = time.time() - t0

    arrays.update(new_arrays)
    meta["step_nmse_db"] = dict(meta["step_nmse_db"], **step_new)
    for U, d in mu_steps.items():
        meta["mu_steps"][U]["loss"].update(d)
    gram = {str(p): dict(median_mean_diag=float(np.median(gram_mean[p])), p5_mean_diag=float(np.percentile(gram_mean[p], 5)), p95_mean_diag=float(np.percentile(gram_mean[p], 95)),
                         median_min_diag=float(np.median(gram_min[p])), min_min_diag=float(gram_min[p].min()), n=int(n), ridge=float(bw.RIDGE),
                         median_ridge_over_mean_diag=float(np.median(bw.RIDGE / gram_mean[p])))
            for p in grid}
    choices = {"ar_sel": dict(task20_order=p_ar, nz_order=int(p_nz), nz16_order=int(p_nz16)),
               "ar_dds": dict(task20_q=meta["selected_q_label_dds"], task20_order=p_dds, nz_q=lab_nz, nz_order=int(pd_nz), nz16_q=lab_nz16, nz16_order=int(pd_nz16)),
               "fixed_order": int(half), "holddd_nz_q": lab_nz, "holddd_nz16_q": lab_nz16}
    meta.update(version=VERSION, revision=REVISION, version_core="task20", selected_p_ext=int(p_ext), ext_grid=list(grid_ext), sel_scores_ext={str(p): v for p, v in sel_ext.items()},
                holddd_q_label=lab_q, holddd_q=float(q_hd), selftest25=selftest, gain_normal_eq={k: float(v) for k, v in gnorm.items()}, g15=ident, g19=g19,
                choices25b=choices,
                sel_scores_nz=dict(ar={str(p): v for p, v in sc_ar_nz.items()}, dds={lab: {str(p): sc_dds_nz[(lab, p)] for p in grid} for lab in QLAB}),
                sel_scores_nz16=dict(ar={str(p): v for p, v in sc_ar_nz16.items()}, dds={lab: {str(p): sc_dds_nz16[(lab, p)] for p in grid} for lab in QLAB}),
                gram_diag=gram, sgcs_methods=list(SGCS_METHODS),
                pad=dict(order=int(half), kept_fraction={name: float(np.concatenate(v).mean()) for name, v in pad_kept.items()}, nonfinite_samples=int(nonfinite_pad)),
                vp_nonfinite_samples=int(nonfinite_vp), new_parts_seconds={k: float(v) for k, v in tm.items()}, new_mu_seconds=float(t_mu), new_sgcs_seconds=float(t_sg),
                pass1_seconds=float(t_pass1), new_seconds=float(time.time() - t_start - t_pass1), seconds=float(time.time() - t_start))
    extra = {"pw": pw1}
    if keep_model:
        extra["pm_all"] = pm_all
    return arrays, meta, extra


def replay_task20(blocks, n, T, A, K, L, pm_all, n_sel, ms, snr_db):
    """Gate G14 in TINY mode: task20_core.run_cell20 on the same blocks with the model predictions replayed. Returns (arrays, meta)."""
    state = {"pos": 0}

    def fn(noisy):
        b = noisy.shape[0]
        out = pm_all[state["pos"]:state["pos"] + b]
        state["pos"] += b
        return out

    arrays, meta, _ = t20.run_cell20(blocks, n, T, A, K, L, fn, n_sel, ms, snr_db, log=lambda m: None, tag="replay20", keep_model=False)
    return arrays, meta


# ============================================================================================ D. tables and bootstrap (Task 20 tables with the Task 25 lists)
def nmse_ratios25(arrays):
    """{method: (step-1 ratios [n_test], overall ratios [n_test])} on the test half for every method of NMSE_METHODS25."""
    p1, po = np.asarray(arrays["pow1"], np.float64), np.asarray(arrays["powo"], np.float64)
    return {m: (np.asarray(arrays["e1." + m], np.float64) / p1, np.asarray(arrays["eo." + m], np.float64) / po) for m in NMSE_METHODS25}


def cell_rows25(arrays, meta):
    r = nmse_ratios25(arrays)
    return [(m, db(float(r[m][0].mean())), db(float(r[m][1].mean()))) for m in NMSE_METHODS25]


def nmse_diff_rows25(arrays, meta, cache):
    """As task20_core.nmse_diff_rows20 with the methods and pairs of Task 25 (paired bootstrap over samples and circular block bootstrap of 50, 2,000 resamples,
    seed 1234; verdict from the wider interval)."""
    r = nmse_ratios25(arrays)
    n = r["hold"][0].shape[0]
    if n not in cache:
        cache[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    rows = []
    for si, stat in ((0, "step1"), (1, "overall")):
        dbs = {m: [10.0 * np.log10(r[m][si][idx].mean(axis=1)) for idx in cache[n]] for m in PAIR_METHODS25}      # only the methods that appear in a pair
        for a, b in NMSE_PAIRS25:
            point = db(float(r[a][si].mean())) - db(float(r[b][si].mean()))
            ci = []
            for k in range(2):
                d = dbs[a][k] - dbs[b][k]
                ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
            rows.append((stat, a, b, point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)))
    return rows


def mu_point_rows25(arrays, meta):
    rows = []
    for U in meta["mu_users"]:
        for g in t17.MU_GAMMAS_DB:
            pf = np.asarray(arrays["mu.u%d.g%d.perfect" % (U, int(g))], np.float64)
            for m in MU_METHODS25:
                l = np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64)
                rows.append((U, int(g), m, l.shape[0], float(l[:, 0].mean()), float(l[:, 1].mean()), float(pf[:, 0].mean()), float(pf[:, 1].mean())))
    return rows


def mu_diff_rows25(arrays, meta):
    rows = []
    for U in meta["mu_users"]:
        ng = np.asarray(arrays["mu.u%d.groups" % U]).shape[0]
        idx = t15.boot_indices(ng)
        for g in t17.MU_GAMMAS_DB:
            loss = {m: np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64) for m in MU_METHODS25}
            for si, stat in ((0, "step1"), (1, "avg")):
                boots = {m: loss[m][:, si][idx].mean(axis=1) for m in MU_METHODS25}
                for a, b in MU_PAIRS25:
                    point = float(loss[a][:, si].mean() - loss[b][:, si].mean())
                    d = boots[a] - boots[b]
                    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
                    rows.append((U, int(g), stat, a, b, point, lo, hi, t15.verdict(lo, hi)))
    return rows


def step_rows25(meta):
    return [(m, k + 1, v) for m in NMSE_METHODS25 for k, v in enumerate(meta["step_nmse_db"][m])]


def rate_step_rows25(meta):
    rows = []
    for U in meta["mu_users"]:
        st = meta["mu_steps"][str(U)]
        for m in MU_METHODS25:
            rows += [(U, m, k + 1, v, st["perfect"][k]) for k, v in enumerate(st["loss"][m])]
    return rows


def robust_rows25(arrays):
    r = nmse_ratios25(arrays)
    return [(m, db(float(np.median(r[m][1]))), int((r[m][1] > 1.0).sum()), int(r[m][1].shape[0])) for m in NMSE_METHODS25]


def ext_rows(meta):
    """(order, selection score = mean overall ratio on the selection half, selected, in the standard grid of ar_sel)."""
    std = set(meta["grid"])
    return [(int(p), meta["sel_scores_ext"][str(p)], int(p == meta["selected_p_ext"]), int(p in std)) for p in meta["ext_grid"]]


def gain_rows(arrays):
    """(kind, step, gain) for the gains of model_gain_fit and model_gain_w16."""
    rows = []
    for kind in ("gain_fit", "gain_w16"):
        rows += [(kind, k + 1, float(v)) for k, v in enumerate(np.asarray(arrays["w." + kind], np.float64))]
    return rows


def weight_rows25(arrays):
    """(kind, step, weight on the predictor) for the new blends."""
    rows = []
    for kind in NEW_WEIGHTS:
        rows += [(kind, k + 1, float(v)) for k, v in enumerate(np.asarray(arrays["w." + kind], np.float64))]
    return rows


def choice_rows25(meta):
    """Revision 25b: (method, Task 20 q, Task 20 order, q on noisy data, order on noisy data, q on the first 16 noisy samples, order on the first 16, same as Task 20 on
    noisy data, same on 16) for ar_sel (no q) and ar_dds; the fixed order of ar_fix and the fq versions is history / 2."""
    c = meta["choices25b"]
    a, d = c["ar_sel"], c["ar_dds"]
    return [("ar_sel", "", a["task20_order"], "", a["nz_order"], "", a["nz16_order"], int(a["nz_order"] == a["task20_order"]), int(a["nz16_order"] == a["task20_order"])),
            ("ar_dds", d["task20_q"], d["task20_order"], d["nz_q"], d["nz_order"], d["nz16_q"], d["nz16_order"],
             int((d["nz_q"], d["nz_order"]) == (d["task20_q"], d["task20_order"])), int((d["nz16_q"], d["nz16_order"]) == (d["task20_q"], d["task20_order"])))]


def sgcs_rows25(arrays, meta):
    """Revision 25b: (method, step, mean SGCS over the test half) for the SGCS methods; step 0 is the mean over the steps."""
    rows = []
    for m in SGCS_METHODS:
        st = np.asarray(arrays["sgcs.step." + m], np.float64)
        rows += [(m, k + 1, float(v)) for k, v in enumerate(st)] + [(m, 0, float(st.mean()))]
    return rows


def gram_rows25(meta):
    """Revision 25b: the diagonal of the Gram matrix of the joint AR fit on the noisy history, by order: (order, samples, median over samples of the mean diagonal entry, 5th and
    95th percentile, median of the smallest diagonal entry, smallest over all samples, ridge, median of ridge / mean diagonal entry)."""
    return [(int(p), g["n"], g["median_mean_diag"], g["p5_mean_diag"], g["p95_mean_diag"], g["median_min_diag"], g["min_min_diag"], g["ridge"], g["median_ridge_over_mean_diag"])
            for p, g in sorted(meta["gram_diag"].items(), key=lambda kv: int(kv[0]))]


# ============================================================================================ E. gate G14: the Task 20 values
def g14_values(arrays, meta):
    """The values that gate G14 compares, from one cell: {'methods': {m: [step1, overall]} for the 21 methods of Task 20, 'rate': {'U|gamma|method': [loss step 1, loss
    average]} for the 11 methods of Task 20 and {'U|gamma|perfect': [rate step 1, rate average]}, 'choice': ...}."""
    rows, prow = t20.cell_rows20(arrays, meta), t20.mu_point_rows20(arrays, meta)
    vals = dict(methods={m: [s1, ov] for m, s1, ov in rows}, rate={},
                choice=dict(selected_p_ar_sel=meta["selected_p"], selected_p_ar_dd=meta["selected_p_dd"], selected_q_ar_dd=round(meta["selected_q_dd"], 2),
                            selected_p_ar_ddk=meta["selected_p_ddk"], ar_auto_choice=meta["auto_choice"], selected_p_ar_dds=meta["selected_p_dds"],
                            selected_q_ar_dds=round(meta["selected_q_dds"], 2), selected_p_ar_dds_refl=meta["selected_p_ddr"],
                            selected_q_ar_dds_refl=round(meta["selected_q_ddr"], 2)))
    for U, g, m, ng, l1, la, p1, pa in prow:
        vals["rate"]["%d|%d|%s" % (U, g, m)] = [l1, la]
        vals["rate"]["%d|%d|perfect" % (U, g)] = [p1, pa]
    return vals


def g14_compare(ref, mine, ref_name):
    """Gate G14: every Task 20 method of this cell against the reference values (Task 20 csv in FULL; task20_core.run_cell20 replayed in TINY). NMSE (step 1 and overall)
    within G14_LIMIT_DB; rate loss within the Task 17 / Task 20 tolerance (task17_core.G11_REF_ABS + G11_REF_REL * |value|), perfect-CSI rate within G14_PERFECT_ABS;
    the selected order of ar_sel equal. Returns (ok, detail dict with the lists of every compared value)."""
    nmse_list, rate_list = [], []
    worst_n, where_n = -1.0, ""
    for m in T20_METHODS:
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
            tol = G14_PERFECT_ABS if perfect else t17.G11_REF_ABS + t17.G11_REF_REL * abs(rv[k])
            d = mv[k] - rv[k]
            rate_list.append((key, "step1" if k == 0 else "avg", mv[k], rv[k], d, tol))
            ok_rate = ok_rate and abs(d) <= tol
            if abs(d) / tol > worst_ratio:
                worst_ratio, worst_r, where_r = abs(d) / tol, abs(d), f"{key} {'step1' if k == 0 else 'avg'}"
    worst_n, worst_ratio = max(worst_n, 0.0), max(worst_ratio, 0.0)
    p_equal = int(mine["choice"]["selected_p_ar_sel"]) == int(ref["choice"]["selected_p_ar_sel"])
    other_equal = {k: (mine["choice"][k] == ref["choice"][k]) for k in ref["choice"] if k != "selected_p_ar_sel"}
    ok = worst_n <= G14_LIMIT_DB and ok_rate and p_equal
    return ok, dict(worst_nmse_db=worst_n, where_nmse=where_n, worst_rate=worst_r, where_rate=where_r, worst_rate_over_tolerance=worst_ratio, n_rate_values=len(rate_list),
                    n_nmse_values=len(nmse_list), p_ar_sel_equal=p_equal, other_choices_equal=other_equal, reference=ref_name, nmse=nmse_list, rate=rate_list)

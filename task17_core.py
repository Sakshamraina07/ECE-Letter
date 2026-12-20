"""Task 17: the functions behind kaggle/task17_kaggle.ipynb. Imported by the notebook, by the laptop dry run (kaggle/run_task17_locally.py) and by
task17_summary_tables.py. Nothing here runs a model on import. It sits on top of task15b_core (noise, hold, joint AR, blend, link metrics, bootstrap
helpers), which is not changed.

Two additions to the Task 15b protocol (same noise, seeds, splits, power reference, order grid and selection criterion):

  A  ar_dd: a noise-aware joint AR, per sample, from the same noisy history the other methods get (no clean data, no noise variance given).
       1. Z = unitary inverse DFT of the history along the subcarrier axis.
       2. P[d] = mean of |Z|^2 over the history steps and the antennas, per delay tap d.
       3. noise estimate s2 = the q-quantile over d of P[d], q in QS = (0.10, 0.25, 0.50) (Task 17b; the median was the whole of Task 17).
       4. gain g[d] = max(0, 1 - s2 / P[d]).
       5. the existing joint AR (baselines_wifo.predict_ar_joint: same ridge, pooled over all antenna-tap series) is fitted on g * Z, rolled forward,
          and the result goes back to the subcarriers by the unitary DFT.
     The pair (q, order) is selected jointly on the selection half with the criterion of ar_sel (lowest mean overall ratio over the selection samples;
     a tie goes to the larger q, then to the order rule of ar_sel = the smaller order). Also blend_dd_fit / blend_dd_w16 (ar_dd with the model), ar_auto (per cell,
     whichever of ar_sel / ar_dd has the lower selection-half score) with blend_auto_fit / blend_auto_w16, and the NMSE-only diagnostics ar_ddk
     (ar_dd with s2 = the true noise variance, unchanged) and hold_dd (the last history step after the gain of the chosen q), and ar_dd_q10, ar_dd_q25,
     ar_dd_q50 (NMSE only: ar_dd at each q with the order that is selected for that q).
  B  a multi-user rate on the test half: users per group U = min(4, antennas / 2), regularised zero-forcing from the predicted channels, SINR with
     the true channels, rate = mean over users and subcarriers of log2(1 + SINR); loss = rate with the true channel minus rate with the method.

Conventions as in Task 15b: samples 1..n_sel select (order p, blend weights), the others report; NMSE per sample and step = error / power of the clean
future (both averaged over antennas and subcarriers); overall = mean error over steps / mean power over steps; a set value is the mean over samples of the
per-sample ratios, then 10 log10.
"""
import math
import time

import numpy as np

import baselines_wifo as bw
import task15b_core as t15

VERSION = "task17"
MU_SEED = 20261217                       # shuffle of the test-half sample indices into groups of users
MU_GAMMAS_DB = (0.0, 10.0, 20.0)         # total transmit power gamma, dB; 10 dB is the primary one
MU_PRIMARY_DB = 10.0
MU_MAX_USERS = 4
MU_SENS_USERS = 2
QS = (0.10, 0.25, 0.50)                  # quantiles of P[d] over the delay taps that give the noise estimate s2 (0.50 = the median of Task 17)
QLAB = tuple("q%02d" % int(round(100 * q)) for q in QS)
DD_DIAG = tuple("ar_dd_" + lab for lab in QLAB)          # NMSE-only diagnostics: ar_dd at each q with its own selected order
NMSE_METHODS = ["hold", "ar_sel", "ar_dd", "ar_auto", "model", "blend_fit", "blend_w16", "blend_dd_fit", "blend_dd_w16", "blend_auto_fit",
                "blend_auto_w16", "ar_ddk", "hold_dd"] + list(DD_DIAG)
MU_METHODS = ["hold", "ar_sel", "ar_dd", "model", "blend_fit", "blend_dd_fit", "blend_w16", "blend_dd_w16"]
G10_METHODS = ["hold", "ar_sel", "model", "blend_fit", "blend_w16"]          # compared with the imported Task 15b values (gate G10)
G11_METHODS = ["hold", "ar_sel", "model", "blend_fit"]                       # compared with the Task 15b single-user rate (gate G11)
# differences a - b (NMSE: dB; rate: bit/s/Hz of loss per user); negative = a is better (lower NMSE, lower rate loss)
NMSE_PAIRS = ([(b, "model") for b in ("blend_fit", "blend_w16", "blend_dd_fit", "blend_dd_w16", "blend_auto_fit", "blend_auto_w16")]
              + [(a, "model") for a in ("ar_sel", "ar_dd", "ar_auto")]
              + [("ar_dd", "ar_sel"), ("blend_dd_fit", "blend_fit"), ("model", "hold")]
              + [("blend_fit", "ar_sel"), ("blend_w16", "ar_sel"), ("blend_dd_fit", "ar_dd"), ("blend_dd_w16", "ar_dd"), ("blend_auto_fit", "ar_auto"),
                 ("blend_auto_w16", "ar_auto")]
              + [("ar_ddk", "ar_dd"), ("hold_dd", "hold")])                  # the last two: diagnostics (not in the task text)
MU_PAIRS = ([(b, "model") for b in ("blend_fit", "blend_w16", "blend_dd_fit", "blend_dd_w16")]
            + [(a, "model") for a in ("ar_sel", "ar_dd")]
            + [("ar_dd", "ar_sel"), ("blend_dd_fit", "blend_fit"), ("model", "hold")]
            + [("blend_fit", "ar_sel"), ("blend_w16", "ar_sel"), ("blend_dd_fit", "ar_dd"), ("blend_dd_w16", "ar_dd")])


def log_default(msg):
    print(msg, flush=True)


# ============================================================================================ A. noise-aware joint AR
def hist_complex(hist):
    """[b, 2, L, A, K] real/imag -> complex128 [b, L, A, K]."""
    return hist[:, 0].astype(np.float64) + 1j * hist[:, 1].astype(np.float64)


def to_delay(z):
    """Unitary inverse DFT along the subcarrier axis (last)."""
    return np.fft.ifft(z, axis=-1, norm="ortho")


def to_subcarrier(zd):
    """Unitary DFT along the delay axis (last): the inverse of to_delay."""
    return np.fft.fft(zd, axis=-1, norm="ortho")


def tap_power(Z):
    """P[b, d] = mean of |Z|^2 over the history steps and the antennas."""
    return (Z.real ** 2 + Z.imag ** 2).mean(axis=(1, 2))


def noise_estimate(P, q=0.5):
    """s2[b] = q-quantile over the delay taps of P[b, d] (numpy linear interpolation; q = 0.5 is the median)."""
    return np.quantile(P, q, axis=1)


def dd_gain(P, s2):
    """g[b, d] = max(0, 1 - s2 / P[b, d]); a tap without power gets 0. s2: [b]."""
    safe = np.where(P > 0, P, 1.0)
    return np.where(P > 0, np.maximum(0.0, 1.0 - s2[:, None] / safe), 0.0)


def dd_series(Z, gain):
    """The series that the joint AR is fitted on: gain * Z as [b, A * K, L] (layout of baselines_wifo.to_series, delay tap in place of subcarrier)."""
    b, L, A, K = Z.shape
    return (Z * gain[:, None, None, :]).transpose(0, 2, 3, 1).reshape(b, A * K, L)


def dd_predict(series, fut, p, A, K):
    """Joint AR (the existing predictor) on the delay-domain series, rolled forward, back to the subcarriers: float64 [b, 2, fut, A, K]."""
    pred = bw.predict_ar_joint(series, fut, p)                                 # complex [b, A*K, fut], delay domain
    b = pred.shape[0]
    z = to_subcarrier(pred.reshape(b, A, K, fut).transpose(0, 3, 1, 2))      # [b, fut, A, K]
    return np.stack([z.real, z.imag], axis=1)


def dd_hold(Zg, fut):
    """hold_dd: the last history step of gain * Z, back to the subcarriers, repeated: float64 [b, 2, fut, A, K]."""
    z = to_subcarrier(Zg[:, -1])                                               # [b, A, K]
    z = np.repeat(z[:, None], fut, axis=1)
    return np.stack([z.real, z.imag], axis=1)


def g9_block(hist, Z, fut, grid, A, K):
    """Gate G9 on a real block of noisy histories: with the gain forced to 1, the delay-domain joint AR (every order of the grid) equals the joint AR on
    the original series (ar_sel), and hold_dd equals hold; the DFT round trip. Worst relative differences (max abs difference / max abs value)."""
    z = hist_complex(hist)
    out = {"roundtrip": float(np.abs(to_subcarrier(Z) - z).max() / np.abs(z).max()), "equal_rel": 0.0}
    ser_dd = dd_series(Z, np.ones((Z.shape[0], K)))
    ser_std = bw.to_series(hist)
    for p in grid:
        ref = bw.from_series(bw.predict_ar_joint(ser_std, fut, p), A, K)
        got = dd_predict(ser_dd, fut, p, A, K)
        out["equal_rel"] = max(out["equal_rel"], float(np.abs(got - ref).max() / np.abs(ref).max()))
    ref_h = bw.from_series(bw.predict_hold(ser_std, fut), A, K)
    out["hold_equal_rel"] = float(np.abs(dd_hold(Z, fut) - ref_h).max() / np.abs(ref_h).max())
    return out


def g9_selftest(seed=17):
    """Gate G9: (a) with the gain forced to 1, ar_dd equals ar_sel (joint AR on the original series) for every order of both history lengths;
    (b) the DFT round trip. Returns the largest relative differences."""
    rng = np.random.default_rng(seed)
    out = {"equal_worst": 0.0, "roundtrip": 0.0, "cases": 0}
    for L, A, K in ((8, 3, 16), (12, 2, 64)):
        hist = rng.standard_normal((3, 2, L, A, K)).astype(np.float32)
        z = hist_complex(hist)
        Z = to_delay(z)
        out["roundtrip"] = max(out["roundtrip"], float(np.abs(to_subcarrier(Z) - z).max() / np.abs(z).max()))
        ser_dd = dd_series(Z, np.ones((3, K)))
        ser_std = bw.to_series(hist)
        fut = 4
        for p in bw.AR_ORDERS[L]:
            ref = bw.from_series(bw.predict_ar_joint(ser_std, fut, p), A, K)
            got = dd_predict(ser_dd, fut, p, A, K)
            out["equal_worst"] = max(out["equal_worst"], float(np.abs(got - ref).max() / np.abs(ref).max()))
            out["cases"] += 1
        ref_h = bw.from_series(bw.predict_hold(ser_std, fut), A, K)
        out["hold_equal"] = max(out.get("hold_equal", 0.0), float(np.abs(dd_hold(Z, fut) - ref_h).max() / np.abs(ref_h).max()))
    # the estimator on data with a known structure: signal in 4 of 32 taps, white noise of variance 0.05 -> the estimate is the noise variance
    b, L, A, K = 2, 8, 4, 32
    Zs = np.zeros((b, L, A, K), complex)
    Zs[..., :4] = rng.standard_normal((b, L, A, 4)) + 1j * rng.standard_normal((b, L, A, 4))
    zt = to_subcarrier(Zs)
    nz = np.sqrt(0.05 / 2) * (rng.standard_normal(zt.shape) + 1j * rng.standard_normal(zt.shape))
    P = tap_power(to_delay(zt + nz))
    for q, lab in zip(QS, QLAB):
        s2 = noise_estimate(P, q)
        g = dd_gain(P, s2)
        out["s2_toy_ratio_" + lab] = float(np.mean(s2) / 0.05)
        out["gain_signal_taps_mean_" + lab] = float(g[:, :4].mean())
        out["gain_noise_taps_mean_" + lab] = float(g[:, 4:].mean())
    out["s2_toy_ratio"], out["gain_signal_taps_mean"], out["gain_noise_taps_mean"] = (out["s2_toy_ratio_q50"], out["gain_signal_taps_mean_q50"],
                                                                                         out["gain_noise_taps_mean_q50"])
    out["q_order_ok"] = bool(out["s2_toy_ratio_q10"] <= out["s2_toy_ratio_q25"] <= out["s2_toy_ratio_q50"])
    return out


# ============================================================================================ B. multi-user rate
def to_complex(x):
    """[m, 2, fut, A, K] real/imag -> complex128 [m, fut, A, K]."""
    return x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)


def group_channels(z, idx):
    """z complex [m, fut, A, K], idx [ng, U] (sample indices of the users of each group) -> [ng, fut, K, U, A]: row u of the last two axes = user u."""
    return np.transpose(z[idx], (0, 2, 4, 1, 3))


def mu_rates(Hg, Hhg, gammas_db=MU_GAMMAS_DB):
    """Regularised zero-forcing from the predicted channel Hhg, SINR with the true channel Hg, per group, step and subcarrier (both [ng, fut, K, U, A]).
    G = Hhat^H (Hhat Hhat^H + (U / gamma) I)^-1, W = G sqrt(gamma / trace(G G^H)) (total transmit power gamma, noise variance 1 per user),
    SINR_u = |h_u w_u|^2 / (1 + sum_{j != u} |h_u w_j|^2), rate = mean over users and subcarriers of log2(1 + SINR_u).
    With S = Hhat Hhat^H, M = S + (U / gamma) I: trace(G G^H) = trace(M^-1 S M^-1) and H W = H Hhat^H M^-1 sqrt(gamma / trace(G G^H)).
    Returns {gamma_db: rate [ng, fut]}."""
    U = Hg.shape[-2]
    S = np.matmul(Hhg, np.conj(np.swapaxes(Hhg, -1, -2)))
    C = np.matmul(Hg, np.conj(np.swapaxes(Hhg, -1, -2)))
    eye = np.eye(U)
    out = {}
    for g in gammas_db:
        gam = 10.0 ** (g / 10.0)
        Minv = np.linalg.inv(S + (U / gam) * eye)
        tr = np.einsum("...ij,...ji->...", np.matmul(Minv, S), Minv).real
        pos = tr > 0
        E = np.matmul(C, Minv) * np.where(pos, np.sqrt(gam / np.where(pos, tr, 1.0)), 0.0)[..., None, None]
        E2 = E.real ** 2 + E.imag ** 2
        diag = np.einsum("...ii->...i", E2)
        sinr = diag / (1.0 + E2.sum(axis=-1) - diag)
        out[g] = np.log2(1.0 + sinr).mean(axis=(2, 3))
    return out


def mu_rate_loop(H, Hh, gamma_db):
    """The same quantity as mu_rates by plain loops over group, step and subcarrier, written from the definition (np.linalg.inv, explicit G and W).
    H, Hh complex [ng, fut, K, U, A]. Returns [ng, fut]."""
    ng, fut, K, U, A = H.shape
    gam = 10.0 ** (gamma_db / 10.0)
    out = np.zeros((ng, fut))
    for a in range(ng):
        for t in range(fut):
            r = 0.0
            for k in range(K):
                h, hh = H[a, t, k], Hh[a, t, k]
                G = hh.conj().T @ np.linalg.inv(hh @ hh.conj().T + (U / gam) * np.eye(U))
                trace = np.trace(G @ G.conj().T).real
                W = G * math.sqrt(gam / trace) if trace > 0 else np.zeros_like(G)
                for u in range(U):
                    sig = abs(h[u] @ W[:, u]) ** 2
                    itf = sum(abs(h[u] @ W[:, j]) ** 2 for j in range(U) if j != u)
                    r += math.log2(1.0 + sig / (1.0 + itf))
            out[a, t] = r / (K * U)
    return out


def mu_selftest():
    """Self-test of the multi-user metric: (1) the vectorised code equals the plain loops of the definition (U = 3 and U = 1, three gammas);
    (2) the true channel as 'prediction' gives the same rate as the perfect-CSI reference, so the loss is exactly 0; (3) U = 1 with the scaling of the
    sample's own future power equals the Task 15b single-user metric (task15b_core.link_metrics); (4) the rate rises with gamma and falls when the
    prediction is noise. Returns the numbers."""
    rng = np.random.default_rng(23)
    res = {}
    for U in (3, 1):
        H = rng.standard_normal((2, 2, 3, U, 5)) + 1j * rng.standard_normal((2, 2, 3, U, 5))
        Hh = H + 0.3 * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
        vec = mu_rates(H, Hh, MU_GAMMAS_DB)
        res["loop_worst_U%d" % U] = max(float(np.abs(vec[g] - mu_rate_loop(H, Hh, g)).max()) for g in MU_GAMMAS_DB)
    H = rng.standard_normal((4, 3, 6, 2, 4)) + 1j * rng.standard_normal((4, 3, 6, 2, 4))
    r_true = mu_rates(H, H.copy(), MU_GAMMAS_DB)
    r_perf = mu_rates(H, H, MU_GAMMAS_DB)
    res["perfect_loss_max"] = max(float(np.abs(r_perf[g] - r_true[g]).max()) for g in MU_GAMMAS_DB)
    noise = rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)
    r_bad = mu_rates(H, noise, MU_GAMMAS_DB)
    res["noise_prediction_has_loss"] = all(float((r_perf[g] - r_bad[g]).mean()) > 0 for g in MU_GAMMAS_DB)
    res["rate_rises_with_gamma"] = bool(r_perf[0.0].mean() < r_perf[10.0].mean() < r_perf[20.0].mean())
    # U = 1 against link_metrics (arrays [b, 2, fut, A, K])
    h = rng.standard_normal((5, 2, 3, 4, 6))
    hh = h + 0.5 * rng.standard_normal(h.shape)
    lm = t15.link_metrics(h, hh)
    z, zh = to_complex(h), to_complex(hh)
    g = (np.abs(z) ** 2).mean(axis=(1, 2, 3))
    sc = (1.0 / np.sqrt(g))[:, None, None, None]
    idx = np.arange(5)[:, None]
    mine = mu_rates(group_channels(z * sc, idx), group_channels(zh * sc, idx), (10.0,))[10.0]
    res["u1_vs_link_metrics"] = float(np.abs(mine - lm["rate_g10"]).max())
    perf = mu_rates(group_channels(z * sc, idx), group_channels(z * sc, idx), (10.0,))[10.0]
    res["u1_perfect_vs_link_metrics"] = float(np.abs(perf - lm["perfect_g10"]).max())
    return res


def mu_users(A):
    """Users per group (primary) and the list of group sizes that are run: U = min(4, A / 2), plus U = 2 on the sets with 8 or more antennas."""
    u = min(MU_MAX_USERS, A // 2)
    if u < 1:
        raise RuntimeError("STOP: %d antenna(s): no multi-user group can be formed" % A)
    return u, ([u] + ([MU_SENS_USERS] if A >= 8 else []))


def mu_groups(n_test, U, seed=MU_SEED):
    """Shuffle the test-half sample indices (0..n_test-1) with numpy default_rng(seed), consecutive groups of U, the remainder dropped. [ng, U]."""
    perm = np.random.default_rng(seed).permutation(n_test)
    ng = n_test // U
    return perm[:ng * U].reshape(ng, U)


def mu_cell(h_t, pred_fns, ms, users_list, gammas_db=MU_GAMMAS_DB, seed=MU_SEED):
    """h_t: clean future of the test half, float32 [n_test, 2, fut, A, K]; pred_fns: {method: function returning the prediction [n_test, 2, fut, A, K]};
    channels scaled so that the file mean square per complex entry is 1 (scale 1 / sqrt(2 ms): ms is the mean square per real entry).
    Returns {U: dict(idx [ng, U], perfect {gamma: [ng, 2]}, loss {method: {gamma: [ng, 2]}}, oracle_loss_max)}; the two columns are step 1 and the mean
    over the horizon (per user: the rate is a mean over users and subcarriers)."""
    n_test, _, fut = h_t.shape[:3]
    scale = 1.0 / math.sqrt(2.0 * ms)
    hz = to_complex(h_t) * scale
    out = {}

    def two(r):
        return np.stack([r[:, 0], r.mean(axis=1)], axis=1)

    for U in users_list:
        idx = mu_groups(n_test, U, seed)
        Hg = group_channels(hz, idx)
        perfect = mu_rates(Hg, Hg, gammas_db)
        res = {"idx": idx.astype(np.int32), "perfect": {g: two(r) for g, r in perfect.items()}, "loss": {}, "loss_step": {},
               "perfect_step": perfect[MU_PRIMARY_DB].mean(axis=0)}          # per step (mean over the groups) at the primary gamma
        # the true channel passed through the same path as a method (scaled, grouped, rate computed): its loss must be exactly 0
        orc = mu_rates(Hg, group_channels(to_complex(h_t.copy()) * scale, idx), gammas_db)
        res["oracle_loss_max"] = max(float(np.abs(perfect[g] - orc[g]).max()) for g in gammas_db)
        del orc
        for m, fn in pred_fns.items():
            hhz = to_complex(fn()) * scale
            rates = mu_rates(Hg, group_channels(hhz, idx), gammas_db)
            res["loss"][m] = {g: two(perfect[g] - rates[g]) for g in gammas_db}
            res["loss_step"][m] = (perfect[MU_PRIMARY_DB] - rates[MU_PRIMARY_DB]).mean(axis=0)
            del hhz, rates
        out[U] = res
        del Hg
    return out


def mu_u1_check(h_t, preds, gamma_db=MU_PRIMARY_DB):
    """Gate G11: the multi-user code with U = 1 (each sample alone, channel scaled to the sample's own clean-future power per complex entry, the scaling of
    the Task 15b single-user metric) against task15b_core.link_metrics on the same arrays. preds: {method: prediction [n_test, 2, fut, A, K]}.
    Returns {method: max |rate difference| over samples and steps} (plus 'perfect'), and {method: (rate loss mean over samples and steps, step-1 mean)} of
    the multi-user code."""
    z = to_complex(h_t)
    g = (z.real ** 2 + z.imag ** 2).mean(axis=(1, 2, 3))
    sc = (1.0 / np.sqrt(g))[:, None, None, None]
    idx = np.arange(h_t.shape[0])[:, None]
    Hg = group_channels(z * sc, idx)
    perf = mu_rates(Hg, Hg, (gamma_db,))[gamma_db]
    diffs, loss = {}, {}
    for m, p in preds.items():
        hh = np.asarray(p)
        rate = mu_rates(Hg, group_channels(to_complex(hh) * sc, idx), (gamma_db,))[gamma_db]
        lm = t15.link_metrics(h_t, hh, (gamma_db,))
        key = "rate_g%d" % int(gamma_db)
        diffs[m] = float(np.abs(rate - lm[key]).max())
        diffs["perfect"] = max(diffs.get("perfect", 0.0), float(np.abs(perf - lm["perfect_g%d" % int(gamma_db)]).max()))
        loss[m] = (float((perf - rate).mean()), float((perf[:, 0] - rate[:, 0]).mean()))
    return diffs, loss


# ============================================================================================ C. one cell
def _err_clean(pred, cf, nf):
    """Per-sample, per-step squared error against the clean future: baselines_wifo.score, as in Task 15b."""
    return bw.score(pred, cf, nf)[1]


def _cat(parts):
    return np.concatenate(parts, axis=0)


def run_cell17(blocks, n, T, A, K, L, model_fn, n_sel, ms, snr_db, log=log_default, tag="", keep_model=False):
    """One set at one SNR and prediction ratio. blocks: iterator of (start, clean, noisy, noise), float32 [b, 2, T, A, K] (exactly the stream of Task 15b);
    model_fn: noisy block -> prediction of the future steps [b, 2, fut, A, K]; ms: power reference (mean square per real entry of the whole test file);
    snr_db: nominal SNR of the noise (gives the true noise variance 2 * noise_std^2 per complex entry for ar_ddk).
    ar_dd: for every q in QS and every order of the grid the noise-aware joint AR is run; (q, order) is selected jointly on the selection half.
    Returns (arrays, meta, extra): arrays are what a unit file keeps (test half only: per-sample step-1 and overall error and power of every method,
    the fitted weights, the multi-user losses per group, the error correlations per step); meta is JSON (set values per step, multi-user loss per step,
    timing, noise-estimate diagnostics, choices); extra stays in memory (per-sample errors of all samples, the model predictions if keep_model)."""
    t_start = time.time()
    fut = T - L
    grid = tuple(bw.AR_ORDERS[L])
    n_test = n - n_sel
    s2_true = 2.0 * t15.noise_std_snr(ms, snr_db) ** 2
    k_dd = lambda lab, p: "dd_%s_p%d" % (lab, p)
    dd_keys = [(lab, p) for lab in QLAB for p in grid]
    keys = (["hold", "model"] + ["hold_dd_" + lab for lab in QLAB] + ["ar_p%d" % p for p in grid] + [k_dd(lab, p) for lab, p in dd_keys]
            + ["ddk_p%d" % p for p in grid])
    err = {k: np.empty((n, fut)) for k in keys}
    pw = np.empty((n, fut))
    com = {"WW": np.empty((n, fut)), "Wy_noisy": np.empty((n, fut), np.complex128), "Wy_clean": np.empty((n, fut), np.complex128),
           "yy_noisy": np.empty((n, fut)), "yy_clean": np.empty((n, fut))}

    def new_ar_stats():
        return {"AA": np.empty((n, fut)), "AW": np.empty((n, fut), np.complex128), "Ay_noisy": np.empty((n, fut), np.complex128),
                "Ay_clean": np.empty((n, fut), np.complex128)}

    ars = {"ar": {p: new_ar_stats() for p in grid}, "dd": {(lab, p): new_ar_stats() for lab, p in dd_keys}}
    keep = {"cfut": [], "last": [], "pmod": []}
    for p in grid:
        keep["ar_p%d" % p] = []
    for lab, p in dd_keys:
        keep[k_dd(lab, p)] = []
    pm_all = []
    s2hat = {lab: np.empty(n) for lab in QLAB}
    fzero = {lab: np.empty(n) for lab in QLAB}
    mgain = {lab: np.empty(n) for lab in QLAB}
    tm = {}                                                         # seconds of each part of the predictors (fit + forecast only, no scoring)

    def tick(key, t0):
        tm[key] = tm.get(key, 0.0) + (time.time() - t0)

    t_cls = t_dd = t_mod = 0.0
    seen = 0
    for i, clean, noisy, noise in blocks:
        b = clean.shape[0]
        j = i + b
        if j > n or noisy.shape[2:] != (T, A, K):
            raise RuntimeError("STOP: block %d..%d does not fit the cell (n %d, shape %s)" % (i, j, n, noisy.shape))
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        hist = noisy[:, :, :L]
        t0 = time.time()
        ta = time.time()
        x = bw.to_series(hist)
        tick("ar_pre", ta)
        pf = {"hold": bw.from_series(bw.predict_hold(x, fut), A, K)}
        for p in grid:
            ta = time.time()
            pf["ar_p%d" % p] = bw.from_series(bw.predict_ar_joint(x, fut, p), A, K)
            tick("ar_p%d" % p, ta)
        t_cls += time.time() - t0
        t0 = time.time()
        ta = time.time()
        Z = to_delay(hist_complex(hist))
        P = tap_power(Z)
        tick("dd_pre", ta)
        if i == 0:                                                   # gate G9 on the real history of the first block
            g9 = g9_block(hist, Z, fut, grid, A, K)
        for q, lab in zip(QS, QLAB):
            ta = time.time()
            s2 = noise_estimate(P, q)
            g_est = dd_gain(P, s2)
            ser = dd_series(Z, g_est)
            tick("dd_%s_gain" % lab, ta)
            s2hat[lab][i:j], fzero[lab][i:j], mgain[lab][i:j] = s2, (g_est == 0).mean(axis=1), g_est.mean(axis=1)
            for p in grid:
                ta = time.time()
                pf[k_dd(lab, p)] = dd_predict(ser, fut, p, A, K)
                tick(k_dd(lab, p), ta)
            pf["hold_dd_" + lab] = dd_hold(Z * g_est[:, None, None, :], fut)
        ser = dd_series(Z, dd_gain(P, np.full(b, s2_true)))          # ar_ddk: the true noise variance, unchanged
        for p in grid:
            pf["ddk_p%d" % p] = dd_predict(ser, fut, p, A, K)
        t_dd += time.time() - t0
        t0 = time.time()
        pm = np.asarray(model_fn(noisy), dtype=np.float32)
        t_mod += time.time() - t0
        if pm.shape != (b, 2, fut, A, K):
            raise RuntimeError("STOP: the model returned shape %s, expected %s" % (pm.shape, (b, 2, fut, A, K)))
        pm64 = pm.astype(np.float64)
        for k, v in pf.items():
            err[k][i:j] = _err_clean(v, cf, nf)
        _, err["model"][i:j], _, pw[i:j] = bw.score(pm64, cf, nf)
        for f_, v in t15.stats_common(pm64, cf, nf).items():
            com[f_][i:j] = v
        for p in grid:
            for f_, v in t15.stats_ar(pf["ar_p%d" % p], pm64, cf, nf).items():
                ars["ar"][p][f_][i:j] = v
        for lab, p in dd_keys:
            for f_, v in t15.stats_ar(pf[k_dd(lab, p)], pm64, cf, nf).items():
                ars["dd"][(lab, p)][f_][i:j] = v
        if keep_model:
            pm_all.append(pm)
        if j > n_sel:                                              # the test half of this block: predictions kept for the multi-user rate
            lo = max(n_sel - i, 0)
            keep["cfut"].append(cf[lo:].copy())
            keep["last"].append(noisy[lo:, :, L - 1].copy())
            keep["pmod"].append(pm[lo:].copy())
            for p in grid:
                keep["ar_p%d" % p].append(pf["ar_p%d" % p][lo:].astype(np.float32))
            for lab, p in dd_keys:
                keep[k_dd(lab, p)].append(pf[k_dd(lab, p)][lo:].astype(np.float32))
        seen += b
        if (i // max(b, 1)) % 20 == 0:
            log("%s: %d/%d samples (model %.0f s, classical %.0f s, noise-aware %.0f s)" % (tag, seen, n, t_mod, t_cls, t_dd))
    if seen != n:
        raise RuntimeError("STOP: %d samples came from the stream, %d expected" % (seen, n))

    # ---- selection: ar_sel and ar_ddk by order; ar_dd by (q, order) jointly
    ov = {k: t15.overall_ratio(err[k], pw) for k in keys}
    sel_ar = {p: float(ov["ar_p%d" % p][:n_sel].mean()) for p in grid}
    sel_ddk = {p: float(ov["ddk_p%d" % p][:n_sel].mean()) for p in grid}
    sel_dd = {(lab, p): float(ov[k_dd(lab, p)][:n_sel].mean()) for lab, p in dd_keys}
    p_ar = min(grid, key=lambda p: sel_ar[p])
    p_ddk = min(grid, key=lambda p: sel_ddk[p])
    p_q = {lab: min(grid, key=lambda p: sel_dd[(lab, p)]) for lab in QLAB}      # the order selected for each q (ties: the smaller order, as for ar_sel)
    # joint choice: lowest score; on ties the larger q, then the smaller order
    score_dd, _negq, p_dd, lab_dd = min((sel_dd[(lab, p)], -q, p, lab) for q, lab in zip(QS, QLAB) for p in grid)
    q_dd = QS[QLAB.index(lab_dd)]
    assert p_dd == p_q[lab_dd]
    n16 = min(16, n_sel)
    st = {"ar": t15.merge_stats(com, ars["ar"][p_ar]), "dd": t15.merge_stats(com, ars["dd"][(lab_dd, p_dd)])}
    w, berr = {}, {}
    for f, name in (("ar", "std"), ("dd", "dd")):
        w["fit_" + name], w["w16_" + name] = t15.fit_weight(st[f], n_sel), t15.fit_weight(st[f], n16)
        berr["fit_" + name], berr["w16_" + name] = t15.blend_err(st[f], "clean", w["fit_" + name]), t15.blend_err(st[f], "clean", w["w16_" + name])
    e_ar, e_dd = err["ar_p%d" % p_ar], err[k_dd(lab_dd, p_dd)]
    rel = {}
    for f, name, e in (("ar", "std", e_ar), ("dd", "dd", e_dd)):
        rel["w0_" + name] = float(np.max(np.abs(t15.blend_err(st[f], "clean", np.zeros(fut)) / err["model"] - 1.0)))
        rel["w1_" + name] = float(np.max(np.abs(t15.blend_err(st[f], "clean", np.ones(fut)) / e - 1.0)))
    score_std = sel_ar[p_ar]
    auto = "ar_dd" if score_dd < score_std else "ar_sel"
    suffix = "dd" if auto == "ar_dd" else "std"
    me = {"hold": err["hold"], "ar_sel": e_ar, "ar_dd": e_dd, "ar_auto": e_dd if auto == "ar_dd" else e_ar, "model": err["model"],
          "blend_fit": berr["fit_std"], "blend_w16": berr["w16_std"], "blend_dd_fit": berr["fit_dd"], "blend_dd_w16": berr["w16_dd"],
          "blend_auto_fit": berr["fit_" + suffix], "blend_auto_w16": berr["w16_" + suffix], "ar_ddk": err["ddk_p%d" % p_ddk],
          "hold_dd": err["hold_dd_" + lab_dd]}
    for lab in QLAB:
        me["ar_dd_" + lab] = err[k_dd(lab, p_q[lab])]
    arrays = {"pow1": pw[n_sel:, 0], "powo": pw[n_sel:].mean(axis=1)}
    for m in NMSE_METHODS:
        arrays["e1." + m] = me[m][n_sel:, 0]
        arrays["eo." + m] = me[m][n_sel:].mean(axis=1)
    for k, v in w.items():
        arrays["w." + k] = v
    # per step (all predicted steps): set values of every method (mean over the test samples of error / power of the step, then dB), and the error correlation
    # between the model and the joint AR (Task 15b: Pearson correlation over the samples of the squared errors of the step, test half and selection half)
    step_nmse = {m: [db(float((me[m][n_sel:, k] / pw[n_sel:, k]).mean())) for k in range(fut)] for m in NMSE_METHODS}
    for name, e in (("ar_sel", e_ar), ("ar_dd", e_dd)):
        arrays["corr.test." + name] = np.array([t15._corr(e[n_sel:, k], err["model"][n_sel:, k]) for k in range(fut)])
        arrays["corr.fit." + name] = np.array([t15._corr(e[:n_sel, k], err["model"][:n_sel, k]) for k in range(fut)])

    # ---- multi-user rate on the test half
    t0 = time.time()
    cfut, last, pmod = _cat(keep["cfut"]), _cat(keep["last"]), _cat(keep["pmod"])
    pa, pdd = _cat(keep["ar_p%d" % p_ar]), _cat(keep[k_dd(lab_dd, p_dd)])
    for k in list(keep):
        keep[k] = None
    wf = {k: w[k][None, None, :, None, None] for k in w}

    def blend(wk, a):
        return wf[wk] * a.astype(np.float64) + (1.0 - wf[wk]) * pmod.astype(np.float64)

    fns = {"hold": lambda: np.repeat(last[:, :, None], fut, axis=2), "ar_sel": lambda: pa, "ar_dd": lambda: pdd, "model": lambda: pmod,
           "blend_fit": lambda: blend("fit_std", pa), "blend_w16": lambda: blend("w16_std", pa),
           "blend_dd_fit": lambda: blend("fit_dd", pdd), "blend_dd_w16": lambda: blend("w16_dd", pdd)}
    U0, users_list = mu_users(A)
    mu = mu_cell(cfut, {m: fns[m] for m in MU_METHODS}, ms, users_list)
    meta_mu, mu_steps = {}, {}
    for U, r in mu.items():
        arrays["mu.u%d.groups" % U] = r["idx"]
        for g in MU_GAMMAS_DB:
            arrays["mu.u%d.g%d.perfect" % (U, int(g))] = r["perfect"][g]
            for m in MU_METHODS:
                arrays["mu.u%d.g%d.%s" % (U, int(g), m)] = r["loss"][m][g]
        meta_mu[str(U)] = dict(n_groups=int(r["idx"].shape[0]), dropped=int(n_test - r["idx"].shape[0] * U), oracle_loss_max=r["oracle_loss_max"])
        mu_steps[str(U)] = dict(perfect=[float(v) for v in r["perfect_step"]], loss={m: [float(v) for v in r["loss_step"][m]] for m in MU_METHODS})
    # gate G11: U = 1 against the single-user metric of Task 15b, on the same arrays
    u1_preds = {m: fns[m]() for m in G11_METHODS}
    g11_diff, g11_loss = mu_u1_check(cfut, u1_preds)
    del u1_preds
    gz = to_complex(cfut)
    g_fut = (gz.real ** 2 + gz.imag ** 2).mean(axis=(1, 2, 3)) / (2.0 * ms)       # clean-future power of each test sample / file reference (per complex entry)
    del gz
    t_mu = time.time() - t0

    # ---- noise-estimate diagnostics for every q, timing of the two predictors
    noise = {}
    for q, lab in zip(QS, QLAB):
        ratio = s2hat[lab] / s2_true
        noise[lab] = dict(q=q, s2_ratio_mean=float(ratio.mean()), s2_ratio_median=float(np.median(ratio)), s2_ratio_p5=float(np.percentile(ratio, 5)),
                          s2_ratio_p95=float(np.percentile(ratio, 95)), frac_taps_zero_gain=float(fzero[lab].mean()), mean_gain=float(mgain[lab].mean()))
    per1000 = 1000.0 / n
    ar_all = tm["ar_pre"] + sum(tm["ar_p%d" % p] for p in grid)
    ar_chosen = tm["ar_pre"] + tm["ar_p%d" % p_ar]
    dd_all = tm["dd_pre"] + sum(tm["dd_%s_gain" % lab] for lab in QLAB) + sum(tm[k_dd(lab, p)] for lab, p in dd_keys)
    dd_chosen = tm["dd_pre"] + tm["dd_%s_gain" % lab_dd] + tm[k_dd(lab_dd, p_dd)]
    timing_ar = dict(n=n, ar_sel_fit_forecast=ar_chosen * per1000, ar_sel_search=(ar_all - ar_chosen) * per1000, ar_dd_fit_forecast=dd_chosen * per1000,
                     ar_dd_search=(dd_all - dd_chosen) * per1000, ar_dd_transform_part=(tm["dd_pre"] + tm["dd_%s_gain" % lab_dd]) * per1000,
                     candidates_ar_sel=len(grid), candidates_ar_dd=len(dd_keys), parts_seconds={k: float(v) for k, v in sorted(tm.items())})
    meta = dict(version=VERSION, n=n, T=T, A=A, K=K, L=L, fut=fut, n_sel=n_sel, n_test=n_test, n16=n16, grid=list(grid),
                selected_p=int(p_ar), selected_p_dd=int(p_dd), selected_p_ddk=int(p_ddk), selected_q_dd=float(q_dd), selected_q_label=lab_dd,
                selected_p_by_q={lab: int(p_q[lab]) for lab in QLAB},
                sel_scores={"ar": {str(p): v for p, v in sel_ar.items()}, "dd": {lab: {str(p): sel_dd[(lab, p)] for p in grid} for lab in QLAB},
                            "ddk": {str(p): v for p, v in sel_ddk.items()}},
                auto_choice=auto, score_ar_sel=score_std, score_ar_dd=score_dd,
                s2_true=s2_true, noise=noise, s2_ratio_mean=noise[lab_dd]["s2_ratio_mean"], s2_ratio_median=noise[lab_dd]["s2_ratio_median"],
                s2_ratio_p5=noise[lab_dd]["s2_ratio_p5"], s2_ratio_p95=noise[lab_dd]["s2_ratio_p95"],
                frac_taps_zero_gain=noise[lab_dd]["frac_taps_zero_gain"], mean_gain=noise[lab_dd]["mean_gain"],
                g9_equal_rel=g9["equal_rel"], g9_roundtrip=g9["roundtrip"], g9_hold_equal_rel=g9["hold_equal_rel"],
                selftest=rel, mu_users=list(users_list), mu_primary_users=int(U0), mu=meta_mu, mu_steps=mu_steps, mu_seed=MU_SEED,
                g11_same_run_max_diff=g11_diff, g11_loss=g11_loss, step_nmse_db=step_nmse, timing_ar=timing_ar,
                model_seconds=t_mod, classical_seconds=t_cls, noise_aware_seconds=t_dd, mu_seconds=t_mu, seconds=time.time() - t_start,
                ms=ms, snr_db=snr_db, noise_variance_true=s2_true, future_power_over_reference_min=float(g_fut.min()),
                future_power_over_reference_max=float(g_fut.max()), future_power_over_reference_mean=float(g_fut.mean()))
    extra = {"err": {k: err[k] for k in ("hold", "model") + tuple("ar_p%d" % p for p in grid)}, "pw": pw}
    if keep_model:
        extra["pm_all"] = np.concatenate(pm_all, axis=0)
    return arrays, meta, extra


def replay_task15b(blocks, n, T, A, K, L, pm_all, n_sel, link=True):
    """Gate G10 / G11 in TINY mode: run task15b_core.run_cell on the same blocks with the model predictions of this run replayed (no model call), and
    return its cell rows (test-half NMSE of hold, ar_sel, ar_half, model, blend_fit, blend_w16) and link rows, to compare with the numbers of run_cell17."""
    state = {"pos": 0}

    def fn(noisy):
        b = noisy.shape[0]
        out = pm_all[state["pos"]:state["pos"] + b]
        state["pos"] += b
        return out

    arrays, meta = t15.run_cell(blocks, n, T, A, K, L, fn, n_sel, log=lambda m: None, link=link, tag="replay")
    return t15.cell_rows(arrays, meta), (t15.link_rows(arrays, meta) if link else None), meta, arrays


# ============================================================================================ D. tables and bootstrap
def db(v):
    return 10.0 * math.log10(v)


def nmse_ratios(arrays):
    """{method: (step-1 ratios [n_test], overall ratios [n_test])} on the test half, float64."""
    p1, po = np.asarray(arrays["pow1"], np.float64), np.asarray(arrays["powo"], np.float64)
    return {m: (np.asarray(arrays["e1." + m], np.float64) / p1, np.asarray(arrays["eo." + m], np.float64) / po) for m in NMSE_METHODS}


def cell_rows17(arrays, meta):
    """[(method, step1_db, overall_db)] on the test half."""
    r = nmse_ratios(arrays)
    return [(m, db(float(r[m][0].mean())), db(float(r[m][1].mean()))) for m in NMSE_METHODS]


def nmse_diff_rows(arrays, meta, cache):
    """Differences a - b of the NMSE (dB) on the test half, step 1 and overall, with the paired bootstrap over samples and the circular block bootstrap
    (blocks of 50 consecutive samples), 2,000 resamples, seed 1234; verdict from the WIDER of the two 95% intervals. Rows:
    (statistic, a, b, point, paired lo, paired hi, block lo, block hi, wide lo, wide hi, verdict)."""
    r = nmse_ratios(arrays)
    n = r["hold"][0].shape[0]
    if n not in cache:
        cache[n] = (t15.boot_indices(n), t15.boot_indices_block(n))
    rows = []
    for si, stat in ((0, "step1"), (1, "overall")):
        dbs = {}
        for m in NMSE_METHODS:
            v = r[m][si]
            dbs[m] = [10.0 * np.log10(v[idx].mean(axis=1)) for idx in cache[n]]
        for a, b in NMSE_PAIRS:
            point = db(float(r[a][si].mean())) - db(float(r[b][si].mean()))
            ci = []
            for k in range(2):
                d = dbs[a][k] - dbs[b][k]
                ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
            rows.append((stat, a, b, point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)))
    return rows


def mu_point_rows(arrays, meta):
    """Per configuration (users U, gamma): rows (U, gamma, method, n_groups, loss step 1, loss horizon average, perfect-CSI rate step 1, average): means
    over the groups (the loss and the rate are per user)."""
    rows = []
    for U in meta["mu_users"]:
        for g in MU_GAMMAS_DB:
            pf = np.asarray(arrays["mu.u%d.g%d.perfect" % (U, int(g))], np.float64)
            for m in MU_METHODS:
                l = np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64)
                rows.append((U, int(g), m, l.shape[0], float(l[:, 0].mean()), float(l[:, 1].mean()), float(pf[:, 0].mean()), float(pf[:, 1].mean())))
    return rows


def mu_diff_rows(arrays, meta):
    """Differences a - b of the rate loss (bit/s/Hz per user) with the paired bootstrap over groups (2,000 resamples, seed 1234); rows
    (U, gamma, statistic, a, b, point, lo, hi, verdict); verdict from the interval (negative = a loses less)."""
    rows = []
    for U in meta["mu_users"]:
        ng = np.asarray(arrays["mu.u%d.groups" % U]).shape[0]
        idx = t15.boot_indices(ng)
        for g in MU_GAMMAS_DB:
            loss = {m: np.asarray(arrays["mu.u%d.g%d.%s" % (U, int(g), m)], np.float64) for m in MU_METHODS}
            for si, stat in ((0, "step1"), (1, "avg")):
                boots = {m: loss[m][:, si][idx].mean(axis=1) for m in MU_METHODS}
                for a, b in MU_PAIRS:
                    point = float(loss[a][:, si].mean() - loss[b][:, si].mean())
                    d = boots[a] - boots[b]
                    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
                    rows.append((U, int(g), stat, a, b, point, lo, hi, t15.verdict(lo, hi)))
    return rows


def order_rows(meta):
    """Rows (predictor, q label, q, order p, selection score = mean overall ratio on the selection half, selected, selected within its q). ar_dd has one
    row per (q, order); 'selected' marks the joint choice, 'selected within q' the order that is selected for that q (ar_dd_q10 ... ar_dd_q50)."""
    sc, grid = meta["sel_scores"], meta["grid"]
    rows = [("ar_sel", "", "", p, sc["ar"][str(p)], int(p == meta["selected_p"]), int(p == meta["selected_p"])) for p in grid]
    for q, lab in zip(QS, QLAB):
        rows += [("ar_dd", lab, q, p, sc["dd"][lab][str(p)], int(lab == meta["selected_q_label"] and p == meta["selected_p_dd"]),
                  int(p == meta["selected_p_by_q"][lab])) for p in grid]
    rows += [("ar_ddk", "", "", p, sc["ddk"][str(p)], int(p == meta["selected_p_ddk"]), int(p == meta["selected_p_ddk"])) for p in grid]
    return rows


def noise_rows(meta):
    """Rows (q label, q, chosen, estimate / true noise variance: mean, median, 5th, 95th percentile over the samples, share of delay taps with zero gain,
    mean gain) for every q."""
    return [(lab, v["q"], int(lab == meta["selected_q_label"]), v["s2_ratio_mean"], v["s2_ratio_median"], v["s2_ratio_p5"], v["s2_ratio_p95"],
             v["frac_taps_zero_gain"], v["mean_gain"]) for lab, v in meta["noise"].items()]


def step_rows(meta):
    """Rows (method, step 1..fut, NMSE dB on the test half) for every method of NMSE_METHODS."""
    return [(m, k + 1, v) for m in NMSE_METHODS for k, v in enumerate(meta["step_nmse_db"][m])]


def rate_step_rows(meta):
    """Rows (users U, method, step, rate loss at gamma = 10 dB, rate with perfect CSI at 10 dB), means over the groups; loss in bit/s/Hz per user."""
    rows = []
    for U in meta["mu_users"]:
        st = meta["mu_steps"][str(U)]
        for m in MU_METHODS:
            rows += [(U, m, k + 1, v, st["perfect"][k]) for k, v in enumerate(st["loss"][m])]
    return rows


def corr_rows(arrays, meta):
    """Rows (pair, step, correlation on the test half, correlation on the selection half) of the per-step squared errors, as in Task 15b (corr.test, corr.fit)."""
    rows = []
    for name in ("ar_sel", "ar_dd"):
        te, fi = np.asarray(arrays["corr.test." + name], np.float64), np.asarray(arrays["corr.fit." + name], np.float64)
        rows += [("model_vs_" + name, k + 1, float(te[k]), float(fi[k])) for k in range(len(te))]
    return rows


def timing_ar_row(meta):
    """(n, candidates ar_sel, candidates ar_dd, seconds per 1,000 samples: ar_sel fit + forecast, ar_sel order search, ar_dd fit + forecast (transform, gain,
    fit, forecast, transform back), ar_dd (q, order) search, the transform and gain part of ar_dd)."""
    t = meta["timing_ar"]
    return (t["n"], t["candidates_ar_sel"], t["candidates_ar_dd"], t["ar_sel_fit_forecast"], t["ar_sel_search"], t["ar_dd_fit_forecast"], t["ar_dd_search"],
            t["ar_dd_transform_part"])


# ============================================================================================ E. reference values of Task 15b (gates G10 and G11)
G10_LIMIT_DB = 0.01
G11_SAME_RUN_LIMIT = 1e-9
G11_REF_ABS, G11_REF_REL = 2e-5, 5e-3


def g10_compare(ref_cell, rows, selected_p):
    """Gate G10 in FULL: step-1 and overall NMSE of hold, ar_sel, model, blend_fit, blend_w16 of this cell against the imported Task 15b values (the
    values as printed in kaggle_task15_cells.csv, 4 decimals). Returns (ok, worst |difference| dB, list of the differences, p equal)."""
    here = {m: (s1, ov) for m, s1, ov in rows}
    diffs, worst = [], 0.0
    for m in G10_METHODS:
        for k, name in ((0, "step1"), (1, "overall")):
            d = here[m][k] - ref_cell["methods"][m][k]
            diffs.append((m, name, here[m][k], ref_cell["methods"][m][k], d))
            worst = max(worst, abs(d))
    p_equal = int(selected_p) == int(ref_cell["selected_p"])
    return (worst <= G10_LIMIT_DB and p_equal), worst, diffs, p_equal


def g11_ref_compare(ref_link, g11_loss):
    """Gate G11 in FULL: the rate loss at 10 dB (mean over samples and steps, and at step 1) of the multi-user code with U = 1 against the Task 15b
    values (kaggle_task15_link.csv, 5 decimals). The tolerance is G11_REF_ABS + G11_REF_REL * |value|: the csv holds 5 decimals, and the model is run
    again on a GPU (0.01 dB of NMSE is 0.23% of the error power, and the rate loss scales with it). Returns (ok, list of (method, kind, here, ref, diff, tol))."""
    out, ok = [], True
    for m in G11_METHODS:
        for k, kind in ((0, "rate_loss_g10"), (1, "rate_loss_step1_g10")):
            here, ref = g11_loss[m][k], ref_link[m][kind]
            tol = G11_REF_ABS + G11_REF_REL * abs(ref)
            out.append((m, kind, here, ref, here - ref, tol))
            ok = ok and abs(here - ref) <= tol
    return ok, out

"""Speed-aware switching between Chronos-2 (zero-shot) and per-sequence AR(8).

Two switching rules are tested, both using only the noisy 64-sample history:
  speed   : a rate-of-change statistic (mean squared lag-4 increment over mean
            power) compared with one threshold. The threshold is fitted on a
            separate calibration set (different seed), never on the test data.
  selfval : hold out the last 8 history samples, forecast them with both
            predictors from the first 56, keep whichever was closer.
Reference points: each predictor alone, the better of the two chosen with
hindsight for each sequence (ceiling for any switch), and the linear MMSE bound
with known Jakes statistics.

Simulation: Rayleigh fading, Jakes spectrum, 20 dB SNR, L=64, H=8.
"""
import csv
import os
import sys
import time

import numpy as np
import torch
from scipy.special import j0

L, H, HV, SNR_DB, LAG = 64, 8, 8, 20.0, 4
GRID = (0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.2)


def jakes_fading(fd_ts, n_t, n_paths=64, rng=None):
    """Unit-power complex fading; fd_ts is an array with one value per sequence."""
    fd = np.asarray(fd_ts, float)[:, None, None]
    n = fd.shape[0]
    alpha = rng.uniform(0, 2 * np.pi, (n, n_paths, 1))
    phi = rng.uniform(0, 2 * np.pi, (n, n_paths, 1))
    t = np.arange(n_t)[None, None, :]
    return np.exp(1j * (2 * np.pi * fd * np.cos(alpha) * t + phi)).sum(1) / np.sqrt(n_paths)


def add_noise(h, snr_db, rng):
    s2 = 10 ** (-snr_db / 10)
    return h + np.sqrt(s2 / 2) * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)), s2


def predict_ar(ctx, horizon, p=8, ridge=1e-3):
    n, Lc = ctx.shape
    out = np.empty((n, horizon), dtype=complex)
    idx = np.arange(p)[None, :] + np.arange(Lc - p)[:, None]
    for i in range(n):
        x = ctx[i]
        A, b = x[idx], x[p:]
        w = np.linalg.solve(A.conj().T @ A + ridge * np.eye(p), A.conj().T @ b)
        buf = list(x[-p:])
        for k in range(horizon):
            nxt = np.dot(w, buf[-p:])
            out[i, k] = nxt
            buf.append(nxt)
    return out


def predict_c2(pipe, ctx, horizon, chunk=500):
    outs = []
    for s in range(0, ctx.shape[0], chunk):
        c = ctx[s:s + chunk]
        x = torch.tensor(np.stack([c.real, c.imag], 1), dtype=torch.float32)
        q, _ = pipe.predict_quantiles(x, prediction_length=horizon, quantile_levels=[0.5])
        m = np.stack([t[..., 0].numpy() for t in q])
        outs.append(m[:, 0] + 1j * m[:, 1])
    return np.concatenate(outs)


def speed_stat(ctx, lag=LAG):
    d = (np.abs(ctx[:, lag:] - ctx[:, :-lag]) ** 2).mean(1) / (np.abs(ctx) ** 2).mean(1)
    return np.log10(d)


def mmse_err(fd_ts, sigma2, steps):
    """Linear MMSE error (linear scale) at each step in `steps`, known Jakes statistics."""
    lag = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    R = j0(2 * np.pi * fd_ts * lag) + sigma2 * np.eye(L)
    out = []
    for k in steps:
        r = j0(2 * np.pi * fd_ts * (L - 1 + k - np.arange(L)))
        out.append(max(1 - r @ np.linalg.solve(R, r), 1e-12))
    return np.array(out)


def make_set(fd, rng):
    h = jakes_fading(fd, L + H, rng=rng)
    ctx, s2 = add_noise(h[:, :L], SNR_DB, rng)
    return ctx, h[:, L:], s2


def run_predictors(pipe, ctx):
    """Forecasts and the quantities the two switching rules need."""
    ar = predict_ar(ctx, H)
    c2 = predict_c2(pipe, ctx, H)
    stat = speed_stat(ctx)
    held = ctx[:, L - HV:]
    v_ar = (np.abs(predict_ar(ctx[:, :L - HV], HV) - held) ** 2).mean(1)
    v_c2 = (np.abs(predict_c2(pipe, ctx[:, :L - HV], HV) - held) ** 2).mean(1)
    return ar, c2, stat, v_c2 < v_ar


def fit_threshold(stat, e_c2, e_ar):
    """Threshold on the statistic that minimises total calibration error (Chronos-2 below it)."""
    order = np.argsort(stat)
    cum_c2 = np.concatenate([[0], np.cumsum(e_c2[order])])
    cum_ar = np.concatenate([[0], np.cumsum(e_ar[order])])
    total = cum_c2 + (cum_ar[-1] - cum_ar)          # first j sequences -> Chronos-2
    j = int(np.argmin(total))
    s = stat[order]
    if j == 0:
        return s[0] - 1.0
    if j == len(s):
        return s[-1] + 1.0
    return 0.5 * (s[j - 1] + s[j])


def db(x):
    return 10 * np.log10(x)


def main(model_dir, out_csv, n_grid=300, n_mixed=2000, n_cal=2000, seed_test=4, seed_cal=104, n_boot=2000):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(model_dir, device_map="cpu")
    t0 = time.time()

    # --- calibration set: speeds log-uniform over the grid's range --------------
    rc = np.random.default_rng(seed_cal)
    fd_cal = 10 ** rc.uniform(np.log10(GRID[0]), np.log10(GRID[-1]), n_cal)
    ctx, truth, s2 = make_set(fd_cal, rc)
    ar, c2, stat, _ = run_predictors(pipe, ctx)
    e_ar = (np.abs(ar - truth) ** 2).mean(1)
    e_c2 = (np.abs(c2 - truth) ** 2).mean(1)
    thr = fit_threshold(stat, e_c2, e_ar)
    print(f"calibration done in {time.time()-t0:.0f}s; threshold on log10(stat) = {thr:.3f}")

    rows = []

    def score(tag, fd_label, ctx, truth, fd_per_seq):
        ar, c2, stat, pick_c2_val = run_predictors(pipe, ctx)
        pick_c2_speed = stat < thr
        E = {"ar8": np.abs(ar - truth) ** 2, "chronos2": np.abs(c2 - truth) ** 2}
        E["switch_speed"] = np.where(pick_c2_speed[:, None], E["chronos2"], E["ar8"])
        E["switch_selfval"] = np.where(pick_c2_val[:, None], E["chronos2"], E["ar8"])
        better_c2 = E["chronos2"].mean(1) < E["ar8"].mean(1)
        E["hindsight_per_seq"] = np.where(better_c2[:, None], E["chronos2"], E["ar8"])
        P = (np.abs(truth) ** 2).mean()
        res = {m: (db(e[:, 0].mean() / P), db(e.mean() / P)) for m, e in E.items()}
        # MMSE bound, averaged over the sequences' own Doppler values
        uniq = np.unique(fd_per_seq)
        if len(uniq) == 1:
            b = mmse_err(uniq[0], s2, range(1, H + 1))
            res["mmse_bound"] = (db(b[0]), db(b.mean()))
        else:
            B = np.array([mmse_err(f, s2, range(1, H + 1)) for f in fd_per_seq])
            res["mmse_bound"] = (db(B[:, 0].mean()), db(B.mean()))
        for m, (s1, sa) in res.items():
            rows.append((tag, fd_label, m, round(float(s1), 2), round(float(sa), 2)))
        frac = {"speed": pick_c2_speed.mean(), "selfval": pick_c2_val.mean(), "hindsight": better_c2.mean()}
        for k, v in frac.items():
            rows.append((tag, fd_label, f"frac_chronos2_{k}", round(float(v), 3), ""))
        return E, P, res, frac

    # --- fixed-speed grid -----------------------------------------------------
    rt = np.random.default_rng(seed_test)
    print("\nfixed speeds, NMSE dB (step 1 | mean of steps 1-8)")
    names = ["ar8", "chronos2", "switch_speed", "switch_selfval", "hindsight_per_seq", "mmse_bound"]
    print("fd*Ts   " + "  ".join(f"{n:>17s}" for n in names) + "   frac->C2 speed/selfval")
    for fd in GRID:
        ctx, truth, _ = make_set(np.full(n_grid, fd), rt)
        _, _, res, frac = score("grid", fd, ctx, truth, np.full(n_grid, fd))
        print(f"{fd:<7g} " + "  ".join(f"{res[n][0]:8.2f}|{res[n][1]:8.2f}" for n in names)
              + f"   {frac['speed']:.2f}/{frac['selfval']:.2f}")

    # --- mixed speeds ---------------------------------------------------------
    fd_mix = 10 ** rt.uniform(np.log10(GRID[0]), np.log10(GRID[-1]), n_mixed)
    ctx, truth, _ = make_set(fd_mix, rt)
    E, P, res, frac = score("mixed", "loguniform_0.005_0.2", ctx, truth, fd_mix)
    print("\nmixed speeds (log-uniform fd*Ts in [0.005, 0.2]), NMSE dB (step 1 | mean of steps 1-8)")
    for n in names:
        print(f"  {n:18s} {res[n][0]:8.2f} | {res[n][1]:8.2f}")
    print(f"  share of sequences sent to Chronos-2: speed {frac['speed']:.3f}, selfval {frac['selfval']:.3f}, hindsight {frac['hindsight']:.3f}")

    # paired bootstrap over sequences: switch minus each single predictor, dB, mean of steps 1-8
    rb = np.random.default_rng(seed_test + 1000)
    idx = rb.integers(0, n_mixed, (n_boot, n_mixed))
    per_seq = {m: e.mean(1) for m, e in E.items()}
    print("\npaired bootstrap, difference in dB on the mixed set (negative = first is better), 95% interval")
    for a, b in (("switch_speed", "ar8"), ("switch_speed", "chronos2"),
                 ("switch_selfval", "ar8"), ("switch_selfval", "chronos2"),
                 ("switch_speed", "switch_selfval"), ("chronos2", "ar8")):
        d = db(per_seq[a][idx].mean(1)) - db(per_seq[b][idx].mean(1))
        point = db(per_seq[a].mean()) - db(per_seq[b].mean())
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  {a:15s} minus {b:15s}: {point:6.2f}  [{lo:6.2f}, {hi:6.2f}]")
        rows.append(("mixed_bootstrap", f"{a}_minus_{b}", "diff_db_steps1to8", round(float(point), 2),
                     f"{lo:.2f};{hi:.2f}"))

    rows.append(("calibration", "threshold_log10_stat", "switch_speed", round(float(thr), 3), ""))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "fd_ts", "method", "nmse_db_step1_or_value", "nmse_db_steps1to8_or_interval"])
        w.writerows(rows)
    print(f"\ntotal {time.time()-t0:.0f}s; wrote {out_csv}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

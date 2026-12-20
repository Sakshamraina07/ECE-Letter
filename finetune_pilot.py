"""Pilot: fine-tune Chronos-2 on simulated fading, on CPU, and time it.

Training data: noisy Rayleigh/Jakes sequences (20 dB SNR), Doppler log-uniform
over the same range as the test grid, real and imaginary parts as one
two-variate series. Test data: the fixed-speed grid with a different seed.
Reports seconds per training step and step-1 / steps-1-to-8 NMSE before and
after fine-tuning, next to AR(8) and the linear MMSE bound.
"""
import csv
import importlib.util
import os
import time

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("switching", os.path.join(_here, "switching.py"))
sw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sw)

L, H, GRID, SNR_DB = sw.L, sw.H, sw.GRID, sw.SNR_DB


def make_train(n, n_t, seed):
    rng = np.random.default_rng(seed)
    fd = 10 ** rng.uniform(np.log10(GRID[0]), np.log10(GRID[-1]), n)
    h = sw.jakes_fading(fd, n_t, rng=rng)
    x, _ = sw.add_noise(h, SNR_DB, rng)
    return np.stack([x.real, x.imag], 1).astype(np.float32)      # (n, 2, n_t)


def make_test(n_per, seed):
    rng = np.random.default_rng(seed)
    sets = []
    for fd in GRID:
        ctx, truth, s2 = sw.make_set(np.full(n_per, fd), rng)
        sets.append((fd, ctx, truth, s2))
    return sets


def evaluate(pipe, sets):
    out = {}
    for fd, ctx, truth, _ in sets:
        e = np.abs(sw.predict_c2(pipe, ctx, H) - truth) ** 2
        P = (np.abs(truth) ** 2).mean()
        out[fd] = (sw.db(e[:, 0].mean() / P), sw.db(e.mean() / P))
    return out


def baselines(sets):
    out = {}
    for fd, ctx, truth, s2 in sets:
        e = np.abs(sw.predict_ar(ctx, H) - truth) ** 2
        P = (np.abs(truth) ** 2).mean()
        b = sw.mmse_err(fd, s2, range(1, H + 1))
        out[fd] = {"ar8": (sw.db(e[:, 0].mean() / P), sw.db(e.mean() / P)),
                   "mmse_bound": (sw.db(b[0]), sw.db(b.mean()))}
    return out


def time_steps(pipe, train, batch_size, n_steps, out_dir, mode="full", lr=1e-5):
    t0 = time.time()
    pipe.fit(train, prediction_length=H, context_length=L, min_past=L, finetune_mode=mode,
             learning_rate=lr, num_steps=n_steps, batch_size=batch_size, output_dir=out_dir,
             disable_tqdm=True, logging_steps=10 ** 6)
    return (time.time() - t0) / n_steps


def finetune(pipe, train, steps, batch_size, lr, out_dir, mode="full", log_every=50):
    t0 = time.time()
    ft = pipe.fit(train, prediction_length=H, context_length=L, min_past=L, finetune_mode=mode,
                  learning_rate=lr, num_steps=steps, batch_size=batch_size, output_dir=out_dir,
                  disable_tqdm=True, logging_steps=log_every)
    return ft, time.time() - t0


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fd_ts", "method", "nmse_db_step1", "nmse_db_steps1to8"])
        w.writerows(rows)

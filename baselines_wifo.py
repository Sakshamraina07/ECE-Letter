"""Task 03: classical predictors and Chronos-2 on WiFo's own test data.

    python baselines_wifo.py                 # everything that is not done yet, then the result files
    python baselines_wifo.py --summaries     # only (re)print the tables / write missing result files
    python baselines_wifo.py --selftest      # NumPy/torch-free checks of the predictors

Task: each sample of a WiFo test set is one user, an array T x antennas x subcarriers. Every
antenna-subcarrier pair is one complex time series of length T; the first half (8 or 12 samples) is
the history, the second half the future. The history is the noisy history that wifo_eval.py gave to
WiFo: same clean data, wifo_eval.noisy_blocks, same seed (wifo_eval.NOISE_SEED = 20261207). This is
checked per test set (first 16 samples compared with wifo_eval's own path, largest difference must be
0; and the per-sample future powers must equal those stored by wifo_eval for every sample used).

Predictors
    hold                 repeat the last history value
    ar_joint(p)          one complex AR(p) per sample, ridge least squares (ridge 1e-3) on all
                         antenna-subcarrier series of the sample together, rolled forward;
                         p = 1, 2, 4 for 8-sample histories, p = 1, 2, 4, 6 for 12-sample histories
    chronos2_zero_shot   switching.predict_c2: every series as a two-variate (real, imag) series,
                         median forecast, Chronos-2 from the copy in models/hf_cache (read only)

Error (same definition as wifo_eval.py): per sample and future step, squared error and power are
averaged over antennas and subcarriers; per-sample NMSE of a step = error / power of that step,
per-sample overall NMSE = mean error over steps / mean power over steps; a test-set value is the
mean over samples of the per-sample ratios. Targets: clean future (main) and noisy future.

Units (one test set and one stage each) run one at a time in a child process, are saved under
data/wifo/baselines/ and are skipped when present; the Chronos-2 unit saves every few samples and
continues where it stopped. The files in results/ are written once, at the end, and never
overwritten. Progress goes to baselines_wifo.log.

Memory: clean data are streamed from the HDF5 files in blocks (D17 is a MATLAB v5 file that cannot
be read sample by sample and is loaded as one float32 array, 131 MB). A unit starts when
MIN_FREE_MB is available and is stopped (own child process only) and redone when available memory
stays under GUARD_FREE_MB for GUARD_SECONDS, as in wifo_eval.py. The defaults are the values the
last, accepted Task 02 runs used on this laptop (600 MB and 100 MB).
"""
import argparse
import csv
import datetime
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import psutil

import wifo_eval as we

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
UNITS = os.path.join(ROOT, "data", "wifo", "baselines")
LOG = os.path.join(ROOT, "baselines_wifo.log")
STEP_CSV = os.path.join(RESULTS, "wifo_baselines_per_step.csv")
OVERALL_CSV = os.path.join(RESULTS, "wifo_baselines_overall.csv")
RUNS_CSV = os.path.join(RESULTS, "wifo_baselines_runs.csv")
TIMING_CSV = os.path.join(RESULTS, "wifo_baselines_chronos_timing.csv")
CHRONOS_SNAPSHOTS = os.path.join(ROOT, "models", "hf_cache", "hub", "models--amazon--chronos-2", "snapshots")

ORDER = we.ORDER                      # smallest file first
REPORT_ORDER = we.REPORT_ORDER
SEED = we.NOISE_SEED                  # 20261207, the seed of wifo_eval.py
RIDGE = 1e-3
AR_ORDERS = {8: (1, 2, 4), 12: (1, 2, 4, 6)}       # by history length
BLOCK = 16                            # samples per block for hold / AR
CHECK_SAMPLES = 16
TIME_SAMPLES = 2                      # Chronos-2 timing run
BUDGET_SECONDS = 3 * 3600.0           # Chronos-2 budget for all six test sets together
THREADS = int(os.environ.get("BASELINES_THREADS", 4))     # torch threads for Chronos-2 (see report)
MIN_FREE_MB = float(os.environ.get("WIFO_MIN_FREE_MB", 600.0))
GUARD_FREE_MB = float(os.environ.get("WIFO_GUARD_FREE_MB", 100.0))
GUARD_SECONDS = 20
POWER_RTOL = 1e-12                    # future powers against wifo_eval's record (float64 rounding)


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free_mb():
    return psutil.virtual_memory().available / 2**20


def peak_mb():
    mem = psutil.Process().memory_info()
    return getattr(mem, "peak_wset", mem.rss) / 2**20


def db(x):
    return 10.0 * np.log10(x)


# ----------------------------------------------------------------------------
# data: clean test set, streamed, in the layout of wifo_eval.load_clean
# ----------------------------------------------------------------------------
class CleanSource:
    """Clean CSI as float32 [n, 2, T, antennas, subcarriers], read block by block.

    Same values as wifo_eval.load_clean_file (same conversion, same block size for the mean square),
    without holding the test set in memory. Indexing with a slice of samples returns that block, so
    the object can be passed to wifo_eval.noisy_blocks in place of the whole array. `limit` shortens
    the set to its first `limit` samples (the noise of a sample does not depend on later samples).
    """

    def __init__(self, dataset, limit=None):
        self.dataset = dataset
        self.path = we.mat_path(dataset)
        self.streamed = we.is_hdf5(self.path)
        if self.streamed:
            import h5py
            self._file = h5py.File(self.path, "r")
            self._ds = self._file["X_val"]            # axes (subcarrier, antenna, T, n)
            k, a, t, n = self._ds.shape
            self._whole = None
            self._mean_sq = None
        else:                                         # MATLAB v5 (D17): no access by sample
            self._whole, self._mean_sq = we.load_clean_file(self.path)
            n, _, t, a, k = self._whole.shape
        self.n_total, self.T, self.A, self.K = n, t, a, k
        self.n = n if limit is None else min(n, limit)
        self.shape = (self.n, 2, t, a, k)
        if self._whole is not None and self.n < n:
            self._whole = self._whole[:self.n].copy()  # keep only what is used

    def _read(self, i, j):
        blk = self._ds[..., i:j]
        out = np.empty((j - i, 2, self.T, self.A, self.K), dtype=np.float32)
        for c, name in enumerate(("real", "imag")):
            out[:, c] = np.transpose(blk[name], (3, 2, 1, 0)).astype(np.float32)
        return out

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("CleanSource is indexed with a plain slice of samples")
        i = key.start or 0
        j = self.n if key.stop is None else min(key.stop, self.n)
        if self._whole is not None:
            return self._whole[i:j]
        return self._read(i, j)

    def mean_square(self):
        """mean(x**2) over the WHOLE test set, summed exactly as in wifo_eval.load_clean_file."""
        if self._mean_sq is None:
            sq = 0.0
            for i in range(0, self.n_total, we.READ_BLOCK):
                blk = self._ds[..., i:i + we.READ_BLOCK]
                for name in ("real", "imag"):
                    part32 = np.transpose(blk[name], (3, 2, 1, 0)).astype(np.float32)
                    sq += float(np.sum(part32.astype(np.float64) ** 2))
            self._mean_sq = sq / (self.n_total * 2 * self.T * self.A * self.K)
        return self._mean_sq

    def close(self):
        if self.streamed:
            self._file.close()


def history_len(T):
    t_tok = T // we.T_PATCH
    return int(t_tok * (1 - we.MASK_RATIO)) * we.T_PATCH


def recorded_wifo(dataset):
    """Per-sample rows written by wifo_eval.py for this test set."""
    with open(we.per_sample_csv(dataset), newline="") as f:
        return list(csv.DictReader(f))


def recorded_mean_square(dataset):
    with open(we.RUNS_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == dataset:
                return float(r["mean_square"])
    raise RuntimeError(f"STOP: {dataset} is not in {we.RUNS_CSV}")


# ----------------------------------------------------------------------------
# predictors; x is the noisy history as complex [b, S, L] (S = antennas * subcarriers)
# ----------------------------------------------------------------------------
def to_series(part):
    """[b, 2, t, A, K] real/imag -> complex128 [b, A*K, t]"""
    z = part[:, 0].astype(np.float64) + 1j * part[:, 1].astype(np.float64)       # [b, t, A, K]
    b, t, a, k = z.shape
    return z.transpose(0, 2, 3, 1).reshape(b, a * k, t)


def from_series(pred, a, k):
    """complex [b, A*K, t] -> float64 [b, 2, t, A, K]"""
    b, _, t = pred.shape
    z = pred.reshape(b, a, k, t).transpose(0, 3, 1, 2)
    return np.stack([z.real, z.imag], axis=1)


def predict_hold(x, horizon):
    return np.repeat(x[:, :, -1:], horizon, axis=2)


def predict_ar_joint(x, horizon, p, ridge=RIDGE):
    """One complex AR(p) per sample, fitted on all its series together; same conventions as
    switching.predict_ar (x[t] ~ sum_k w[k] x[t-p+k], normal equations plus ridge * I)."""
    b, s, L = x.shape
    idx = np.arange(p)[None, :] + np.arange(L - p)[:, None]                      # [L-p, p]
    A = x[:, :, idx].reshape(b, s * (L - p), p)
    y = x[:, :, p:].reshape(b, s * (L - p))
    G = np.einsum("bnp,bnq->bpq", A.conj(), A) + ridge * np.eye(p)
    r = np.einsum("bnp,bn->bp", A.conj(), y)
    w = np.linalg.solve(G, r[..., None])[..., 0]                                 # [b, p]
    buf = x[:, :, -p:].copy()
    out = np.empty((b, s, horizon), dtype=complex)
    for h in range(horizon):
        nxt = np.einsum("bsp,bp->bs", buf, w)
        out[:, :, h] = nxt
        buf = np.concatenate([buf[:, :, 1:], nxt[:, :, None]], axis=2)
    return out


def score(pred, clean_fut, noisy_fut):
    """Error and power per sample and step, as in wifo_eval.run_dataset. Arrays [b, 2, fut, A, K]."""
    p = pred.astype(np.float64)
    e_n = ((p - noisy_fut) ** 2).sum(axis=1).mean(axis=(2, 3))                   # [b, fut]
    e_c = ((p - clean_fut) ** 2).sum(axis=1).mean(axis=(2, 3))
    p_n = (noisy_fut.astype(np.float64) ** 2).sum(axis=1).mean(axis=(2, 3))
    p_c = (clean_fut.astype(np.float64) ** 2).sum(axis=1).mean(axis=(2, 3))
    return e_n, e_c, p_n, p_c


def selftest():
    """ar_joint on a sample with a single series must equal switching.predict_ar on that series;
    hold and the series reshaping are checked on small arrays. Seed 7."""
    rng = np.random.default_rng(7)
    part = rng.standard_normal((3, 2, 12, 2, 5)).astype(np.float32)
    x = to_series(part)
    back = from_series(x, 2, 5)
    assert np.array_equal(back, part.astype(np.float64)), "series reshaping is not invertible"
    assert np.array_equal(x[1, 2 * 5 - 1], part[1, 0, :, 1, 4] + 1j * part[1, 1, :, 1, 4].astype(np.float64))
    assert np.array_equal(predict_hold(x, 4)[:, :, 2], x[:, :, -1])
    import switching
    worst = 0.0
    for L, orders in ((8, (1, 2, 4)), (12, (1, 2, 4, 6))):
        ctx = rng.standard_normal((5, L)) + 1j * rng.standard_normal((5, L))
        for p in orders:
            ref = switching.predict_ar(ctx, L, p=p, ridge=RIDGE)                  # one model per series
            got = predict_ar_joint(ctx[:, None, :], L, p)[:, 0]                   # one series per sample
            worst = max(worst, float(np.abs(ref - got).max() / np.abs(ref).max()))
    print(f"selftest: ar_joint with one series per sample against switching.predict_ar, "
          f"largest relative difference {worst:.3g}")
    assert worst < 1e-9
    # joint fit: two series that follow the same AR(1) give its coefficient
    c = 0.9 * np.exp(0.3j)
    s = np.stack([c ** np.arange(8), 2j * c ** np.arange(8)])[None]
    assert np.abs(predict_ar_joint(s, 2, 1, ridge=0.0)[0, :, 0] - s[0, :, -1] * c).max() < 1e-12
    print("selftest passed")
    return 0


# ----------------------------------------------------------------------------
# unit files
# ----------------------------------------------------------------------------
def unit_path(dataset, stage):
    return os.path.join(UNITS, f"{dataset}_{stage}.npz")


def timing_path(dataset):
    return os.path.join(UNITS, f"{dataset}_chronos_timing.json")


def subset_path():
    return os.path.join(UNITS, "chronos_subset.json")


def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def check_powers(dataset, start, p_n, p_c, rows):
    """Future power per sample and step must equal what wifo_eval stored for the same samples."""
    fut = p_n.shape[1]
    worst = 0.0
    for j in range(p_n.shape[0]):
        r = rows[start + j]
        for s in range(fut):
            for mine, name in ((p_n, "pow_noisy"), (p_c, "pow_clean")):
                ref = float(r[f"{name}_step{s + 1}"])
                worst = max(worst, abs(mine[j, s] - ref) / ref)
    if worst > POWER_RTOL:                           # rounding of a float64 mean only
        raise RuntimeError(f"STOP: {dataset}: future power differs from wifo_eval's record (largest relative "
                           f"difference {worst:.3g}); the noisy data are not the same")
    return worst


# ----------------------------------------------------------------------------
# stage: hold and ar_joint on all samples (NumPy only), with the input check
# ----------------------------------------------------------------------------
def stage_classical(dataset):
    out = unit_path(dataset, "classical")
    if os.path.exists(out):
        log(f"{dataset}: classical unit exists, nothing to do")
        return 0
    we.check_noise_blocking()
    t0 = time.time()
    src = CleanSource(dataset)
    n, T, A, K = src.n, src.T, src.A, src.K
    keep = history_len(T)
    fut = T - keep
    mean_sq = src.mean_square()
    rec = recorded_mean_square(dataset)
    if mean_sq != rec:
        raise RuntimeError(f"STOP: {dataset}: mean square {mean_sq!r} differs from wifo_eval's {rec!r}")
    log(f"{dataset}: {n} samples, T {T} (history {keep}, future {fut}), {A} antennas x {K} subcarriers "
        f"= {A * K} series per sample; {'streamed' if src.streamed else 'loaded whole (MATLAB v5)'}; "
        f"mean(x^2) {mean_sq:.6g} equals wifo_eval's record; noise std {we.noise_std(mean_sq):.6g}; seed {SEED}")

    # the noisy input of wifo_eval.py, by its own path, for the first samples
    x_ref, mean_sq_ref = we.load_clean(dataset)
    _, clean_ref, noisy_ref = next(we.noisy_blocks(x_ref, mean_sq_ref, SEED, we.BATCH))
    _, clean_mine, noisy_mine = next(we.noisy_blocks(src, mean_sq, SEED, CHECK_SAMPLES))
    d_noisy = float(np.abs(noisy_mine.astype(np.float64) - noisy_ref[:CHECK_SAMPLES]).max())
    d_clean = float(np.abs(clean_mine.astype(np.float64) - clean_ref[:CHECK_SAMPLES]).max())
    log(f"{dataset}: first {CHECK_SAMPLES} samples against wifo_eval.load_clean + wifo_eval.noisy_blocks "
        f"(batch {we.BATCH}): largest difference of the noisy input {d_noisy:g}, of the clean data {d_clean:g}")
    if d_noisy != 0.0 or d_clean != 0.0 or mean_sq_ref != mean_sq:
        raise RuntimeError(f"STOP: {dataset}: the noisy input is not identical to wifo_eval's")
    del x_ref, clean_ref, noisy_ref

    rows = recorded_wifo(dataset)
    methods = [("hold", 0)] + [("ar_joint", p) for p in AR_ORDERS[keep]]
    acc = {m: {k: [] for k in ("e_n", "e_c")} for m in methods}
    pows = {"p_n": [], "p_c": []}
    seconds = {m: 0.0 for m in methods}
    last_note = time.time()
    worst_pow = 0.0
    for i, clean, noisy in we.noisy_blocks(src, mean_sq, SEED, BLOCK):
        x = to_series(noisy[:, :, :keep])
        cf, nf = clean[:, :, keep:], noisy[:, :, keep:]
        for m in methods:
            t1 = time.perf_counter()
            pred = predict_hold(x, fut) if m[0] == "hold" else predict_ar_joint(x, fut, m[1])
            seconds[m] += time.perf_counter() - t1
            e_n, e_c, p_n, p_c = score(from_series(pred, A, K), cf, nf)
            acc[m]["e_n"].append(e_n)
            acc[m]["e_c"].append(e_c)
        worst_pow = max(worst_pow, check_powers(dataset, i, p_n, p_c, rows))
        pows["p_n"].append(p_n)
        pows["p_c"].append(p_c)
        if time.time() - last_note >= 120:
            log(f"{dataset}: classical {i + clean.shape[0]}/{n} samples, process "
                f"{psutil.Process().memory_info().rss / 2**20:.0f} MB, system free {free_mb():.0f} MB")
            last_note = time.time()
    src.close()
    arrays = {"pow_noisy": np.concatenate(pows["p_n"]), "pow_clean": np.concatenate(pows["p_c"]),
              "methods": np.array([f"{m[0]}:{m[1]}" for m in methods]),
              "seconds": np.array([seconds[m] for m in methods]),
              "meta": np.array(json.dumps(dict(dataset=dataset, n=n, T=T, A=A, K=K, history_len=keep,
                                               future_len=fut, seed=SEED, mean_square=mean_sq,
                                               input_check_max_abs_diff=d_noisy, streamed=bool(src.streamed),
                                               total_seconds=time.time() - t0, peak_rss_mb=peak_mb())))}
    for m in methods:
        arrays[f"err_noisy_{m[0]}_{m[1]}"] = np.concatenate(acc[m]["e_n"])
        arrays[f"err_clean_{m[0]}_{m[1]}"] = np.concatenate(acc[m]["e_c"])
    save_npz(out, **arrays)
    for m in methods:
        e, pw = arrays[f"err_clean_{m[0]}_{m[1]}"], arrays["pow_clean"]
        log(f"{dataset}: {m[0]}{'' if m[0] == 'hold' else f'(p={m[1]})':8s} clean-target NMSE "
            f"{float((e.mean(1) / pw.mean(1)).mean()):.6f}, {seconds[m]:.1f} s")
    log(f"{dataset}: classical unit saved; future powers against wifo_eval's record for all {n} samples: "
        f"largest relative difference {worst_pow:.3g}; "
        f"{time.time() - t0:.0f} s, peak {peak_mb():.0f} MB")
    return 0


# ----------------------------------------------------------------------------
# stages: Chronos-2 timing and Chronos-2 on the first N samples
# ----------------------------------------------------------------------------
def load_chronos():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    torch.set_num_threads(THREADS)
    import switching
    from chronos import Chronos2Pipeline
    snaps = sorted(glob.glob(os.path.join(CHRONOS_SNAPSHOTS, "*")))
    if len(snaps) != 1:
        raise RuntimeError(f"STOP: expected one Chronos-2 snapshot in {CHRONOS_SNAPSHOTS}, found {len(snaps)}")
    t0 = time.time()
    pipe = Chronos2Pipeline.from_pretrained(snaps[0], device_map="cpu")
    return pipe, switching, torch, os.path.basename(snaps[0]), time.time() - t0


def chronos_block(pipe, switching, torch, noisy, keep, fut, A, K):
    x = to_series(noisy[:, :, :keep])                                            # [b, S, keep]
    b, s, _ = x.shape
    with torch.inference_mode():
        pred = switching.predict_c2(pipe, x.reshape(b * s, keep), fut)            # [b*S, fut] complex
    return from_series(pred.reshape(b, s, fut), A, K)


def stage_time(dataset):
    out = timing_path(dataset)
    if os.path.exists(out):
        log(f"{dataset}: timing exists, nothing to do")
        return 0
    src = CleanSource(dataset, limit=TIME_SAMPLES)
    keep = history_len(src.T)
    fut = src.T - keep
    mean_sq = recorded_mean_square(dataset)          # checked against the data in the classical stage
    pipe, switching, torch, snap, load_s = load_chronos()
    per_sample = []
    for i, clean, noisy in we.noisy_blocks(src, mean_sq, SEED, 1):
        if i == 0:                                   # warm-up on a few series, not timed
            chronos_block(pipe, switching, torch, noisy[:, :, :, :1, :8], keep, fut, 1, 8)
        t1 = time.perf_counter()
        chronos_block(pipe, switching, torch, noisy, keep, fut, src.A, src.K)
        per_sample.append(time.perf_counter() - t1)
    src.close()
    t = float(np.mean(per_sample))
    info = dict(dataset=dataset, n_timed=len(per_sample), series_per_sample=src.A * src.K, history_len=keep,
                future_len=fut, seconds_per_sample=t, seconds_each=per_sample, model_load_seconds=load_s,
                projected_seconds_1000=1000 * t, threads=torch.get_num_threads(), snapshot=snap,
                peak_rss_mb=peak_mb())
    os.makedirs(UNITS, exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(info, f, indent=1)
    os.replace(out + ".tmp", out)
    log(f"{dataset}: Chronos-2 timing on {len(per_sample)} samples ({src.A * src.K} series each, history {keep}, "
        f"horizon {fut}): {t:.2f} s per sample ({', '.join(f'{v:.2f}' for v in per_sample)}); projected for "
        f"1000 samples {1000 * t / 3600:.2f} h; model load {load_s:.0f} s; threads {torch.get_num_threads()}; "
        f"peak {peak_mb():.0f} MB")
    return 0


def stage_chronos(dataset, n_use):
    out = unit_path(dataset, "chronos2")
    done, state = 0, None
    if os.path.exists(out):
        with np.load(out, allow_pickle=False) as f:          # closed again, so the file can be replaced on Windows
            state = {k: f[k].copy() for k in f.files}
        done = int(state["err_clean"].shape[0])
        if done >= n_use:
            log(f"{dataset}: Chronos-2 unit has {done} samples, nothing to do")
            return 0
    src = CleanSource(dataset, limit=n_use)
    keep = history_len(src.T)
    fut = src.T - keep
    mean_sq = recorded_mean_square(dataset)
    rows = recorded_wifo(dataset)
    pipe, switching, torch, snap, load_s = load_chronos()
    log(f"{dataset}: Chronos-2 zero-shot on the first {n_use} samples ({src.A * src.K} series each), "
        f"resuming at {done}; snapshot {snap}, threads {torch.get_num_threads()}, model load {load_s:.0f} s, "
        f"process {psutil.Process().memory_info().rss / 2**20:.0f} MB, system free {free_mb():.0f} MB")
    keys = ("err_noisy", "err_clean", "pow_noisy", "pow_clean")
    acc = {k: ([state[k]] if state is not None else []) for k in keys}
    seconds = float(state["seconds"]) if state is not None else 0.0

    def save():
        save_npz(out, seconds=np.array(seconds), threads=np.array(torch.get_num_threads()),
                 snapshot=np.array(snap), peak_rss_mb=np.array(peak_mb()),
                 **{k: np.concatenate(acc[k]) for k in keys})

    last_save = last_note = time.time()
    for i, clean, noisy in we.noisy_blocks(src, mean_sq, SEED, 1):
        if i < done:                                 # the noise of the skipped samples is still drawn
            continue
        t1 = time.perf_counter()
        pred = chronos_block(pipe, switching, torch, noisy, keep, fut, src.A, src.K)
        seconds += time.perf_counter() - t1
        e_n, e_c, p_n, p_c = score(pred, clean[:, :, keep:], noisy[:, :, keep:])
        check_powers(dataset, i, p_n, p_c, rows)
        for k, v in zip(keys, (e_n, e_c, p_n, p_c)):
            acc[k].append(v)
        if time.time() - last_save >= 60 or i + 1 == n_use:
            save()
            last_save = time.time()
        if time.time() - last_note >= 300:
            log(f"{dataset}: Chronos-2 {i + 1}/{n_use} samples, {seconds / (i + 1):.2f} s per sample, process "
                f"{psutil.Process().memory_info().rss / 2**20:.0f} MB, system free {free_mb():.0f} MB")
            last_note = time.time()
    src.close()
    e, pw = np.concatenate(acc["err_clean"]), np.concatenate(acc["pow_clean"])
    log(f"{dataset}: Chronos-2 unit saved, {e.shape[0]} samples, clean-target NMSE "
        f"{float((e.mean(1) / pw.mean(1)).mean()):.6f}, {seconds:.0f} s of prediction, peak {peak_mb():.0f} MB")
    return 0


# ----------------------------------------------------------------------------
# result files and tables
# ----------------------------------------------------------------------------
def load_methods(dataset, n_chronos):
    """{(method, p): dict(err_noisy, err_clean [n, fut], seconds)} plus powers, for one test set."""
    c = np.load(unit_path(dataset, "classical"), allow_pickle=False)
    meta = json.loads(str(c["meta"]))
    pw = {"noisy": c["pow_noisy"], "clean": c["pow_clean"]}
    out = {}
    rows = recorded_wifo(dataset)
    fut = meta["future_len"]
    wifo = {t: np.array([[float(r[f"err_{t}_step{s + 1}"]) for s in range(fut)] for r in rows]) for t in ("noisy", "clean")}
    for t in ("noisy", "clean"):                     # same powers in both records
        rec = np.array([[float(r[f"pow_{t}_step{s + 1}"]) for s in range(fut)] for r in rows])
        if not np.allclose(rec, pw[t], rtol=POWER_RTOL, atol=0.0):
            raise RuntimeError(f"STOP: {dataset}: powers differ from wifo_eval's record")
    out[("wifo", "")] = dict(noisy=wifo["noisy"], clean=wifo["clean"], seconds=None)
    for name, sec in zip(c["methods"], c["seconds"]):
        m, p = str(name).split(":")
        out[(m, "" if m == "hold" else int(p))] = dict(noisy=c[f"err_noisy_{m}_{p}"], clean=c[f"err_clean_{m}_{p}"],
                                                       seconds=float(sec))
    ch = np.load(unit_path(dataset, "chronos2"), allow_pickle=False)
    if ch["err_clean"].shape[0] < n_chronos:
        raise RuntimeError(f"STOP: {dataset}: Chronos-2 unit has only {ch['err_clean'].shape[0]} samples")
    for t in ("noisy", "clean"):
        if not np.allclose(ch[f"pow_{t}"][:n_chronos], pw[t][:n_chronos], rtol=POWER_RTOL, atol=0.0):
            raise RuntimeError(f"STOP: {dataset}: Chronos-2 unit was not scored on the same data")
    out[("chronos2_zero_shot", "")] = dict(noisy=ch["err_noisy"][:n_chronos], clean=ch["err_clean"][:n_chronos],
                                           seconds=float(ch["seconds"]), threads=int(ch["threads"]),
                                           snapshot=str(ch["snapshot"]), peak=float(ch["peak_rss_mb"]))
    return meta, pw, out


def nmse_values(err, pw, n):
    """Per-sample ratios for the first n samples: per step [n, fut] and overall [n]."""
    e, p = err[:n], pw[:n]
    return e / p, e.mean(axis=1) / p.mean(axis=1)


def write_new(path, header, rows):
    if os.path.exists(path):
        print(f"{path} exists, not overwritten")
        return
    with open(path + ".part", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".part", path)
    print("wrote", path)


def summaries():
    with open(subset_path()) as f:
        subset = json.load(f)
    n_sub = int(subset["n_samples"])
    step_rows, overall_rows, run_rows, timing_rows = [], [], [], []
    tables = []
    for d in REPORT_ORDER:
        meta, pw, methods = load_methods(d, n_sub)
        n_all, fut = meta["n"], meta["future_len"]
        sizes = [n_all] if n_sub == n_all else [n_all, n_sub]
        per_sample_rows = []
        table = {}
        for key, val in methods.items():
            m, p = key
            for n in sizes:
                if val["clean"].shape[0] < n:        # Chronos-2 exists on the subset only
                    continue
                for t in ("clean", "noisy"):
                    step, overall = nmse_values(val[t], pw[t], n)
                    for s in range(fut):
                        step_rows.append([d, m, p, n, s + 1, t, repr(float(step[:, s].mean()))])
                    v = float(overall.mean())
                    overall_rows.append([d, m, p, n, t, repr(v), f"{db(v):.3f}"])
                    if t == "clean":
                        table[(m, p, n)] = (float(step[:, 0].mean()), float(step[:, -1].mean()), v)
            if m == "wifo":
                continue
            n = val["clean"].shape[0]
            sn, on = nmse_values(val["noisy"], pw["noisy"], n)
            sc, oc = nmse_values(val["clean"], pw["clean"], n)
            for j in range(n):
                row = [d, j, m, p, SEED, meta["history_len"], fut, repr(float(on[j])), repr(float(oc[j]))]
                for arr in (sn, sc, val["noisy"], val["clean"], pw["noisy"], pw["clean"]):
                    row += [repr(float(x)) for x in arr[j]]
                per_sample_rows.append(row)
            run_rows.append([d, m, p, n, f"{val['seconds']:.1f}", f"{val['seconds'] / n:.4f}",
                             val.get("threads", "numpy"), meta["A"] * meta["K"], meta["history_len"], fut,
                             f"{val['peak']:.0f}" if "peak" in val else f"{meta['peak_rss_mb']:.0f}"])
        header = ["dataset", "sample", "method", "p", "noise_seed", "history_len", "future_len", "nmse_noisy", "nmse_clean"]
        for name in ("nmse_noisy", "nmse_clean", "err_noisy", "err_clean", "pow_noisy", "pow_clean"):
            header += [f"{name}_step{s + 1}" for s in range(fut)]
        write_new(os.path.join(RESULTS, f"wifo_baselines_per_sample_{d}.csv"), header, per_sample_rows)
        with open(timing_path(d)) as f:
            tm = json.load(f)
        timing_rows.append([d, tm["n_timed"], tm["series_per_sample"], f"{tm['seconds_per_sample']:.3f}",
                            f"{tm['projected_seconds_1000']:.0f}", tm["threads"], f"{tm['model_load_seconds']:.1f}",
                            f"{tm['peak_rss_mb']:.0f}", n_sub])
        tables.append((d, meta, table, sizes))
    write_new(STEP_CSV, ["dataset", "method", "p", "n_samples", "future_step", "target", "nmse"], step_rows)
    write_new(OVERALL_CSV, ["dataset", "method", "p", "n_samples", "target", "nmse", "nmse_db"], overall_rows)
    write_new(RUNS_CSV, ["dataset", "method", "p", "n_samples", "seconds", "seconds_per_sample", "threads",
                         "series_per_sample", "history_len", "future_len", "peak_rss_mb_of_unit"], run_rows)
    write_new(TIMING_CSV, ["dataset", "n_timed", "series_per_sample", "seconds_per_sample", "projected_seconds_1000",
                           "threads", "model_load_seconds", "peak_rss_mb", "n_samples_chosen"], timing_rows)

    print(f"\nChronos-2 subset: first {n_sub} samples of every test set "
          f"(projected time for all 1000 samples of all six sets: {subset['projected_hours_all']:.1f} h; "
          f"budget {BUDGET_SECONDS / 3600:.0f} h)")
    print("NMSE in dB against the clean future; 'best ar_joint' = the order p with the lowest overall "
          "NMSE on the same samples, CHOSEN ON TEST DATA")
    for d, meta, table, sizes in tables:
        for n in sizes[::-1]:
            print(f"\n{d}: history {meta['history_len']}, future {meta['future_len']}, {meta['A'] * meta['K']} series "
                  f"per sample, first {n} samples")
            print(f"  {'method':26s} {'step 1':>9s} {'last step':>10s} {'overall':>9s}")
            ar = {p: table[("ar_joint", p, n)] for p in AR_ORDERS[meta["history_len"]]}
            best = min(ar, key=lambda p: ar[p][2])
            lines = [("wifo", table[("wifo", "", n)]), ("hold", table[("hold", "", n)])]
            lines += [(f"ar_joint p={p}" + (" (best, on test)" if p == best else ""), ar[p]) for p in ar]
            if ("chronos2_zero_shot", "", n) in table:
                lines.append(("chronos2_zero_shot", table[("chronos2_zero_shot", "", n)]))
            for name, v in lines:
                print(f"  {name:26s} {db(v[0]):9.2f} {db(v[1]):10.2f} {db(v[2]):9.2f}")
    return 0


# ----------------------------------------------------------------------------
# all units, one child process at a time
# ----------------------------------------------------------------------------
def wait_for_memory():
    t0, last_note, low = time.time(), 0.0, None
    while True:
        m = free_mb()
        if m >= MIN_FREE_MB:
            time.sleep(10)                                   # ask twice, 10 s apart
            m = free_mb()
            if m >= MIN_FREE_MB:
                return time.time() - t0, m
        low = m if low is None else min(low, m)
        if time.time() - last_note >= 600:
            log(f"waiting for memory: {m:.0f} MB free, need {MIN_FREE_MB:.0f} MB "
                f"(waited {(time.time() - t0) / 60:.0f} min, lowest seen {low:.0f} MB)")
            last_note = time.time()
        time.sleep(30)


def run_child(dataset, stage, extra=()):
    while True:
        waited, free = wait_for_memory()
        log(f"{dataset}: starting stage {stage}, {free:.0f} MB free (waited {waited / 60:.1f} min, "
            f"start threshold {MIN_FREE_MB:.0f} MB, guard {GUARD_FREE_MB:.0f} MB)")
        child = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--stage", stage,
                                  "--dataset", dataset, *extra], cwd=ROOT)
        low_since, stopped = None, False
        while child.poll() is None:
            m = free_mb()
            low_since = (low_since or time.time()) if m < GUARD_FREE_MB else None
            if low_since and time.time() - low_since >= GUARD_SECONDS:
                child.kill()                                 # only the child started above
                child.wait()
                stopped = True
                log(f"{dataset}: stopped own run (pid {child.pid}): system free {m:.0f} MB, under "
                    f"{GUARD_FREE_MB:.0f} MB for {GUARD_SECONDS} s; will wait for memory and redo it")
                break
            time.sleep(1.0)
        if not stopped:
            return child.returncode
        time.sleep(60)


def choose_subset():
    if os.path.exists(subset_path()):
        with open(subset_path()) as f:
            return json.load(f)
    tm = {}
    for d in ORDER:
        with open(timing_path(d)) as f:
            tm[d] = json.load(f)
    per_set = sum(t["seconds_per_sample"] for t in tm.values())          # one sample of every test set
    load = sum(t["model_load_seconds"] for t in tm.values())
    all_hours = 1000 * per_set / 3600
    n = 1000 if 1000 * per_set + load <= BUDGET_SECONDS else int((BUDGET_SECONDS - load) // per_set)
    info = dict(n_samples=n, seconds_per_sample_set=per_set, projected_hours_all=all_hours,
                projected_hours_subset=(n * per_set + load) / 3600, budget_hours=BUDGET_SECONDS / 3600,
                threads=THREADS, rule="first n samples of every test set; n = floor((budget - model loads) / "
                                      "seconds for one sample of each of the six test sets)")
    with open(subset_path() + ".tmp", "w") as f:
        json.dump(info, f, indent=1)
    os.replace(subset_path() + ".tmp", subset_path())
    log(f"Chronos-2 projected time for all 1000 samples of the six test sets: {all_hours:.1f} h; "
        f"budget {BUDGET_SECONDS / 3600:.0f} h -> first {n} samples of every test set "
        f"(projected {info['projected_hours_subset']:.2f} h)")
    return info


def main_all():
    os.makedirs(UNITS, exist_ok=True)
    for stage, exists in (("classical", lambda d: os.path.exists(unit_path(d, "classical"))),
                          ("time", lambda d: os.path.exists(timing_path(d)))):
        for d in ORDER:
            if exists(d):
                log(f"{d}: stage {stage} already done, skipped")
                continue
            rc = run_child(d, stage)
            if rc != 0:
                log(f"STOP: {d} stage {stage} failed with exit code {rc}")
                return 1
    n = int(choose_subset()["n_samples"])
    for d in ORDER:
        p = unit_path(d, "chronos2")
        if os.path.exists(p) and np.load(p, allow_pickle=False)["err_clean"].shape[0] >= n:
            log(f"{d}: stage chronos already done, skipped")
            continue
        rc = run_child(d, "chronos", ("--n", str(n)))
        if rc != 0:
            log(f"STOP: {d} stage chronos failed with exit code {rc}")
            return 1
    rc = summaries()
    log("baselines_wifo finished")
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("classical", "time", "chronos"), default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--summaries", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.summaries:
        sys.exit(summaries())
    if a.stage == "classical":
        sys.exit(stage_classical(a.dataset))
    if a.stage == "time":
        sys.exit(stage_time(a.dataset))
    if a.stage == "chronos":
        sys.exit(stage_chronos(a.dataset, a.n))
    sys.exit(main_all())

"""Task 04, part A: classical predictors against WiFo on WiFo's test data, without choosing on test data.

    python fair_wifo.py                # units that are missing, then result files and tables
    python fair_wifo.py --summaries    # only the result files / tables
    python fair_wifo.py --selftest

Data, noisy history, error definition: exactly as in baselines_wifo.py / wifo_eval.py (noise seed
20261207; per-sample NMSE of a step = error / power of that step, both averaged over antennas and
subcarriers; per-sample overall NMSE = mean error over steps / mean power over steps; a value for a
set of samples is the mean of the per-sample ratios). WiFo's errors are read from
results/wifo_eval_per_sample_<dataset>.csv (Task 02).

Split: samples 1-500 of each test set = selection half, samples 501-1000 = test half.

Predictors (NumPy only, one model per sample, fitted on that sample's own noisy history, all
antenna-subcarrier series of the sample together, ridge 1e-3):
    ar_joint(p)    baselines_wifo.predict_ar_joint: AR(p), rolled forward.
    direct_ar(p)   for each future step k a separate regression from the last p history values to
                   the value k steps ahead; no recursion. Inside a history of length L there are
                   L - p - k + 1 training pairs per series. For k > L - p there is none: the ridge
                   solution with no equations is the zero vector, so the prediction is 0 and the
                   NMSE of that step is exactly 1 (0 dB). The number of pairs is written to the
                   per-step file.
Order p: candidates 1, 2, 4, 6 for 12-sample histories and 1, 2, 4 for 8-sample histories.
    p_rule = selected_first_half : the p with the lowest overall clean-target NMSE on the selection half
    p_rule = fixed_half_history  : p = history_len / 2 for every test set
    p_rule = grid                : every candidate, for reference
per_horizon_switch (and per_horizon_switch_direct): for each future step, WiFo or the classical
predictor (ar_joint, resp. direct_ar, with the selected p), whichever had the lower clean-target
NMSE of that step on the selection half; scored on the test half.

Paired bootstrap on the test half: 2000 resamples of the 500 samples (the same resampled samples
for the method and for WiFo), seed 1234, 95 % interval (2.5 and 97.5 percentiles) of
NMSE_dB(method) - NMSE_dB(WiFo) at step 1, at the last step and overall, clean target.

Units (one test set each) run one at a time in a child process under the memory safeguard of
baselines_wifo.py, are saved under data/wifo/fair/ and skipped when present. Files in results/ are
written once and never overwritten. Log: fair_wifo.log.
"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import psutil

import baselines_wifo as bw
import wifo_eval as we

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
UNITS = os.path.join(ROOT, "data", "wifo", "fair")
LOG = os.path.join(ROOT, "fair_wifo.log")
STEP_CSV = os.path.join(RESULTS, "wifo_fair_per_step.csv")
OVERALL_CSV = os.path.join(RESULTS, "wifo_fair_overall.csv")
BOOT_CSV = os.path.join(RESULTS, "wifo_fair_bootstrap.csv")

ORDER = we.ORDER
REPORT_ORDER = we.REPORT_ORDER
SEED = we.NOISE_SEED
RIDGE = bw.RIDGE
ORDERS = bw.AR_ORDERS                 # {8: (1, 2, 4), 12: (1, 2, 4, 6)}
FAMILIES = ("ar_joint", "direct_ar")
N_SELECT = 500                        # samples 1-500 select, 501-1000 test
N_BOOT = 2000
BOOT_SEED = 1234
BLOCK = 16


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def db(x):
    return 10.0 * np.log10(x)


# ----------------------------------------------------------------------------
# direct_ar
# ----------------------------------------------------------------------------
def n_pairs(L, p, k):
    """Training pairs per series for step k (1-based) inside a history of length L."""
    return max(L - p - k + 1, 0)


def predict_direct_ar(x, horizon, p, ridge=RIDGE):
    """x: noisy history, complex [b, S, L]. One regression per sample and step, all S series together:
    x[t + k] ~ sum_j w_k[j] x[t - p + 1 + j]  for every t with both sides inside the history."""
    b, s, L = x.shape
    out = np.zeros((b, s, horizon), dtype=complex)
    last = x[:, :, -p:]
    for k in range(1, horizon + 1):
        m = n_pairs(L, p, k)
        if m == 0:                    # no equations: the ridge solution is w = 0, the prediction 0
            continue
        idx = np.arange(p)[None, :] + np.arange(m)[:, None]                      # [m, p]
        A = x[:, :, idx].reshape(b, s * m, p)
        y = x[:, :, p - 1 + k:p - 1 + k + m].reshape(b, s * m)
        G = np.einsum("bnp,bnq->bpq", A.conj(), A) + ridge * np.eye(p)
        r = np.einsum("bnp,bn->bp", A.conj(), y)
        w = np.linalg.solve(G, r[..., None])[..., 0]
        out[:, :, k - 1] = np.einsum("bsp,bp->bs", last, w)
    return out


def selftest():
    """Seed 3. Step 1 of direct_ar is the same regression as ar_joint; on noiseless AR(1) data every
    step with training pairs is exact; steps without pairs are 0; brute-force check of one (p, k)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((4, 6, 12)) + 1j * rng.standard_normal((4, 6, 12))
    for p in (1, 2, 4, 6):
        d = predict_direct_ar(x, 12, p)
        a = bw.predict_ar_joint(x, 12, p)
        assert np.abs(d[:, :, 0] - a[:, :, 0]).max() < 1e-10, "step 1 differs from ar_joint"
        assert np.all(d[:, :, 12 - p:] == 0) and np.all(np.abs(d[:, :, :12 - p]).max(axis=(0, 1)) > 0)
    # brute force, p = 2, k = 3, sample 1
    p, k, L = 2, 3, 12
    rows, ys = [], []
    for s in range(6):
        for t in range(p - 1, L - k):
            rows.append(x[1, s, t - p + 1:t + 1])
            ys.append(x[1, s, t + k])
    A, y = np.array(rows), np.array(ys)
    assert len(ys) == 6 * n_pairs(L, p, k)
    w = np.linalg.solve(A.conj().T @ A + RIDGE * np.eye(p), A.conj().T @ y)
    ref = x[1, :, -p:] @ w
    assert np.abs(predict_direct_ar(x, 12, p)[1, :, k - 1] - ref).max() < 1e-10, "brute-force check failed"
    c = 0.9 * np.exp(0.3j)
    s = np.stack([c ** np.arange(8), 2j * c ** np.arange(8)])[None]
    d = predict_direct_ar(s, 8, 1, ridge=0.0)
    for k in range(1, 8):
        assert np.abs(d[0, :, k - 1] - s[0, :, -1] * c ** k).max() < 1e-10
    assert np.all(d[0, :, 7] == 0)
    print("selftest passed: direct_ar step 1 equals ar_joint step 1, brute-force regression reproduced, "
          "noiseless AR(1) exact, steps without training pairs give 0")
    return 0


# ----------------------------------------------------------------------------
# unit: ar_joint and direct_ar for every candidate order, all samples of one test set
# ----------------------------------------------------------------------------
def unit_path(dataset):
    return os.path.join(UNITS, f"{dataset}_fair.npz")


def stage_unit(dataset):
    out = unit_path(dataset)
    if os.path.exists(out):
        log(f"{dataset}: unit exists, nothing to do")
        return 0
    t0 = time.time()
    src = bw.CleanSource(dataset)
    n, T, A, K = src.n, src.T, src.A, src.K
    keep = bw.history_len(T)
    fut = T - keep
    mean_sq = src.mean_square()
    if mean_sq != bw.recorded_mean_square(dataset):
        raise RuntimeError(f"STOP: {dataset}: mean square differs from wifo_eval's record")
    rows = bw.recorded_wifo(dataset)
    methods = [(f, p) for f in FAMILIES for p in ORDERS[keep]]
    acc = {m: {"e_n": [], "e_c": []} for m in methods}
    pows = {"p_n": [], "p_c": []}
    seconds = {m: 0.0 for m in methods}
    worst_pow = worst_step1 = 0.0
    last_note = time.time()
    for i, clean, noisy in we.noisy_blocks(src, mean_sq, SEED, BLOCK):
        x = bw.to_series(noisy[:, :, :keep])
        cf, nf = clean[:, :, keep:], noisy[:, :, keep:]
        step1 = {}
        for m in methods:
            t1 = time.perf_counter()
            pred = bw.predict_ar_joint(x, fut, m[1]) if m[0] == "ar_joint" else predict_direct_ar(x, fut, m[1])
            seconds[m] += time.perf_counter() - t1
            step1[m] = pred[:, :, 0]
            e_n, e_c, p_n, p_c = bw.score(bw.from_series(pred, A, K), cf, nf)
            acc[m]["e_n"].append(e_n)
            acc[m]["e_c"].append(e_c)
        for p in ORDERS[keep]:                       # same regression at step 1
            worst_step1 = max(worst_step1, float(np.abs(step1[("ar_joint", p)] - step1[("direct_ar", p)]).max()))
        worst_pow = max(worst_pow, bw.check_powers(dataset, i, p_n, p_c, rows))
        pows["p_n"].append(p_n)
        pows["p_c"].append(p_c)
        if time.time() - last_note >= 120:
            log(f"{dataset}: {i + clean.shape[0]}/{n} samples, process "
                f"{psutil.Process().memory_info().rss / 2**20:.0f} MB, system free {bw.free_mb():.0f} MB")
            last_note = time.time()
    src.close()
    arrays = {"pow_noisy": np.concatenate(pows["p_n"]), "pow_clean": np.concatenate(pows["p_c"])}
    for m in methods:
        arrays[f"err_noisy_{m[0]}_{m[1]}"] = np.concatenate(acc[m]["e_n"])
        arrays[f"err_clean_{m[0]}_{m[1]}"] = np.concatenate(acc[m]["e_c"])
    # the ar_joint errors must be those of Task 03 (same data, same predictor)
    prev_path = bw.unit_path(dataset, "classical")
    d_prev = None
    if os.path.exists(prev_path):
        prev = np.load(prev_path, allow_pickle=False)
        d_prev = max(float(np.abs(arrays[f"err_clean_ar_joint_{p}"] - prev[f"err_clean_ar_joint_{p}"]).max())
                     for p in ORDERS[keep])
        if d_prev > 1e-12:
            raise RuntimeError(f"STOP: {dataset}: ar_joint errors differ from the Task 03 unit ({d_prev:.3g})")
    if worst_step1 > 1e-9:
        raise RuntimeError(f"STOP: {dataset}: direct_ar step 1 differs from ar_joint step 1 ({worst_step1:.3g})")
    arrays["methods"] = np.array([f"{m[0]}:{m[1]}" for m in methods])
    arrays["seconds"] = np.array([seconds[m] for m in methods])
    arrays["meta"] = np.array(json.dumps(dict(dataset=dataset, n=n, T=T, A=A, K=K, history_len=keep, future_len=fut,
                                              seed=SEED, mean_square=mean_sq, total_seconds=time.time() - t0,
                                              peak_rss_mb=bw.peak_mb(), streamed=bool(src.streamed))))
    bw.save_npz(out, **arrays)
    log(f"{dataset}: unit saved, {n} samples, history {keep}, future {fut}, {A * K} series per sample; future powers "
        f"against wifo_eval's record: largest relative difference {worst_pow:.3g}; ar_joint errors against the "
        f"Task 03 unit: largest difference {'n/a' if d_prev is None else format(d_prev, '.3g')}; direct_ar step 1 "
        f"against ar_joint step 1: largest difference {worst_step1:.3g}; prediction seconds "
        + ", ".join(f"{m[0]}(p={m[1]}) {seconds[m]:.1f}" for m in methods)
        + f"; unit {time.time() - t0:.0f} s, peak {bw.peak_mb():.0f} MB")
    return 0


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def load_unit(dataset):
    u = np.load(unit_path(dataset), allow_pickle=False)
    meta = json.loads(str(u["meta"]))
    fut = meta["future_len"]
    pw = {"noisy": u["pow_noisy"], "clean": u["pow_clean"]}
    rows = bw.recorded_wifo(dataset)
    err = {("wifo", ""): {t: np.array([[float(r[f"err_{t}_step{s + 1}"]) for s in range(fut)] for r in rows])
                          for t in ("noisy", "clean")}}
    for t in ("noisy", "clean"):
        rec = np.array([[float(r[f"pow_{t}_step{s + 1}"]) for s in range(fut)] for r in rows])
        if not np.allclose(rec, pw[t], rtol=bw.POWER_RTOL, atol=0.0):
            raise RuntimeError(f"STOP: {dataset}: powers differ from wifo_eval's record")
    seconds = {}
    for name, sec in zip(u["methods"], u["seconds"]):
        f, p = str(name).split(":")
        err[(f, int(p))] = {"noisy": u[f"err_noisy_{f}_{p}"], "clean": u[f"err_clean_{f}_{p}"]}
        seconds[(f, int(p))] = float(sec)
    return meta, pw, err, seconds


def ratios(err, pw, idx):
    """Per-sample ratios on the samples idx: per step [n, fut] and overall [n]."""
    e, p = err[idx], pw[idx]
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
    step_rows, overall_rows, boot_rows = [], [], []
    printed = []
    for d in REPORT_ORDER:
        meta, pw, err, seconds = load_unit(d)
        n, L, fut = meta["n"], meta["history_len"], meta["future_len"]
        if n != 2 * N_SELECT:
            raise RuntimeError(f"STOP: {d} has {n} samples, expected {2 * N_SELECT}")
        split = {"selection": np.arange(0, N_SELECT), "test": np.arange(N_SELECT, n)}
        cands = ORDERS[L]
        fixed = L // 2
        if fixed not in cands:
            raise RuntimeError(f"STOP: p = history_len / 2 = {fixed} is not among the candidates")

        def stats(key_err, target, which):
            step, overall = ratios(key_err[target], pw[target], split[which])
            return step, overall

        # --- order selection on the selection half ---------------------------------
        selected, sel_table = {}, {}
        for fam in FAMILIES:
            sel_table[fam] = {p: float(stats(err[(fam, p)], "clean", "selection")[1].mean()) for p in cands}
            selected[fam] = min(cands, key=lambda p: sel_table[fam][p])

        # --- per-horizon switch, decided on the selection half -----------------------
        w_sel = stats(err[("wifo", "")], "clean", "selection")[0].mean(axis=0)            # [fut]
        switch = {}
        for fam, name in (("ar_joint", "per_horizon_switch"), ("direct_ar", "per_horizon_switch_direct")):
            c_sel = stats(err[(fam, selected[fam])], "clean", "selection")[0].mean(axis=0)
            use_classical = c_sel < w_sel                                                 # per step
            e = {t: np.where(use_classical[None, :], err[(fam, selected[fam])][t], err[("wifo", "")][t])
                 for t in ("noisy", "clean")}
            switch[name] = dict(err=e, source=[fam if u else "wifo" for u in use_classical], p=selected[fam])

        # --- list of reported entries: (method, p, p_rule, errors, sources) ---------------
        entries = [("wifo", "", "", err[("wifo", "")], None)]
        for fam in FAMILIES:
            for p in cands:
                entries.append((fam, p, "grid", err[(fam, p)], None))
            entries.append((fam, selected[fam], "selected_first_half", err[(fam, selected[fam])], None))
            entries.append((fam, fixed, "fixed_half_history", err[(fam, fixed)], None))
        for name, s in switch.items():
            entries.append((name, s["p"], "selected_first_half", s["err"], s["source"]))

        test_stats = {}
        for m, p, rule, e, source in entries:
            for which in ("selection", "test"):
                for t in ("clean", "noisy"):
                    step, overall = stats(e, t, which)
                    for s in range(fut):
                        v = float(step[:, s].mean())
                        pairs = n_pairs(L, p, s + 1) if m == "direct_ar" else ""
                        step_rows.append([d, m, p, rule, which, len(split[which]), s + 1, t, repr(v), f"{db(v):.3f}",
                                          source[s] if source else "", pairs])
                    v = float(overall.mean())
                    overall_rows.append([d, m, p, rule, which, len(split[which]), t, repr(v), f"{db(v):.3f}"])
                    if which == "test" and t == "clean":
                        test_stats[(m, p, rule)] = (step, overall)

        # --- paired bootstrap on the test half ------------------------------------------
        rng = np.random.default_rng(BOOT_SEED)
        pick = rng.integers(0, N_SELECT, size=(N_BOOT, N_SELECT))                         # the same for all methods
        w_step, w_over = test_stats[("wifo", "", "")]
        w_cols = {"step1": w_step[:, 0], "last_step": w_step[:, -1], "overall": w_over}
        boot = {}
        for (m, p, rule), (step, overall) in test_stats.items():
            if m == "wifo" or rule == "grid":
                continue
            cols = {"step1": step[:, 0], "last_step": step[:, -1], "overall": overall}
            for stat_name in ("step1", "last_step", "overall"):
                a, b = cols[stat_name], w_cols[stat_name]
                diff = db(a[pick].mean(axis=1)) - db(b[pick].mean(axis=1))
                lo, hi = np.percentile(diff, [2.5, 97.5])
                point = db(a.mean()) - db(b.mean())
                boot[(m, p, rule, stat_name)] = (db(a.mean()), db(b.mean()), point, lo, hi)
                boot_rows.append([d, m, p, rule, stat_name, "test", N_SELECT, "clean", f"{db(a.mean()):.3f}",
                                  f"{db(b.mean()):.3f}", f"{point:.3f}", f"{lo:.3f}", f"{hi:.3f}", N_BOOT, BOOT_SEED])
        printed.append((d, meta, cands, fixed, selected, sel_table, switch, test_stats, boot, seconds))

    write_new(STEP_CSV, ["dataset", "method", "p", "p_rule", "split", "n_samples", "future_step", "target", "nmse",
                         "nmse_db", "switch_source", "direct_training_pairs_per_series"], step_rows)
    write_new(OVERALL_CSV, ["dataset", "method", "p", "p_rule", "split", "n_samples", "target", "nmse", "nmse_db"],
              overall_rows)
    write_new(BOOT_CSV, ["dataset", "method", "p", "p_rule", "statistic", "split", "n_samples", "target", "method_db",
                         "wifo_db", "diff_db", "ci95_low_db", "ci95_high_db", "n_resamples", "seed"], boot_rows)

    print("\nSelection half = samples 1-500, test half = samples 501-1000. NMSE in dB, clean target.")
    for d, meta, cands, fixed, selected, sel_table, switch, test_stats, boot, seconds in printed:
        L, fut = meta["history_len"], meta["future_len"]
        print(f"\n===== {d}: history {L}, future {fut}, {meta['A'] * meta['K']} series per sample =====")
        print("order selection on the selection half (overall NMSE dB):")
        for fam in FAMILIES:
            print(f"  {fam:10s} " + "  ".join(f"p={p}: {db(sel_table[fam][p]):6.2f}" for p in cands)
                  + f"   -> selected p={selected[fam]}; fixed rule p={fixed}")
        print("direct_ar training pairs per series, by step: "
              + "; ".join(f"p={p}: " + ",".join(str(n_pairs(L, p, k)) for k in range(1, fut + 1)) for p in cands))
        for name, s in switch.items():
            print(f"  {name}: step -> " + " ".join("W" if x == "wifo" else "C" for x in s["source"])
                  + f"   (W = WiFo, C = {'ar_joint' if name == 'per_horizon_switch' else 'direct_ar'} p={s['p']})")
        print("test half, NMSE dB per step and overall:")
        print(f"  {'method':38s} " + " ".join(f"{'s' + str(k):>6s}" for k in range(1, fut + 1)) + f" {'overall':>8s}")
        for (m, p, rule), (step, overall) in test_stats.items():
            if rule == "grid":
                continue
            label = m if m == "wifo" else f"{m} p={p} [{'selected' if rule == 'selected_first_half' else 'p=L/2'}]"
            print(f"  {label:38s} " + " ".join(f"{db(v):6.2f}" for v in step.mean(axis=0)) + f" {db(overall.mean()):8.2f}")
        print("test half, method minus WiFo in dB with 95 % paired-bootstrap interval "
              f"({N_BOOT} resamples, seed {BOOT_SEED}):")
        print(f"  {'method':38s} {'step 1':>24s} {'last step':>24s} {'overall':>24s}")
        for (m, p, rule) in test_stats:
            if m == "wifo" or rule == "grid":
                continue
            label = f"{m} p={p} [{'selected' if rule == 'selected_first_half' else 'p=L/2'}]"
            cells = []
            for stat_name in ("step1", "last_step", "overall"):
                _, _, point, lo, hi = boot[(m, p, rule, stat_name)]
                cells.append(f"{point:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
            print(f"  {label:38s} " + " ".join(f"{c:>24s}" for c in cells))
        print("prediction time for all 1000 samples, seconds: "
              + ", ".join(f"{m[0]}(p={m[1]}) {s:.1f}" for m, s in seconds.items()))
    return 0


# ----------------------------------------------------------------------------
# one child process at a time, under the memory safeguard
# ----------------------------------------------------------------------------
def guarded(cmd, label, logger=None):
    """Run cmd as a child process: start when bw.MIN_FREE_MB is available, stop the own child and redo
    it when available memory stays under bw.GUARD_FREE_MB for bw.GUARD_SECONDS. Returns the exit code."""
    logger = logger or log
    while True:
        waited, free = bw.wait_for_memory()
        logger(f"{label}: starting, {free:.0f} MB free (waited {waited / 60:.1f} min, start threshold "
            f"{bw.MIN_FREE_MB:.0f} MB, guard {bw.GUARD_FREE_MB:.0f} MB)")
        child = subprocess.Popen(cmd, cwd=ROOT)
        low_since, stopped = None, False
        while child.poll() is None:
            m = bw.free_mb()
            low_since = (low_since or time.time()) if m < bw.GUARD_FREE_MB else None
            if low_since and time.time() - low_since >= bw.GUARD_SECONDS:
                child.kill()                                 # only the child started above
                child.wait()
                stopped = True
                logger(f"{label}: stopped own run (pid {child.pid}): system free {m:.0f} MB, under "
                    f"{bw.GUARD_FREE_MB:.0f} MB for {bw.GUARD_SECONDS} s; will wait for memory and redo it")
                break
            time.sleep(1.0)
        if not stopped:
            return child.returncode
        time.sleep(60)


def main_all():
    os.makedirs(UNITS, exist_ok=True)
    for d in ORDER:
        if os.path.exists(unit_path(d)):
            log(f"{d}: unit already done, skipped")
            continue
        rc = guarded([sys.executable, "-u", os.path.abspath(__file__), "--dataset", d], d)
        if rc != 0:
            log(f"STOP: {d} failed with exit code {rc}")
            return 1
    rc = summaries()
    log("fair_wifo finished")
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--summaries", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.summaries:
        sys.exit(summaries())
    sys.exit(stage_unit(a.dataset) if a.dataset else main_all())

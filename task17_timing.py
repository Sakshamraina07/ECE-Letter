"""Task 17: laptop timing of the new cell code against Task 15b's, used only for the GPU-hour estimate of the FULL run. Synthetic channels with the shapes of the
seven WiFo-2 sets (T = 16; ratios 50% and 25%), a model that costs nothing (so only the CPU work is timed), the same noise stream, the code of the notebook
(task15b_core.run_cell against task17_core.run_cell17, then the bootstrap of the statistics on arrays of the size of a real test half). Nothing here is a result.

    python task17_timing.py [--n 120] [--out kaggle/task17_timing.json]

Writes one new JSON file (never overwrites). The numbers are laptop seconds; build_kaggle_task17.py turns them into factors against the times that Task 15b
measured on the Kaggle T4 (the factor between the laptop and Kaggle comes from the classical part, which both measure).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import task15b_core as t15
import task17_core as t17
import wifo_eval as we

# the seven WiFo-2 sets: (name, samples in the file, antennas, subcarriers) from the Task 15b reference (T = 16 time samples)
SETS = [("RM_070703", 2000, 4, 64), ("RM_070704", 2000, 4, 64), ("D17", 2000, 8, 64), ("SionnaRT15", 3000, 8, 64), ("D18", 2000, 16, 64), ("D19", 2000, 16, 64),
        ("O1drone", 2000, 16, 64)]
RATIOS = (0.5, 0.25)
# Task 15b, Kaggle T4, per kind of unit (seconds, sum over the units): classical part and number of samples
KAGGLE_CLASSICAL = {"U1": (136.0, 60000), "U1c": (69.0, 30000)}


def synthetic(n, A, K, T=16, seed=5):
    """Channels that are smooth in time and have a short delay profile (so that the AR fits are not degenerate), file mean square 0.5 per real entry."""
    rng = np.random.default_rng(seed)
    taps = 6
    g = rng.standard_normal((n, 2, T, A, taps)).astype(np.float32)
    for t in range(1, T):
        g[:, :, t] = 0.95 * g[:, :, t - 1] + 0.3 * g[:, :, t]
    zd = g[:, 0] + 1j * g[:, 1]
    zf = np.fft.fft(zd, n=K, axis=-1, norm="ortho")
    x = np.stack([zf.real, zf.imag], axis=1).astype(np.float32)
    x = x / np.sqrt(2.0 * t15.mean_square(x))
    return x.astype(np.float32)


def tile_arrays(arrays, meta, n_test, mu_groups):
    """Arrays of a real test half: the per-sample numbers and the group losses repeated up to n_test samples and mu_groups[U] groups."""
    big = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        if k in ("pow1", "powo") or k.startswith(("e1.", "eo.")):
            big[k] = np.resize(v, n_test)
        elif k.startswith("mu."):
            U = int(k.split(".")[1][1:])
            if k.endswith(".groups"):
                big[k] = np.resize(v, (mu_groups[U],) + v.shape[1:])
            else:
                big[k] = np.resize(v, (mu_groups[U],) + v.shape[1:])
        else:
            big[k] = v
    return big


def u3_shapes():
    """(set, T, A, K) of the 18 WiFo test sets, from the shape column (n x T x A x K) of results/kaggle_task11_sets.csv (read only)."""
    import csv
    out = []
    for r in csv.DictReader(open(os.path.join("results", "kaggle_task11_sets.csv"), newline="", encoding="utf-8")):
        if r["dataset"].startswith("D") and r["dataset"][1:].isdigit() and r["status"] == "ok" and r["shape"]:
            n_, T_, A_, K_ = (int(v) for v in r["shape"].split("x"))
            out.append((r["dataset"], n_, T_, A_, K_))
    assert len(out) == 18, len(out)
    return out


def unit_bytes(arrays, meta, n_test, mu_groups, rng):
    """Size in bytes, written by task15b_core.save_unit (uncompressed npz) and then deflated like the zip of the notebook, of a unit with n_test test samples and the
    given numbers of groups. The tiled arrays get a little noise in their last bits, so that the compression is not better than for real numbers."""
    import tempfile
    import zipfile
    big = tile_arrays(arrays, meta, n_test, mu_groups)
    for k, v in list(big.items()):
        if np.asarray(v).dtype.kind == "f" and not k.startswith("w."):
            v = np.asarray(v, np.float64)
            big[k] = v * (1.0 + 1e-4 * rng.standard_normal(v.shape))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "u.npz")
        t15.save_unit(path, big, meta)
        raw = os.path.getsize(path)
        zp = os.path.join(d, "u.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(path, "u.npz")
        return raw, os.path.getsize(zp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", default=os.path.join("kaggle", "task17_timing.json"))
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"STOP: {args.out} exists; nothing is overwritten")
    rows = []
    t_all = time.time()
    for name, n_file, A, K in SETS:
        x = synthetic(args.n, A, K)
        ms = t15.mean_square(x)
        for ratio in RATIOS:
            T = 16
            L = t15.hist_len(T, ratio)
            fut = T - L

            def model_fn(noisy):
                return np.repeat(noisy[:, :, L - 1:L], fut, axis=2)

            def stream():
                return t15.noisy_stream(x, ms, we.NOISE_SEED, 100, 20.0, "dataset")

            t0 = time.time()
            a15, m15 = t15.run_cell(stream(), args.n, T, A, K, L, model_fn, args.n // 2, log=lambda s: None, link=True, tag="t15")
            sec15 = time.time() - t0
            t0 = time.time()
            a17, m17, _ = t17.run_cell17(stream(), args.n, T, A, K, L, model_fn, args.n // 2, ms, 20.0, log=lambda s: None, tag="t17")
            sec17 = time.time() - t0
            n_test = n_file // 2
            U0, ulist = t17.mu_users(A)
            mu_groups = {U: n_test // U for U in ulist}
            big = tile_arrays(a17, m17, n_test, mu_groups)
            t0 = time.time()
            t17.nmse_diff_rows(big, m17, {})
            sec_boot_nmse = time.time() - t0
            t0 = time.time()
            t17.mu_diff_rows(big, m17)
            sec_boot_rate = time.time() - t0
            raw, comp = unit_bytes(a17, m17, n_test, mu_groups, np.random.default_rng(11))
            r = dict(set=name, ratio=ratio, antennas=A, n_file=n_file, n=args.n, unit_bytes_raw=raw, unit_bytes_zip=comp, task15b_run_cell_s=sec15, task15b_classical_s=m15["classical_seconds"],
                     task17_run_cell17_s=sec17, task17_classical_s=m17["classical_seconds"], task17_noise_aware_s=m17["noise_aware_seconds"],
                     task17_multi_user_s=m17["mu_seconds"], bootstrap_nmse_s=sec_boot_nmse, bootstrap_rate_s=sec_boot_rate,
                     chosen_q=m17["selected_q_dd"], chosen_p_dd=m17["selected_p_dd"], chosen_p_ar=m17["selected_p"],
                     ar_sel_fit_forecast_s_per_1000=m17["timing_ar"]["ar_sel_fit_forecast"], ar_sel_search_s_per_1000=m17["timing_ar"]["ar_sel_search"],
                     ar_dd_fit_forecast_s_per_1000=m17["timing_ar"]["ar_dd_fit_forecast"], ar_dd_search_s_per_1000=m17["timing_ar"]["ar_dd_search"])
            rows.append(r)
            print(f"{name:<11} ratio {ratio:.2f}: Task 15b run_cell {sec15:6.2f} s (classical {m15['classical_seconds']:5.2f}), run_cell17 {sec17:6.2f} s (classical "
                  f"{m17['classical_seconds']:5.2f}, noise-aware {m17['noise_aware_seconds']:5.2f}, multi-user {m17['mu_seconds']:5.2f}), bootstrap NMSE "
                  f"{sec_boot_nmse:5.2f} s, rate {sec_boot_rate:5.2f} s (test half {n_test} samples); per 1,000 samples ar_sel {r['ar_sel_fit_forecast_s_per_1000']:.2f} s "
                  f"(+ search {r['ar_sel_search_s_per_1000']:.2f}), ar_dd {r['ar_dd_fit_forecast_s_per_1000']:.2f} s (+ search {r['ar_dd_search_s_per_1000']:.2f})", flush=True)
    # per sample, weighted by the number of samples of each set of U1 (every set appears with both ratios)
    w = {name: n_file for name, n_file, _, _ in SETS}
    tot = sum(w.values()) * len(RATIOS)

    def per_sample(key):
        return sum(r[key] / r["n"] * w[r["set"]] for r in rows) / tot

    cls15_ps = per_sample("task15b_classical_s")
    kaggle_cls_ps = KAGGLE_CLASSICAL["U1"][0] / KAGGLE_CLASSICAL["U1"][1]
    speed = cls15_ps / kaggle_cls_ps                          # laptop seconds per Kaggle second, from the classical part of Task 15b
    extra_ps = per_sample("task17_run_cell17_s") - per_sample("task15b_run_cell_s")
    boot_cell = sum(r["bootstrap_nmse_s"] + r["bootstrap_rate_s"] for r in rows) / len(rows)
    size_rng = np.random.default_rng(13)
    zip_total = {"U1": 0, "U1c": 0, "U3": 0}
    raw_total = {"U1": 0, "U1c": 0, "U3": 0}
    by_set = {}
    for r in rows:
        by_set.setdefault(r["set"], []).append(r)
    for name, n_file, A, K in SETS:
        mean_raw = sum(r["unit_bytes_raw"] for r in by_set[name]) / 2
        mean_zip = sum(r["unit_bytes_zip"] for r in by_set[name]) / 2
        zip_total["U1"] += 4 * mean_zip; raw_total["U1"] += 4 * mean_raw             # 2 SNR x 2 ratios
        zip_total["U1c"] += 2 * mean_zip; raw_total["U1c"] += 2 * mean_raw
    # U3: the real shape of each of the 18 WiFo sets (T = 16 or 24, A = 4 to 32, K = 32 to 128), ratio 50%, 20 dB, n_u3 samples; unit size with n_test = 500
    n_u3 = 40
    u3_rows = []
    for name, n_file, T, A, K in u3_shapes():
        x = synthetic(n_u3, A, K, T=T)
        ms = t15.mean_square(x)
        L = t15.hist_len(T, 0.5)
        fut = T - L

        def model_fn(noisy, L=L, fut=fut):
            return np.repeat(noisy[:, :, L - 1:L], fut, axis=2)

        def stream():
            return t15.noisy_stream(x, ms, we.NOISE_SEED, 100, 20.0, "dataset")

        t0 = time.time()
        t15.run_cell(stream(), n_u3, T, A, K, L, model_fn, n_u3 // 2, log=lambda s_: None, link=True, tag="t15")
        sec15 = time.time() - t0
        t0 = time.time()
        a, m, _ = t17.run_cell17(stream(), n_u3, T, A, K, L, model_fn, n_u3 // 2, ms, 20.0, log=lambda s_: None, tag="t17")
        sec17 = time.time() - t0
        _, ul = t17.mu_users(A)
        raw, comp = unit_bytes(a, m, n_file // 2, {U: (n_file // 2) // U for U in ul}, size_rng)
        raw_total["U3"] += raw
        zip_total["U3"] += comp
        u3_rows.append(dict(set=name, T=T, A=A, K=K, n=n_u3, task15b_run_cell_s=sec15, task17_run_cell17_s=sec17, task17_multi_user_s=m["mu_seconds"],
                            chosen_q=m["selected_q_dd"], unit_bytes_zip=comp))
        print(f"U3 shape {name:<4} T {T} A {A:>2} K {K:>3}: Task 15b run_cell {sec15:6.2f} s, run_cell17 {sec17:6.2f} s (multi-user {m['mu_seconds']:5.2f}) for {n_u3} samples; "
              f"unit file {comp / 1e6:.2f} MB deflated", flush=True)
    speed_ = speed
    u3_extra_nonmu = 1000.0 * sum((r["task17_run_cell17_s"] - r["task17_multi_user_s"] - r["task15b_run_cell_s"]) / r["n"] for r in u3_rows) / len(u3_rows) / speed_
    u3_mu = 1000.0 * sum(r["task17_multi_user_s"] / r["n"] for r in u3_rows) / len(u3_rows) * 2.0 / speed_
    res = dict(measured=True, n_per_cell=args.n, rows=rows, u3_rows=u3_rows, u3_extra_nonmu_ms_per_sample=u3_extra_nonmu, u3_multi_user_ms_per_test_sample=u3_mu,
               zip_bytes_units_estimate=zip_total, raw_bytes_units_estimate=raw_total, laptop_classical_s_per_sample_task15b=cls15_ps, kaggle_classical_s_per_sample_task15b=kaggle_cls_ps,
               laptop_over_kaggle=speed, classical_factor=(per_sample("task17_classical_s") + per_sample("task17_noise_aware_s")) / cls15_ps,
               task17_minus_task15b_run_cell_s_per_sample_laptop=extra_ps,
               extra_nonmu_ms_per_sample=1000.0 * (per_sample("task17_run_cell17_s") - per_sample("task17_multi_user_s") - per_sample("task15b_run_cell_s")) / speed,
               multi_user_ms_per_test_sample=1000.0 * per_sample("task17_multi_user_s") * 2.0 / speed,
               statistics_s_per_cell=boot_cell / speed, python=sys.version, numpy=np.__version__, seconds=time.time() - t_all)
    with open(args.out, "x") as f:
        json.dump(res, f, indent=1)
    print(f"\nlaptop classical time of Task 15b: {1000 * cls15_ps:.2f} ms per sample; Kaggle (Task 15b run): {1000 * kaggle_cls_ps:.2f} ms; laptop / Kaggle = {speed:.2f}")
    print(f"classical + noise-aware time of the new code / classical time of Task 15b = {res['classical_factor']:.2f}")
    print(f"run_cell17 minus run_cell per sample on the laptop: {1000 * extra_ps:.2f} ms (without the multi-user part {1000 * (extra_ps - per_sample('task17_multi_user_s')):.2f} ms; at Kaggle speed {res['extra_nonmu_ms_per_sample']:.2f} ms); multi-user rate {res['multi_user_ms_per_test_sample']:.2f} ms per test sample on Kaggle-speed; "
          f"bootstrap {res['statistics_s_per_cell']:.2f} s per cell at Kaggle speed")
    print(f"U3 shapes at Kaggle speed: noise-aware part {u3_extra_nonmu:.2f} ms per sample, multi-user rate {u3_mu:.2f} ms per test sample")
    print(f"estimated size of the unit files in the output zip (deflated): U1 {zip_total['U1'] / 1e6:.2f} MB, U1c {zip_total['U1c'] / 1e6:.2f} MB, U3 {zip_total['U3'] / 1e6:.2f} MB; "
          f"total {sum(zip_total.values()) / 1e6:.2f} MB (uncompressed {sum(raw_total.values()) / 1e6:.2f} MB)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

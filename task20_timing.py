"""Task 20: laptop timing of the new cell code (task20_core.run_cell20) against Task 17's (task17_core.run_cell17), used only for the GPU-hour and zip-size estimates of
the FULL run. Synthetic channels with the shapes of the seven WiFo-2 sets (T = 16; ratios 50% and 25%) and of the 18 WiFo sets, a model that costs nothing (so only the
CPU work is timed), the same noise stream, the code of the notebook, then the bootstrap of the statistics on arrays of the size of a real test half. Nothing here is a result.

    python task20_timing.py [--n 120] [--out kaggle/task20_timing.json]

Writes one new JSON file (never overwrites). The numbers are laptop seconds; build_kaggle_task20.py scales the differences to Kaggle speed with the factor between the laptop
and the Kaggle T4 run of Task 17 for the same kind of work (noise-aware AR part, multi-user part), both of which are measured.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import task15b_core as t15
import task17_core as t17
import task20_core as t20
import task17_timing as tt
import wifo_eval as we

SETS = tt.SETS
RATIOS = tt.RATIOS


def tile_arrays(arrays, meta, n_test, mu_groups):
    """Arrays of a real test half: the per-sample numbers and the group losses repeated up to n_test samples and mu_groups[U] groups."""
    big = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        if k in ("pow1", "powo") or k.startswith(("e1.", "eo.", "root.")):
            big[k] = np.resize(v, n_test)
        elif k.startswith("mu."):
            U = int(k.split(".")[1][1:])
            big[k] = np.resize(v, (mu_groups[U],) + v.shape[1:])
        else:
            big[k] = v
    return big


def unit_bytes(arrays, meta, n_test, mu_groups, rng):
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


def run_pair(x, ms, T, A, K, ratio, n):
    L = t15.hist_len(T, ratio)
    fut = T - L

    def model_fn(noisy):
        return np.repeat(noisy[:, :, L - 1:L], fut, axis=2)

    def stream():
        return t15.noisy_stream(x, ms, we.NOISE_SEED, 100, 20.0, "dataset")

    t0 = time.time()
    a17, m17, _ = t17.run_cell17(stream(), n, T, A, K, L, model_fn, n // 2, ms, 20.0, log=lambda s: None, tag="t17")
    s17 = time.time() - t0
    t0 = time.time()
    a20, m20, _ = t20.run_cell20(stream(), n, T, A, K, L, model_fn, n // 2, ms, 20.0, log=lambda s: None, tag="t20")
    s20 = time.time() - t0
    return a17, m17, s17, a20, m20, s20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", default=os.path.join("kaggle", "task20_timing.json"))
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"STOP: {args.out} exists; nothing is overwritten")
    rows = []
    t_all = time.time()
    boot_rows = []
    for name, n_file, A, K in SETS:
        x = tt.synthetic(args.n, A, K)
        ms = t15.mean_square(x)
        for ratio in RATIOS:
            T = 16
            a17, m17, s17, a20, m20, s20 = run_pair(x, ms, T, A, K, ratio, args.n)
            n_test = n_file // 2
            U0, ulist = t17.mu_users(A)
            mu_groups = {U: n_test // U for U in ulist}
            big17, big20 = tile_arrays(a17, m17, n_test, mu_groups), tile_arrays(a20, m20, n_test, mu_groups)
            t0 = time.time()
            t17.nmse_diff_rows(big17, m17, {})
            t17.mu_diff_rows(big17, m17)
            b17 = time.time() - t0
            t0 = time.time()
            t20.nmse_diff_rows20(big20, m20, {})
            t20.mu_diff_rows20(big20, m20)
            t20.robust_rows(big20)
            b20 = time.time() - t0
            raw17, zip17 = unit_bytes(a17, m17, n_test, mu_groups, np.random.default_rng(11))
            raw20, zip20 = unit_bytes(a20, m20, n_test, mu_groups, np.random.default_rng(11))
            r = dict(set=name, ratio=ratio, antennas=A, n_file=n_file, n=args.n, unit_bytes_raw_task17=raw17, unit_bytes_zip_task17=zip17, unit_bytes_raw=raw20,
                     unit_bytes_zip=zip20, task17_run_cell17_s=s17, task17_classical_s=m17["classical_seconds"], task17_noise_aware_s=m17["noise_aware_seconds"],
                     task17_multi_user_s=m17["mu_seconds"], task20_run_cell20_s=s20, task20_classical_s=m20["classical_seconds"], task20_noise_aware_s=m20["noise_aware_seconds"],
                     task20_stabilised_s=m20["stabilised_seconds"], task20_multi_user_s=m20["mu_seconds"], bootstrap_task17_s=b17, bootstrap_task20_s=b20,
                     chosen_q=m20["selected_q_dd"], chosen_p_dd=m20["selected_p_dd"], chosen_p_ar=m20["selected_p"], chosen_q_dds=m20["selected_q_dds"],
                     chosen_p_dds=m20["selected_p_dds"], timing_ar=m20["timing_ar"], roots=m20["roots"])
            rows.append(r)
            print(f"{name:<11} ratio {ratio:.2f}: run_cell17 {s17:6.2f} s (noise-aware {m17['noise_aware_seconds']:5.2f}, multi-user {m17['mu_seconds']:5.2f}), run_cell20 {s20:6.2f} s "
                  f"(noise-aware {m20['noise_aware_seconds']:5.2f}, stabilised {m20['stabilised_seconds']:5.2f}, multi-user {m20['mu_seconds']:5.2f}); bootstrap {b17:5.2f} -> {b20:5.2f} s; "
                  f"unit {zip17 / 1e6:.2f} -> {zip20 / 1e6:.2f} MB deflated", flush=True)
    w = {name: n_file for name, n_file, _, _ in SETS}
    tot = sum(w.values()) * len(RATIOS)

    def per_sample(key):
        return sum(r[key] / r["n"] * w[r["set"]] for r in rows) / tot

    boot17 = sum(r["bootstrap_task17_s"] for r in rows) / len(rows)
    boot20 = sum(r["bootstrap_task20_s"] for r in rows) / len(rows)
    zip_total, zip_total17, raw_total = {"U1": 0, "U1c": 0, "U3": 0}, {"U1": 0, "U1c": 0, "U3": 0}, {"U1": 0, "U1c": 0, "U3": 0}
    by_set = {}
    for r in rows:
        by_set.setdefault(r["set"], []).append(r)
    for name, n_file, A, K in SETS:
        for key, tgt in (("unit_bytes_zip", zip_total), ("unit_bytes_zip_task17", zip_total17), ("unit_bytes_raw", raw_total)):
            mean = sum(r[key] for r in by_set[name]) / 2
            tgt["U1"] += 4 * mean
            tgt["U1c"] += 2 * mean
    n_u3 = 40
    u3_rows = []
    size_rng, size_rng17 = np.random.default_rng(13), np.random.default_rng(13)
    for name, n_file, T, A, K in tt.u3_shapes():
        x = tt.synthetic(n_u3, A, K, T=T)
        ms = t15.mean_square(x)
        a17, m17, s17, a20, m20, s20 = run_pair(x, ms, T, A, K, 0.5, n_u3)
        _, ul = t17.mu_users(A)
        groups = {U: (n_file // 2) // U for U in ul}
        raw20, zip20 = unit_bytes(a20, m20, n_file // 2, groups, size_rng)
        raw17, zip17 = unit_bytes(a17, m17, n_file // 2, groups, size_rng17)
        raw_total["U3"] += raw20
        zip_total["U3"] += zip20
        zip_total17["U3"] += zip17
        u3_rows.append(dict(set=name, T=T, A=A, K=K, n=n_u3, n_file=n_file, task17_run_cell17_s=s17, task17_noise_aware_s=m17["noise_aware_seconds"], task17_multi_user_s=m17["mu_seconds"],
                            task20_run_cell20_s=s20, task20_noise_aware_s=m20["noise_aware_seconds"], task20_stabilised_s=m20["stabilised_seconds"], task20_multi_user_s=m20["mu_seconds"],
                            unit_bytes_zip=zip20, unit_bytes_zip_task17=zip17))
        print(f"U3 shape {name:<4} T {T} A {A:>2} K {K:>3}: run_cell17 {s17:6.2f} s (multi-user {m17['mu_seconds']:5.2f}), run_cell20 {s20:6.2f} s (stabilised {m20['stabilised_seconds']:5.2f}, "
              f"multi-user {m20['mu_seconds']:5.2f}) for {n_u3} samples; unit file {zip17 / 1e6:.2f} -> {zip20 / 1e6:.2f} MB deflated", flush=True)
    u3w = sum(r["n_file"] for r in u3_rows)

    def u3_per_sample(key):
        return sum(r[key] / r["n"] * r["n_file"] for r in u3_rows) / u3w

    fam = {}
    for f_, get in (("U1", per_sample), ("U1c", per_sample), ("U3", u3_per_sample)):
        pre = "" if f_ != "U3" else ""
        fam[f_] = dict(
            laptop_s_per_sample=dict(run_cell17=get("task17_run_cell17_s"), run_cell20=get("task20_run_cell20_s"), noise_aware17=get("task17_noise_aware_s"),
                                     noise_aware20=get("task20_noise_aware_s"), stabilised20=get("task20_stabilised_s"), multi_user17=get("task17_multi_user_s"),
                                     multi_user20=get("task20_multi_user_s")))
    res = dict(measured=True, n_per_cell=args.n, rows=rows, u3_rows=u3_rows, families=fam, bootstrap_s_per_cell_task17=boot17, bootstrap_s_per_cell_task20=boot20,
               zip_bytes_units_estimate=zip_total, zip_bytes_units_task17_same_method=zip_total17, raw_bytes_units_estimate=raw_total, python=sys.version, numpy=np.__version__,
               seconds=time.time() - t_all)
    with open(args.out, "x") as f:
        json.dump(res, f, indent=1, default=str)
    for f_, d in fam.items():
        l = d["laptop_s_per_sample"]
        print(f"{f_}: laptop ms per sample: run_cell17 {1000 * l['run_cell17']:.2f}, run_cell20 {1000 * l['run_cell20']:.2f} (noise-aware {1000 * l['noise_aware17']:.2f} -> "
              f"{1000 * l['noise_aware20']:.2f}, stabilised {1000 * l['stabilised20']:.2f}, multi-user {1000 * l['multi_user17']:.2f} -> {1000 * l['multi_user20']:.2f})")
    print(f"bootstrap per cell on the laptop: Task 17 {boot17:.2f} s, Task 20 {boot20:.2f} s")
    print(f"estimated size of the unit files in the output zip (deflated, same method for both): Task 17 U1 {zip_total17['U1'] / 1e6:.2f} MB, U1c {zip_total17['U1c'] / 1e6:.2f} MB, "
          f"U3 {zip_total17['U3'] / 1e6:.2f} MB, total {sum(zip_total17.values()) / 1e6:.2f} MB; Task 20 U1 {zip_total['U1'] / 1e6:.2f} MB, U1c {zip_total['U1c'] / 1e6:.2f} MB, "
          f"U3 {zip_total['U3'] / 1e6:.2f} MB, total {sum(zip_total.values()) / 1e6:.2f} MB")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

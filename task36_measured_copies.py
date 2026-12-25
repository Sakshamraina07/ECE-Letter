"""Task 36: the two measured test sets are single-antenna links stored four times along the antenna axis.

RM_070703 (RMC8 in the letter) and RM_070704 (RMC9) come from a single-input single-output measurement platform; the WiFo-2 release replicates every
sample four times along the antenna dimension (WiFo-2 preprint arXiv:2511.22222v1, Methods, "PKU-RM"). Task 25 adds independent noise to each copy, as
to every antenna of every set. A method that pools the four copies therefore sees 6 dB less noise than one that treats them as four antennas.

This script, CPU only, for the 8 cells of the two sets (20 and 10 dB; history/horizon 8/8 and 12/4):

  A. checks that the four antennas are bit-identical in every sample of both files;
  B. RELEASED INPUTS: reruns the whole cell computation of Task 25 (task25_core.run_cell25: every classical predictor, WiFo-2 Base-Dense, every blend)
     on the noisy stream of Task 25 and compares it with the unit files of Task 25. The classical predictors must reproduce the stored float32 arrays;
     WiFo-2 ran in bfloat16 autocast on a GPU in Task 25 and runs in float32 on the CPU here, so the methods that contain the model are compared in dB and
     the difference is reported (limit MODEL_TOL_DB). It then scores WiFo-2's own output averaged over the four copies ("model_copyavg");
  C. COPIES AVERAGED: the same cell computation with the four noisy copies replaced by their mean before any method sees them (history and future),
     scored against the clean channel as always. Every method then works on one link observed with a quarter of the noise power.

Verdicts: the procedure of task27_numbers.py (per-sample error ratios as float32, paired bootstrap and circular block bootstrap with blocks of 50,
2,000 resamples, seed 1234, the wider 95% interval).

Outputs (in --out):
  task36_antenna_copies.csv   part A
  task36_released_check.csv   part B: this run against the Task 25 unit files, per cell and method
  task36_nmse.csv             step-1 and overall NMSE (dB) per cell, input ("released", "averaged") and method
  task36_diffs.csv            paired differences with intervals and verdicts, per cell and input
  task36_arrays.npz           per-sample test-half errors and powers behind the two files above, float32

Usage: python task36_measured_copies.py --data DATA --units UNITS --w2-code DIR --ckpt FILE --out OUT
  DATA     folder with w2/<set>/X_test.pt (as for task34_vp_rate.py);  UNITS  the folder task25/units of kaggle/task25_outputs.zip
  DIR      the WiFo-2 repository at commit f9a9368cffb05f66716404960b89b4bcf90db7e9;  FILE  Base-dense/model_best.pkl of the pinned revision
"""
import argparse
import csv
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import baselines_wifo as bw          # noqa: E402,F401
import task15b_core as t15           # noqa: E402
import task25_core as t25            # noqa: E402

SETS = ["RM_070703", "RM_070704"]
CKPT_SHA = "e097ba4a32511d78d244fceaba64d7e76f734bd09cd9d7c9e16c99d42c0d8a60"
W2_PARAMS = 16462336
MODEL_BATCH = 32
MODEL_TOL_DB = 0.05          # |NMSE in dB here - NMSE in dB in Task 25| for methods that contain WiFo-2 (CPU float32 here, GPU bfloat16 there)
TOL_F32 = 2e-6               # relative, per sample, for methods without the model
REPORT = ["hold", "ar_vp", "ar_dds_nz", "model", "model_gain_fit", "blend_holddd_nz_fit", "blend_dds_nz_fit"]
PAIRS = [("ar_vp", "model"), ("ar_dds_nz", "model"), ("hold", "model"), ("ar_vp", "ar_dds_nz"), ("model_gain_fit", "model"),
         ("blend_holddd_nz_fit", "model"), ("blend_dds_nz_fit", "model"), ("blend_dds_nz_fit", "blend_holddd_nz_fit")]
MODEL_FREE = ["hold", "ar_vp", "ar_dds_nz", "ar_dds", "ar_sel", "ar_ext"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def db(x):
    return 10.0 * np.log10(x)


def readme_pins():
    text = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
    data = {n: (p, int(s.replace(",", "")), h) for n, p, s, h in
            re.findall(r"^\| (\S+)(?: \([^)]*\))? \| (\S+/X_test\.pt) \| ([\d,]+) \| `([0-9a-f]{64})` \|$", text, re.M)}
    code = {n: h for n, s, h in re.findall(r"^\| (\w+\.py) \| ([\d,]+) \| `([0-9a-f]{64})` \|$", text, re.M)}
    if len(code) != 6 or any(d not in data for d in SETS):
        raise RuntimeError("STOP: the pins of the WiFo-2 code files or of the two test files were not found in README.md")
    return data, code


def ratios(arrays, m):
    """Per-sample error ratios (step 1, overall) from float32 copies of the arrays, as a unit file would hold them."""
    p1, po = np.asarray(np.float32(arrays["pow1"]), np.float64), np.asarray(np.float32(arrays["powo"]), np.float64)
    return np.asarray(np.float32(arrays["e1." + m]), np.float64) / p1, np.asarray(np.float32(arrays["eo." + m]), np.float64) / po


def diff_values(ra, rb, idxs):
    """task27_numbers.diff_values: a minus b in dB, the paired and the block interval, the wider one, the verdict."""
    point = db(float(ra.mean())) - db(float(rb.mean()))
    ci = []
    for idx in idxs:
        d = db(ra[idx].mean(axis=1)) - db(rb[idx].mean(axis=1))
        ci += [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    lo, hi = min(ci[0], ci[2]), max(ci[1], ci[3])
    return point, ci[0], ci[1], ci[2], ci[3], lo, hi, t15.verdict(lo, hi)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--data", "--units", "--w2-code", "--ckpt", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="unit names, for a test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    torch.set_num_threads(os.cpu_count() or 1)
    cpu = torch.device("cpu")
    data_pin, code_pin = readme_pins()
    for f, h in code_pin.items():
        if t15.sha256_file(os.path.join(args.w2_code, f)) != h:
            raise RuntimeError("STOP: %s is not the pinned WiFo-2 file" % f)
    if t15.sha256_file(args.ckpt) != CKPT_SHA:
        raise RuntimeError("STOP: the checkpoint is not the pinned Base-dense/model_best.pkl")
    model, n_par = t15.load_wifo2(args.w2_code, args.ckpt, "base", cpu, expect_params=W2_PARAMS)
    log("WiFo-2 Base-Dense on the CPU, float32, %d parameters, torch %s, %d threads" % (n_par, torch.__version__, torch.get_num_threads()))

    copy_rows, check_rows, nmse_rows, diff_rows, store = [], [], [], [], {}
    t_all = time.time()
    for d in SETS:
        path = os.path.join(args.data, "w2", d, "X_test.pt")
        rel, size, sha = data_pin[d]
        if os.path.getsize(path) != size or t15.sha256_file(path) != sha:
            raise RuntimeError("STOP: %s is not the pinned file" % path)
        f = t15.FileFetcher(path)
        hdr = t15.read_pt_header(f)
        x = t15.read_pt_samples(f, hdr, 0, hdr["shape"][0])
        ms = t15.mean_square(x)
        same = np.all(x == x[:, :, :, :1], axis=(1, 2, 3, 4))
        copy_rows.append((d, x.shape[0], x.shape[3], int(same.sum()), bool(same.all())))
        log("%s %s: the %d antennas are bit-identical in %d of %d samples" % (d, tuple(x.shape), x.shape[3], int(same.sum()), x.shape[0]))
        if not same.all():
            raise RuntimeError("STOP: %s does not hold identical antennas in every sample" % d)
        for snr in (20, 10):
            for pct in (50, 25):
                unit = "u1_%s_s%d_r%d" % (d, snr, pct)
                if args.only and unit not in args.only:
                    continue
                t0 = time.time()
                stored, meta = t15.load_unit(os.path.join(args.units, unit + ".npz"))
                n, n_sel, T, A, K, L = (int(meta[k]) for k in ("n", "n_sel", "T", "A", "K", "L"))
                ratio = float(meta["ratio"])
                if abs(ms / float(meta["power_reference"]) - 1.0) > 1e-12 or L != t15.hist_len(T, ratio):
                    raise RuntimeError("STOP: %s: power reference or history length differ from the unit file" % unit)

                def released():
                    return t15.noisy_stream(x, ms, int(meta["noise_seed"]), int(meta["block"]), float(meta["snr_db"]), meta["noise_mode"])

                def averaged():
                    for i, clean, noisy, _noise in released():
                        na = np.ascontiguousarray(np.broadcast_to(noisy.mean(axis=3, keepdims=True, dtype=np.float64).astype(np.float32), noisy.shape))
                        yield i, clean, na, na - clean

                def model_fn():
                    g = t15.wifo2_predict_fn(model, cpu, ratio, T, dataset=d)
                    return lambda noisy: np.concatenate([g(noisy[i:i + MODEL_BATCH]) for i in range(0, noisy.shape[0], MODEL_BATCH)], axis=0)

                quiet = lambda m: None                                      # noqa: E731
                out = {}
                for label, stream in (("released", released), ("averaged", averaged)):
                    arrays, m2, extra = t25.run_cell25(stream, n, T, A, K, L, model_fn(), n_sel, ms, float(meta["snr_db"]), log=quiet, tag=unit,
                                                      keep_model=True)
                    out[label] = (arrays, m2, extra)
                arr_r, meta_r, extra_r = out["released"]
                # ---- B: this run on the released inputs against the unit file of Task 25
                for key in sorted(k for k in stored if k.startswith("e1.") and k in arr_r):
                    m = key[3:]
                    if not (np.isfinite(np.float32(arr_r[key])).all() and np.isfinite(np.float32(arr_r["eo." + m])).all()):
                        check_rows.append((unit, m, "not finite in float32 (a diverging method, not reported)", "", "", "", "", "", "", "", True))
                        continue
                    mine1, mineo = db(float(ratios(arr_r, m)[0].mean())), db(float(ratios(arr_r, m)[1].mean()))
                    st1, sto = db(float(ratios(stored, m)[0].mean())), db(float(ratios(stored, m)[1].mean()))
                    rel1 = float(np.max(np.abs(np.asarray(arr_r[key], np.float64) - stored[key]) / np.abs(np.asarray(stored[key], np.float64))))
                    free = m in MODEL_FREE
                    ok = (rel1 <= TOL_F32) if free else (max(abs(mine1 - st1), abs(mineo - sto)) <= MODEL_TOL_DB)
                    check_rows.append((unit, m, "no model" if free else "contains WiFo-2", "%.4f" % mine1, "%.4f" % st1, "%.5f" % (mine1 - st1),
                                       "%.4f" % mineo, "%.4f" % sto, "%.5f" % (mineo - sto), "%.3g" % rel1, ok))
                    if not ok and m in REPORT:
                        raise RuntimeError("STOP: %s %s is not reproduced: step 1 %.4f here, %.4f in Task 25; per-sample relative difference %.2e"
                                           % (unit, m, mine1, st1, rel1))
                # ---- WiFo-2's own output averaged over the four copies (released inputs)
                fut = T - L
                pm = extra_r["pm_all"][n_sel:]
                pm_avg = np.broadcast_to(pm.mean(axis=3, keepdims=True, dtype=np.float64), pm.shape)
                e_c = np.empty((n - n_sel, fut))
                pos = 0
                for i, clean, _noisy, _noise in released():
                    j = i + clean.shape[0]
                    if j > n_sel:
                        lo = max(n_sel - i, 0)
                        cf = clean[lo:, :, L:].astype(np.float64)
                        b = cf.shape[0]
                        e_c[pos:pos + b] = ((pm_avg[pos:pos + b] - cf) ** 2).sum(axis=1).mean(axis=(2, 3))      # as baselines_wifo.score
                        pos += b
                arr_r = dict(arr_r)
                arr_r["e1.model_copyavg"], arr_r["eo.model_copyavg"] = e_c[:, 0], e_c.mean(axis=1)
                # ---- numbers and verdicts
                nt = n - n_sel
                idxs = (t15.boot_indices(nt), t15.boot_indices_block(nt))
                for label, arrays in (("released", arr_r), ("averaged", out["averaged"][0])):
                    methods = REPORT + (["model_copyavg"] if label == "released" else [])
                    for m in methods:
                        r1, ro = ratios(arrays, m)
                        nmse_rows.append((unit, d, snr, pct, label, m, "%.4f" % db(float(r1.mean())), "%.4f" % db(float(ro.mean()))))
                        store["%s|%s|e1.%s" % (unit, label, m)] = np.float32(arrays["e1." + m])
                        store["%s|%s|eo.%s" % (unit, label, m)] = np.float32(arrays["eo." + m])
                    store["%s|%s|pow1" % (unit, label)], store["%s|%s|powo" % (unit, label)] = np.float32(arrays["pow1"]), np.float32(arrays["powo"])
                    pairs = PAIRS + ([("model_copyavg", "model")] if label == "released" else [])
                    for a, b in pairs:
                        for si, stat in ((0, "step1"), (1, "overall")):
                            v = diff_values(ratios(arrays, a)[si], ratios(arrays, b)[si], idxs)
                            diff_rows.append((unit, d, snr, pct, label, stat, a, b) + tuple("%.4f" % q for q in v[:7]) + (v[7],))
                sel = {lab: (o[1]["selected_p_dds"], o[1]["selected_q_label_dds"]) for lab, o in out.items()}
                g = {lab: db(float(ratios(a, "model")[0].mean())) for lab, a in (("released", arr_r), ("averaged", out["averaged"][0]))}
                log("%-24s WiFo-2 step 1: %.2f dB released (%.2f in Task 25), %.2f dB with the copies averaged; AR-N (p, q): %s released, %s averaged; %.0f s"
                    % (unit, g["released"], db(float(ratios(stored, "model")[0].mean())), g["averaged"], sel["released"], sel["averaged"], time.time() - t0))

    def write(name, header, rows):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("task36_antenna_copies.csv", ["set", "samples", "antennas", "samples_with_identical_antennas", "all_identical"], copy_rows)
    write("task36_released_check.csv", ["unit", "method", "kind", "step1_db_here", "step1_db_task25", "step1_diff_db", "overall_db_here",
                                        "overall_db_task25", "overall_diff_db", "e1_max_relative_difference_per_sample", "ok"], check_rows)
    write("task36_nmse.csv", ["unit", "set", "snr_db", "ratio_percent", "input", "method", "step1_db", "overall_db"], nmse_rows)
    write("task36_diffs.csv", ["unit", "set", "snr_db", "ratio_percent", "input", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo",
                               "paired_hi", "block_lo", "block_hi", "wide_lo", "wide_hi", "verdict"], diff_rows)
    np.savez(os.path.join(args.out, "task36_arrays.npz"), **store)
    bad = [r for r in check_rows if not r[-1]]
    log("%d cells; released-input check: %d rows, %d outside the limits (none of them a reported method); %.1f min"
        % (len({r[0] for r in nmse_rows}), len(check_rows), len(bad), (time.time() - t_all) / 60))


if __name__ == "__main__":
    main()

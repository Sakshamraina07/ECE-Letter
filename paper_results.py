"""Task 06: the paper's main table, three figures and a source list, built only from
result files that already exist. No prediction is run and no random number is drawn.

    python paper_results.py                 writes into results/ (never overwrites)
    python paper_results.py --out <folder>  writes drafts into another folder

Inputs (all read-only):
    results/wifo_fair_per_step.csv, wifo_fair_overall.csv, wifo_fair_bootstrap.csv   (Task 04 A)
    results/wifo_baselines_overall.csv, wifo_baselines_per_step.csv,
    results/wifo_baselines_per_sample_<D>.csv                                          (Task 03)
    results/chronos_history_length.csv, chronos_history_length_ar_quarter.csv         (Task 04 B)
    results/chronos_grouped.csv                                                        (Task 05)

Outputs:
    paper_table_main.csv, fig_per_step.(png|pdf), fig_history_length.(png|pdf),
    fig_chronos_variants.(png|pdf), RESULTS_SUMMARY.md
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

RES = "results"
DATASETS = ("D1", "D2", "D3", "D5", "D17", "D18")
N_SELECT = 500                      # Task 04: samples 1-500 selection, 501-1000 test
C_LIGHT = 299792458.0               # m/s

# WiFo paper, arXiv:2412.08908v2, Table 1 ("An illustration of the system configurations of
# the constructed 3D CSI datasets"): carrier frequency (GHz), sampling interval (ms),
# user speed range (km/h), scenario.
PAPER_TABLE1 = {
    "D1": dict(fc_ghz=1.5, dt_ms=1.0, v_min=3.0, v_max=50.0, scenario="UMi+NLoS"),
    "D2": dict(fc_ghz=1.5, dt_ms=0.5, v_min=120.0, v_max=300.0, scenario="RMa+NLoS"),
    "D3": dict(fc_ghz=1.5, dt_ms=1.0, v_min=0.0, v_max=10.0, scenario="Indoor+LoS"),
    "D5": dict(fc_ghz=2.5, dt_ms=0.5, v_min=120.0, v_max=300.0, scenario="RMa+NLoS"),
    "D17": dict(fc_ghz=3.5, dt_ms=0.5, v_min=30.0, v_max=100.0, scenario="UMa+NLoS"),
    "D18": dict(fc_ghz=6.7, dt_ms=1.0, v_min=3.0, v_max=50.0, scenario="UMi+LoS"),
}
FORMULA = ("fd_ts = (v / 3.6) * fc / c * dt, with v the user speed in km/h, fc the carrier "
           "frequency in Hz, c = 299792458 m/s and dt the sampling interval in s")

# One colour and one marker per method, used in every figure. The three hues pass the
# palette validator of the chart guide for all pairs on a white page (colour-blind
# separation, normal-vision separation, contrast >= 3:1); the switch is drawn in dark grey.
STYLE = {
    "wifo": dict(color="#1b64be", marker="o", label="WiFo"),
    "ar": dict(color="#d9541e", marker="s", label="Joint AR"),
    "chronos2": dict(color="#008f73", marker="^", label="Chronos-2"),
    "switch": dict(color="#333333", marker="o", label="Per-step switch"),
    "hold": dict(color="#888888", marker="v", label="Hold"),
}
INK = "#191919"
GRID = "#dddddd"


def db(x):
    return 10.0 * math.log10(x)


def fd_ts(v_kmh, fc_ghz, dt_ms):
    return (v_kmh / 3.6) * (fc_ghz * 1e9) / C_LIGHT * (dt_ms * 1e-3)


class Table:
    """A CSV file with the file line of every row (header = line 1)."""

    def __init__(self, name):
        self.name = name
        self.path = os.path.join(RES, name)
        with open(self.path, newline="") as f:
            rows = list(csv.reader(f))
        self.header = rows[0]
        self.rows = [dict(zip(self.header, r), _line=i + 2) for i, r in enumerate(rows[1:])]

    def one(self, **want):
        hit = [r for r in self.rows if all(r[k] == str(v) for k, v in want.items())]
        if len(hit) != 1:
            raise RuntimeError(f"STOP: {self.name}: {len(hit)} rows match {want}, expected 1")
        return hit[0]


class Sources:
    """Collects (where shown, item, value, file, line, row key) for RESULTS_SUMMARY.md."""

    def __init__(self):
        self.items = []

    def add(self, section, dataset, item, value, file, line, key, note=""):
        self.items.append(dict(section=section, dataset=dataset, item=item, value=value,
                               file=file, line=line, key=key, note=note))


def val(row, table, src, section, dataset, item, col="nmse", note=""):
    """Linear NMSE of a row -> dB, and note where it came from."""
    v = db(float(row[col]))
    key = ", ".join(f"{k}={row[k]}" for k in table.header
                    if k not in ("nmse", "nmse_db", col, "seconds", "seconds_per_sample", "peak_rss_mb",
                                 "nmse_step1", "nmse_step1_db", "nmse_steps1to8", "nmse_steps1to8_db",
                                 "method_db", "wifo_db", "diff_db", "ci95_low_db", "ci95_high_db",
                                 "direct_training_pairs_per_series") and row[k] != "")
    src.add(section, dataset, item, v, table.path.replace("\\", "/"), row["_line"], f"{key}; column {col}", note)
    return v


# --------------------------------------------------------------------------- main table
def hold_test_half(dataset, selected_p, fair_overall, fair_step, base_overall):
    """Hold on samples 501-1000 from the Task 03 per-sample file (mean over samples of the
    per-sample ratios, the same definition as every other number in the table).
    The same aggregation is checked on two numbers that exist elsewhere."""
    path = os.path.join(RES, f"wifo_baselines_per_sample_{dataset}.csv")
    hold, ar, lines = {}, {}, {}
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        ix = {k: i for i, k in enumerate(head)}
        for line, r in enumerate(rd, start=2):
            n = int(r[ix["sample"]])
            if r[ix["method"]] == "hold":
                hold[n] = (float(r[ix["nmse_clean_step1"]]), float(r[ix["nmse_clean"]]))
                lines[n] = line
            elif r[ix["method"]] == "ar_joint" and r[ix["p"]] == str(selected_p):
                ar[n] = (float(r[ix["nmse_clean_step1"]]), float(r[ix["nmse_clean"]]))
    if sorted(hold) != list(range(2 * N_SELECT)) or sorted(ar) != list(range(2 * N_SELECT)):
        raise RuntimeError(f"STOP: {path} does not hold samples 0..{2 * N_SELECT - 1} for hold and ar_joint")
    test = range(N_SELECT, 2 * N_SELECT)
    h1 = float(np.mean([hold[n][0] for n in test]))
    ho = float(np.mean([hold[n][1] for n in test]))
    # check 1: the same aggregation of ar_joint reproduces the Task 04 test-half values
    a1 = float(np.mean([ar[n][0] for n in test]))
    ao = float(np.mean([ar[n][1] for n in test]))
    r1 = float(fair_step.one(dataset=dataset, method="ar_joint", p_rule="selected_first_half", split="test",
                             future_step=1, target="clean")["nmse"])
    ro = float(fair_overall.one(dataset=dataset, method="ar_joint", p_rule="selected_first_half", split="test",
                                target="clean")["nmse"])
    # check 2: hold over all 1000 samples reproduces the Task 03 value
    hall = float(np.mean([hold[n][1] for n in range(2 * N_SELECT)]))
    rall = float(base_overall.one(dataset=dataset, method="hold", n_samples=1000, target="clean")["nmse"])
    worst = max(abs(a1 / r1 - 1), abs(ao / ro - 1), abs(hall / rall - 1))
    if worst > 1e-9:
        raise RuntimeError(f"STOP: {dataset}: aggregation check differs by {worst:.3e} (relative)")
    if lines[2 * N_SELECT - 1] - lines[N_SELECT] != N_SELECT - 1:
        raise RuntimeError(f"STOP: {path}: the hold rows of samples 500..999 are not one block of lines")
    span = f"{lines[N_SELECT]}-{lines[2 * N_SELECT - 1]}"
    return h1, ho, span, path.replace("\\", "/"), worst


def main_table(src):
    fo, fs, fb = Table("wifo_fair_overall.csv"), Table("wifo_fair_per_step.csv"), Table("wifo_fair_bootstrap.csv")
    bo, bs = Table("wifo_baselines_overall.csv"), Table("wifo_baselines_per_step.csv")
    sec = "Main table"
    out, worst_check = [], 0.0
    for d in DATASETS:
        t1 = PAPER_TABLE1[d]
        r = {"dataset": d, "scenario": t1["scenario"], "fc_ghz": t1["fc_ghz"], "dt_ms": t1["dt_ms"],
             "speed_min_kmh": t1["v_min"], "speed_max_kmh": t1["v_max"],
             "fd_ts_min": fd_ts(t1["v_min"], t1["fc_ghz"], t1["dt_ms"]),
             "fd_ts_max": fd_ts(t1["v_max"], t1["fc_ghz"], t1["dt_ms"])}
        for k in ("fc_ghz", "dt_ms", "speed_min_kmh", "speed_max_kmh"):
            src.add(sec, d, k, r[k], "WiFo paper, arXiv:2412.08908v2, Table 1", "", f"row {d}", "copied")
        for k, v in (("fd_ts_min", "speed_min_kmh"), ("fd_ts_max", "speed_max_kmh")):
            src.add(sec, d, k, r[k], "WiFo paper, arXiv:2412.08908v2, Table 1", "", f"row {d}",
                    f"computed from {v}, fc_ghz, dt_ms with the formula in the CSV header")

        w = dict(dataset=d, split="test", target="clean")
        ar_row = fo.one(method="ar_joint", p_rule="selected_first_half", **w)
        p = ar_row["p"]
        n_steps = max(int(x["future_step"]) for x in fs.rows if x["dataset"] == d)
        r["history_len"] = n_steps          # WiFo predicts the second half: history = future length
        r["future_len"] = n_steps
        r["n_test_samples"] = int(ar_row["n_samples"])
        r["ar_p_selected"] = int(p)

        r["wifo_step1_db"] = val(fs.one(method="wifo", future_step=1, **w), fs, src, sec, d, "wifo_step1_db")
        r["wifo_overall_db"] = val(fo.one(method="wifo", **w), fo, src, sec, d, "wifo_overall_db")
        r["ar_joint_step1_db"] = val(fs.one(method="ar_joint", p_rule="selected_first_half", future_step=1, **w),
                                     fs, src, sec, d, "ar_joint_step1_db")
        r["ar_joint_overall_db"] = val(ar_row, fo, src, sec, d, "ar_joint_overall_db")

        h1, ho, span, hpath, chk = hold_test_half(d, p, fo, fs, bo)
        worst_check = max(worst_check, chk)
        r["hold_step1_db"], r["hold_overall_db"] = db(h1), db(ho)
        key = f"method=hold, sample=500..999 (samples 501-1000), {N_SELECT} rows"
        src.add(sec, d, "hold_step1_db", db(h1), hpath, span, key + "; column nmse_clean_step1",
                "mean over the 500 rows, then dB")
        src.add(sec, d, "hold_overall_db", db(ho), hpath, span, key + "; column nmse_clean",
                "mean over the 500 rows, then dB")

        r["switch_step1_db"] = val(fs.one(method="per_horizon_switch", p_rule="selected_first_half",
                                          future_step=1, **w), fs, src, sec, d, "switch_step1_db")
        r["switch_overall_db"] = val(fo.one(method="per_horizon_switch", p_rule="selected_first_half", **w),
                                     fo, src, sec, d, "switch_overall_db")
        r["switch_steps_using_ar"] = " ".join(
            x["future_step"] for x in fs.rows
            if x["dataset"] == d and x["method"] == "per_horizon_switch" and x["split"] == "test"
            and x["target"] == "clean" and x["switch_source"] == "ar_joint") or "none"

        for stat, name in (("step1", "step1"), ("overall", "overall")):
            b = fb.one(dataset=d, method="ar_joint", p_rule="selected_first_half", statistic=stat,
                       split="test", target="clean")
            if b["p"] != p:
                raise RuntimeError(f"STOP: {d}: bootstrap row has p={b['p']}, table row p={p}")
            for col, item in (("diff_db", f"ar_minus_wifo_{name}_db"),
                              ("ci95_low_db", f"ar_minus_wifo_{name}_ci95_low_db"),
                              ("ci95_high_db", f"ar_minus_wifo_{name}_ci95_high_db")):
                r[item] = float(b[col])
                src.add(sec, d, item, r[item], fb.path.replace("\\", "/"), b["_line"],
                        f"method=ar_joint, p={p}, p_rule=selected_first_half, statistic={stat}, split=test, "
                        f"target=clean, n_resamples={b['n_resamples']}, seed={b['seed']}; column {col}",
                        "copied (already in dB)")

        c_over = [x for x in bo.rows if x["dataset"] == d and x["method"] == "chronos2_zero_shot"
                  and x["target"] == "clean"]
        if len(c_over) != 1:
            raise RuntimeError(f"STOP: {d}: {len(c_over)} Chronos-2 overall rows")
        n_c = c_over[0]["n_samples"]
        r["chronos2_n_samples"] = int(n_c)
        r["chronos2_first85_step1_db"] = val(
            bs.one(dataset=d, method="chronos2_zero_shot", n_samples=n_c, future_step=1, target="clean"),
            bs, src, sec, d, "chronos2_first85_step1_db", note=f"first {n_c} samples, not the test half")
        r["chronos2_first85_overall_db"] = val(c_over[0], bo, src, sec, d, "chronos2_first85_overall_db",
                                               note=f"first {n_c} samples, not the test half")
        if int(n_c) != 85:
            raise RuntimeError(f"STOP: {d}: Chronos-2 ran on {n_c} samples, column names say 85")
        out.append(r)
    return out, worst_check


def write_table(rows, path):
    cols = list(rows[0])
    fmt = {"fd_ts_min": "{:.4f}", "fd_ts_max": "{:.4f}"}
    comment = [
        "# Main table. Test half = samples 501-1000 of each WiFo test set (Task 04), clean target, NMSE in dB.",
        "# NMSE: per sample, error and power are averaged over antennas and subcarriers; step value = error/power,",
        "# overall = mean-over-steps error / mean-over-steps power; a dataset value is the mean over samples of",
        "# the per-sample ratios, converted to dB (10 log10).",
        "# ar_joint: order p selected on samples 1-500 (ar_p_selected). switch: per future step, joint AR or WiFo,",
        "# decided on samples 1-500 (switch_steps_using_ar lists the steps that use joint AR).",
        "# ar_minus_wifo_*: joint AR minus WiFo in dB with the 95% interval of a paired bootstrap",
        "# (2000 resamples, seed 1234); negative = joint AR is better.",
        "# chronos2_first85_*: Chronos-2 zero-shot on the FIRST 85 samples (samples 1-85, Task 03), not on the",
        "# test half; chronos2_n_samples gives the count.",
        "# fc_ghz, dt_ms, speed_*_kmh, scenario: WiFo paper (arXiv:2412.08908v2), Table 1.",
        f"# {FORMULA}.",
    ]
    with open(path, "w", newline="") as f:
        f.write("\n".join(comment) + "\n")
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt.get(c, "{:.3f}").format(r[c]) if isinstance(r[c], float)
                        and c not in ("fc_ghz", "dt_ms", "speed_min_kmh", "speed_max_kmh") else r[c] for c in cols])


def print_table(rows):
    print("\nDataset parameters (WiFo paper Table 1) and fd_ts range")
    print(f"{'set':<4} {'scenario':<11} {'fc GHz':>6} {'dt ms':>5} {'speed km/h':>10} {'fd_ts min':>9} {'fd_ts max':>9}"
          f" {'hist':>4} {'fut':>3}")
    for r in rows:
        print(f"{r['dataset']:<4} {r['scenario']:<11} {r['fc_ghz']:>6} {r['dt_ms']:>5} "
              f"{r['speed_min_kmh']:>4.0f}-{r['speed_max_kmh']:<5.0f} {r['fd_ts_min']:>9.4f} {r['fd_ts_max']:>9.4f}"
              f" {r['history_len']:>4} {r['future_len']:>3}")
    print("\nMain table: NMSE in dB, clean target, test half (samples 501-1000, n = 500); "
          "Chronos-2 on the first 85 samples")
    print(f"{'set':<4} {'p':>2} | {'WiFo':>7} {'jointAR':>7} {'hold':>7} {'switch':>7} {'AR-WiFo [95% CI]':>27} |"
          f" {'C2 (n=85)':>9}")
    for name, key in (("step 1", "step1"), ("overall", "overall")):
        print(name)
        for r in rows:
            ci = (f"{r[f'ar_minus_wifo_{key}_db']:+.3f} [{r[f'ar_minus_wifo_{key}_ci95_low_db']:+.3f}, "
                  f"{r[f'ar_minus_wifo_{key}_ci95_high_db']:+.3f}]")
            print(f"{r['dataset']:<4} {r['ar_p_selected']:>2} | {r[f'wifo_{key}_db']:>7.2f} "
                  f"{r[f'ar_joint_{key}_db']:>7.2f} {r[f'hold_{key}_db']:>7.2f} {r[f'switch_{key}_db']:>7.2f} "
                  f"{ci:>27} | {r[f'chronos2_first85_{key}_db']:>9.2f}")
    print("\nSteps at which the switch uses joint AR (decided on samples 1-500):")
    for r in rows:
        print(f"{r['dataset']:<4} {r['switch_steps_using_ar']}")


# --------------------------------------------------------------------------- figures
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3.0,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.direction": "in", "ytick.direction": "in", "grid.color": GRID, "grid.linewidth": 0.4,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    })
    return plt


def save(fig, out, stem, written):
    for ext in ("png", "pdf"):
        path = os.path.join(out, f"{stem}.{ext}")
        fig.savefig(path, dpi=300)
        written.append(path)


def fig_per_step(plt, src, out, written):
    fs = Table("wifo_fair_per_step.csv")
    sec = "fig_per_step"
    fig, axes = plt.subplots(2, 3, figsize=(3.5, 2.75))
    methods = (("wifo", dict(method="wifo"), dict(ls="-", mfc=STYLE["wifo"]["color"], ms=2.6, zorder=3)),
               ("ar", dict(method="ar_joint", p_rule="selected_first_half"),
                dict(ls="-", mfc=STYLE["ar"]["color"], ms=2.6, zorder=3)),
               ("switch", dict(method="per_horizon_switch", p_rule="selected_first_half"),
                dict(ls="none", ms=5.6, mew=0.7, mfc="none", zorder=4)))        # a ring around the chosen method
    handles = {}
    for ax, d in zip(axes.ravel(), DATASETS):
        steps = sorted({int(x["future_step"]) for x in fs.rows if x["dataset"] == d})
        for name, want, kw in methods:
            y = [val(fs.one(dataset=d, split="test", target="clean", future_step=k, **want), fs, src, sec, d,
                     f"{STYLE[name]['label']}, step {k}") for k in steps]
            handles[name], = ax.plot(steps, y, color=STYLE[name]["color"], marker=STYLE[name]["marker"],
                                     label=STYLE[name]["label"], **kw)
        ax.set_xticks([1, 4, 8, 12] if steps[-1] == 12 else [1, 4, 8])
        ax.set_xlim(0.3, steps[-1] + 0.7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.text(0.06, 0.93, d, transform=ax.transAxes, ha="left", va="top", fontsize=7, fontweight="bold")
        ax.tick_params(pad=1.5)
    fig.supxlabel("Future step (sample index)", fontsize=7.5, y=0.012)
    fig.supylabel("NMSE (dB)", fontsize=7.5, x=0.012)
    fig.legend(handles=[handles[k] for k in ("wifo", "ar", "switch")], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.53, 1.005), handlelength=1.8, columnspacing=1.4, handletextpad=0.5)
    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.115, top=0.915, wspace=0.34, hspace=0.26)
    save(fig, out, "fig_per_step", written)
    plt.close(fig)


def fig_history_length(plt, src, out, written):
    c2, ar = Table("chronos_history_length.csv"), Table("chronos_history_length_ar_quarter.csv")
    sec = "fig_history_length"
    lengths = sorted({int(x["history_len"]) for x in c2.rows})
    speeds = sorted({x["fd_ts"] for x in c2.rows}, key=float)
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    handles = {}
    last = {}
    for fd in speeds:
        for name, tab, method, label in (("chronos2", c2, "chronos2_zero_shot", "Chronos-2 zero-shot"),
                                         ("ar", ar, "ar", r"AR, $p=\min(8,\,L/4)$")):
            y = [val(tab.one(fd_ts=fd, history_len=L, method=method), tab, src, sec, f"fd_ts {fd}",
                     f"{STYLE[name]['label'] if name != 'ar' else 'AR'}, L={L}", col="nmse_step1") for L in lengths]
            handles[name], = ax.plot(lengths, y, color=STYLE[name]["color"], marker=STYLE[name]["marker"],
                                     ms=3.2, label=label)
            last[(fd, name)] = y
    i16, i32 = lengths.index(16), lengths.index(32)
    for fd in speeds:                    # name each pair of lines by its speed, above the pair between L=16 and 32
        top = max(0.5 * (last[(fd, m)][i16] + last[(fd, m)][i32]) for m in ("chronos2", "ar"))
        ax.annotate(rf"$f_{{\mathrm{{d}}}}T_{{\mathrm{{s}}}}={fd}$", xy=(math.sqrt(16 * 32), top), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(L) for L in lengths])
    ax.minorticks_off()
    ax.set_xlim(7, 73)
    ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    ax.set_ylim(-24, -1)
    ax.set_xlabel("History length $L$ (samples)")
    ax.set_ylabel("Step-1 NMSE (dB)")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    fig.legend(handles=[handles["chronos2"], handles["ar"]], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.55, 1.005), handlelength=1.8, columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.15, top=0.915)
    save(fig, out, "fig_history_length", written)
    plt.close(fig)


def fig_chronos_variants(plt, src, out, written):
    g = Table("chronos_grouped.csv")
    sec = "fig_chronos_variants"
    sets = ("D1", "D3", "D5")
    c = STYLE["chronos2"]["color"]
    series = (("wifo", "WiFo", dict(color=STYLE["wifo"]["color"], marker="o")),
              ("ar_joint", "Joint AR", dict(color=STYLE["ar"]["color"], marker="s")),
              ("chronos2_single", "Chronos-2, single series", dict(color=c, marker="^")),
              ("chronos2_grouped_8", "Chronos-2, groups of 8", dict(color=c, marker="D", mfc="white")),
              ("chronos2_grouped_32", "Chronos-2, groups of 32", dict(color=c, marker="P")),
              ("chronos2_cross", "Chronos-2, cross-learning", dict(color=c, marker="v", mfc="white")))
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    offs = np.linspace(-0.3, 0.3, len(series))
    n_used = set()
    for (method, label, kw), dx in zip(series, offs):
        y = []
        for d in sets:
            row = g.one(dataset=d, method=method, target="clean", future_step="overall")
            n_used.add(row["n_samples"])
            y.append(val(row, g, src, sec, d, label))
        ax.plot(np.arange(len(sets)) + dx, y, ls="none", ms=4.6, mew=0.9, label=label, zorder=3, **kw)
    if len(n_used) != 1:
        raise RuntimeError(f"STOP: chronos_grouped.csv mixes sample counts {n_used}")
    for x in (0.5, 1.5):
        ax.axvline(x, color=GRID, lw=0.5, zorder=1)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels(sets)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(sets) - 0.5)
    ax.set_xlabel("WiFo test set")
    ax.set_ylabel("Overall NMSE (dB)")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.005), handlelength=1.0,
               columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.15, top=0.80)
    save(fig, out, "fig_chronos_variants", written)
    plt.close(fig)
    return n_used.pop()


# --------------------------------------------------------------------------- summary file
def write_summary(src, path, rows, n_grouped, worst_check):
    def num(item, v):
        if item in ("fc_ghz", "dt_ms", "speed_min_kmh", "speed_max_kmh"):
            return f"{v:g}"
        return f"{v:.4f}" if item.startswith("fd_ts") else f"{v:.3f}"

    L = ["# Results summary: where every number in the paper table and figures comes from", "",
         "Written by `paper_results.py` (Task 06) from result files that already existed; no prediction was run.",
         "A file line is the line in the CSV file, with the header as line 1. Values in dB are 10 log10 of the",
         "column named in the row key, unless the note says the value was copied. Row keys repeat the columns of",
         "the source file; `source=this run` in `chronos_grouped.csv` means the Task 05 run.", "",
         "Definitions used throughout:", "",
         "- NMSE: per sample, error and power are averaged over antennas and subcarriers. Step value = error / power;",
         "  overall = mean-over-steps error / mean-over-steps power. A dataset value is the mean over samples of the",
         "  per-sample ratios (definition of `wifo_eval.py`). Target: clean future channel. History: 20 dB noise,",
         "  seed 20261207.",
         "- Test half: samples 501-1000 of each WiFo test set (`split=test` in the Task 04 files; `sample` 500-999",
         "  in the per-sample files, which count from 0).",
         "- Simulator figure (`fig_history_length`): NMSE definition of `switching.py` (mean over 300 sequences of",
         "  the squared error divided by the mean power), seed 11, horizon 8, 20 dB noise on the history.",
         f"- {FORMULA}.", "",
         "## Files written", "",
         "| File | Content |", "|---|---|",
         "| `results/paper_table_main.csv` | main table, one row per WiFo test set |",
         "| `results/fig_per_step.png`, `.pdf` | NMSE against future step, test half, 2 x 3 panels |",
         "| `results/fig_history_length.png`, `.pdf` | step-1 NMSE against history length, simulator |",
         f"| `results/fig_chronos_variants.png`, `.pdf` | overall NMSE of the Chronos-2 variants, first {n_grouped} samples |",
         "", "## Things to keep in mind when quoting the numbers", "",
         "- Chronos-2 in the main table was run on the first 85 samples (samples 1-85) of each test set, which lie in",
         "  the selection half. All other columns of the main table are on samples 501-1000.",
         f"- `fig_chronos_variants` uses the first {n_grouped} samples of D1, D3 and D5 for every method shown.",
         "- Hold on the test half is not in the Task 04 files. It is the mean over rows `sample` 500-999 of the Task 03",
         "  per-sample files. The same aggregation applied to joint AR reproduces the Task 04 test-half values, and",
         "  applied to hold over all 1000 samples reproduces the Task 03 value; largest relative difference "
         f"{worst_check:.1e}.",
         "- The per-step switch uses, at each future step, joint AR or WiFo, whichever was better on samples 1-500.",
         "- AR in `fig_history_length` is one AR model per sequence with order min(8, L/4) (`switching.predict_ar`);",
         "  joint AR in the other outputs is one AR model per sample fitted on all its antenna-subcarrier series.", ""]
    for sec in ("Main table", "fig_per_step", "fig_history_length", "fig_chronos_variants"):
        items = [i for i in src.items if i["section"] == sec]
        L += [f"## {sec}", "", f"{len(items)} numbers.", "",
              "| Set | Item | Value | Source file | Line | Row key | Note |", "|---|---|---|---|---|---|---|"]
        for i in items:
            L.append(f"| {i['dataset']} | {i['item']} | {num(i['item'], i['value'])} | `{i['file']}` | {i['line']} | "
                     f"{i['key']} | {i['note']} |")
        L.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=RES)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = ["paper_table_main.csv", "RESULTS_SUMMARY.md"] + [
        f"{s}.{e}" for s in ("fig_per_step", "fig_history_length", "fig_chronos_variants") for e in ("png", "pdf")]
    if os.path.abspath(args.out) == os.path.abspath(RES):
        exist = [n for n in names if os.path.exists(os.path.join(args.out, n))]
        if exist:
            sys.exit(f"STOP: already in {RES}/, not overwritten: {', '.join(exist)}")

    src = Sources()
    rows, worst_check = main_table(src)
    written = [os.path.join(args.out, "paper_table_main.csv")]
    write_table(rows, written[0])
    print_table(rows)
    print(f"\naggregation check (joint AR test half vs Task 04, hold all samples vs Task 03): "
          f"largest relative difference {worst_check:.2e}")

    plt = setup_matplotlib()
    fig_per_step(plt, src, args.out, written)
    fig_history_length(plt, src, args.out, written)
    n_grouped = fig_chronos_variants(plt, src, args.out, written)
    path = os.path.join(args.out, "RESULTS_SUMMARY.md")
    write_summary(src, path, rows, n_grouped, worst_check)
    written.append(path)
    for sec in ("Main table", "fig_per_step", "fig_history_length", "fig_chronos_variants"):
        print(f"{sec}: {sum(i['section'] == sec for i in src.items)} numbers listed")
    print("\nfiles written:")
    for p in written:
        print(f"  {p}  {os.path.getsize(p)} bytes")


if __name__ == "__main__":
    main()

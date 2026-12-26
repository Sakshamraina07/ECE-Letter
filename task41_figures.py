"""Task 41: the two figures of version 8.0 of the letter. task27_figures.py (version 7) is left as it is.

    python task41_figures.py

Reads (never modifies): results/task27_distribution.csv and results/task41_pooled.csv (pooled_db); the verdicts of "ar_vp - model" at step 1 from
    results/task27_pairs.csv (released inputs) and, for the two measured sets with the four noisy copies averaged, from results/task36_diffs.csv (input
    "averaged"); results/kaggle_task25_steps.csv, results/task39_steps.csv (pad_ps per step), results/kaggle_task25_rate_steps.csv,
    results/task34_vp_rate_steps.csv.
Writes: paper/figs/fig_gap_vs_hold_v8.{pdf,png}   3.5 x 2.05 in
        paper/figs/fig_per_step_v8.{pdf,png}      3.5 x 2.7 in
        results/task41_fig_gap_vs_hold_values.csv, results/task41_fig_per_step_values.csv   (every plotted value)
A results/ file that already exists is left alone: the script stops unless the new content is byte-identical.

fig_gap_vs_hold_v8: one point per set with history = horizon = half the samples at 20 dB.
    x = step-1 NMSE of hold (dB); y = step-1 NMSE of VP (ar_vp) minus that of the model (dB); below zero VP is better. Filled marker = verdict better or worse,
    open marker = tied (wider of the paired and the circular-block 95 % interval, 2,000 resamples, seed 1234).
    Series: WiFo on the 18 WiFo sets (u3_s20_r50); WiFo-2 on the 11 WiFo sets whose configuration is not one of its pretraining sets and on the 7 that are
    (u3b_s20_r50; D3, D4, D7, D8, D12, D15, D16: WiFo Table 1 against WiFo-2 preprint Table 7); WiFo-2 on its five multi-antenna sets (u1_s20_r50); WiFo-2 on
    the two measured sets with the four noisy copies averaged (Task 36).
fig_per_step_v8, group u1_s20_r50, DEC3 (O1drone) and QC17 (D17). Top: NMSE per step of ar_vp, pad_ps (PAD-N), ar_dds_nz, model, blend_holddd_nz_fit, blend_dds_nz_fit.
    Bottom: multi-user rate loss per step at gamma 10 dB, four users, for ar_vp (task34_vp_rate_steps.csv) and ar_dds, model, blend_holddd_nz_fit,
    blend_dds_nz_fit (kaggle_task25_rate_steps.csv; ar_dds is the predictor of ar_dds_nz). No measured set is shown: Task 36 stores no per-step values for
    the averaged copies.
Style: that of task27_figures.py (Times New Roman, or TeX Gyre Termes where it is missing; 8 pt, thin lines, inward ticks, light grid; blue WiFo-2, orange VP,
    magenta Ctrl, green Blend-N, violet AR-N), grey for PAD-N; in Fig. 1 magenta marks the seven sets with a pretraining configuration.
"""
import csv
import io
import os
import re
import sys

import numpy as np
import pandas as pd

R, P = "results", "paper"
FIG1 = os.path.join(P, "figs", "fig_gap_vs_hold_v8")
FIG2 = os.path.join(P, "figs", "fig_per_step_v8")
os.makedirs(os.path.join(P, "figs"), exist_ok=True)


def stop(msg):
    sys.exit("STOP: " + msg)


pairs = pd.read_csv(os.path.join(R, "task27_pairs.csv"))
dist = pd.concat([pd.read_csv(os.path.join(R, "task27_distribution.csv"))[["group", "set", "method", "statistic", "pooled_db"]],
                  pd.read_csv(os.path.join(R, "task41_pooled.csv"))], ignore_index=True)
t36d = pd.read_csv(os.path.join(R, "task36_diffs.csv"))
steps = pd.concat([pd.read_csv(os.path.join(R, "kaggle_task25_steps.csv")), pd.read_csv(os.path.join(R, "task39_steps.csv"))], ignore_index=True)
rsteps = pd.read_csv(os.path.join(R, "kaggle_task25_rate_steps.csv"))
vsteps = pd.read_csv(os.path.join(R, "task34_vp_rate_steps.csv"))
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
MEASURED = ("RM_070703", "RM_070704")
MULTI = ("SionnaRT15", "O1drone", "D17", "D18", "D19")
MATCHED = ("D3", "D4", "D7", "D8", "D12", "D15", "D16")
SETS18 = [f"D{i}" for i in range(1, 19)]


def one(df, **flt):
    m = df
    for k, v in flt.items():
        m = m[m[k] == v]
    if len(m) != 1:
        stop(f"{len(m)} rows for {flt}")
    return m.iloc[0]


def pooled(group, d, method):
    return float(one(dist, group=group, set=d, method=method, statistic="step1").pooled_db)


# ----------------------------------------------------------------------------- Fig. 1 data
SERIES = (("WiFo, D1--D18", "u3_s20_r50", SETS18, "released"),
          ("WiFo-2, 11 other", "u3b_s20_r50", [d for d in SETS18 if d not in MATCHED], "released"),
          ("WiFo-2, 7 pretraining config.", "u3b_s20_r50", list(MATCHED), "released"),
          ("WiFo-2, own 5 sets", "u1_s20_r50", list(MULTI), "released"),
          ("WiFo-2, measured", "u1_s20_r50", list(MEASURED), "averaged"))
rows1, PTS = [], []
for sname, grp, sets, form in SERIES:
    for d in sets:
        dd = d + "|averaged" if form == "averaged" else d
        hold, vp, mod = (pooled(grp, dd, m) for m in ("hold", "ar_vp", "model"))
        if form == "averaged":
            pr = one(t36d, unit=f"u1_{d}_s20_r50", input="averaged", statistic="step1", method_a="ar_vp", method_b="model")
        else:
            pr = one(pairs, group=grp, set=d, statistic="step1", method_a="ar_vp", method_b="model")
        y = float(pr.a_minus_b_db)
        if abs(y - (vp - mod)) > 1.1e-4:
            stop(f"{grp} {dd}: pair difference {y} does not match the pooled values {vp - mod}")
        sig = pr.verdict != "tied"
        name = PAPER[d] if grp.startswith("u1") else d
        PTS.append((sname, name, hold, y, sig))
        rows1.append([sname, grp, d, name, form, f"{hold:.6f}", f"{vp:.6f}", f"{mod:.6f}", f"{y:.4f}", pr.wide_lo, pr.wide_hi, pr.verdict, int(sig)])
if len(PTS) != 43:
    stop(f"{len(PTS)} points in Fig. 1, expected 43")

# ----------------------------------------------------------------------------- Fig. 2 data
PANELS = (("O1drone", "DEC3"), ("D17", "QC17"))
G2 = "u1_s20_r50"
TOP = (("ar_vp", "VP"), ("pad_ps", "PAD-N"), ("ar_dds_nz", "AR-N"), ("model", "WiFo-2"), ("blend_holddd_nz_fit", "Ctrl"), ("blend_dds_nz_fit", "Blend-N"))
BOT = (("ar_vp", "VP"), ("ar_dds", "AR-N"), ("model", "WiFo-2"), ("blend_holddd_nz_fit", "Ctrl"), ("blend_dds_nz_fit", "Blend-N"))
rows2, NM, RL, USERS = [], {}, {}, {}
for d, nm in PANELS:
    for m, _ in TOP:
        a = steps[(steps.group == G2) & (steps.set == d) & (steps.method == m)].sort_values("step")
        if a.step.tolist() != list(range(1, 9)):
            stop(f"steps of {d} {m} are not 1..8")
        NM[(d, m)] = a.nmse_db.to_numpy(float)
        rows2 += [[nm, d, "nmse_db", m, k + 1, f"{NM[(d, m)][k]:.4f}", "", "task39_steps.csv" if m == "pad_ps" else "kaggle_task25_steps.csv", G2] for k in range(8)]
    sub = rsteps[(rsteps.group == G2) & (rsteps.set == d)]
    U = int(max(sub.users))
    USERS[d] = U
    for m, _ in BOT:
        if m == "ar_vp":
            b = vsteps[(vsteps.group == G2) & (vsteps.set == d) & (vsteps.users == U) & (vsteps.gamma_db == 10) & (vsteps.method == m)].sort_values("step")
            col, src = "rate_loss", "task34_vp_rate_steps.csv"
        else:
            b = sub[(sub.users == U) & (sub.method == m)].sort_values("step")
            col, src = "rate_loss_10db", "kaggle_task25_rate_steps.csv"
        if b.step.tolist() != list(range(1, 9)):
            stop(f"rate steps of {d} {m} are not 1..8")
        RL[(d, m)] = b[col].to_numpy(float)
        rows2 += [[nm, d, "rate_loss_gamma10_bit_s_Hz_per_user", m, k + 1, f"{RL[(d, m)][k]:.6f}", U, src, G2] for k in range(8)]

# ----------------------------------------------------------------------------- CSVs (new files only)
written = []


def write_once(path, head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    text = buf.getvalue()
    if os.path.exists(path):
        if open(path, newline="").read() != text:
            stop(f"{path} exists with different content; nothing is overwritten")
        print(f"  {path}: exists, identical, left as it is")
    else:
        with open(path, "x", newline="") as f:
            f.write(text)
        print(f"  {path}: written ({len(rows)} rows, {os.path.getsize(path):,} bytes)")
    written.append(path)


print("FILES")
write_once(os.path.join(R, "task41_fig_gap_vs_hold_values.csv"),
           ["series", "group", "set_repository", "set_plotted", "input", "hold_step1_db", "vp_step1_db", "model_step1_db", "vp_minus_model_db", "wide_lo", "wide_hi",
            "verdict", "filled"], rows1)
write_once(os.path.join(R, "task41_fig_per_step_values.csv"), ["panel", "set_repository", "quantity", "method", "step", "value", "users", "file", "group"], rows2)

# ----------------------------------------------------------------------------- style (as task27_figures.py)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, GRID = "#191919", "#dddddd"
COL = {"model": "#1b64be", "ar_vp": "#d9541e", "blend_holddd_nz_fit": "#a3217a", "blend_dds_nz_fit": "#1f8a5a", "ar_dds_nz": "#7a52c7", "ar_dds": "#7a52c7",
       "pad_ps": "#707070", "wifo": "#d9541e", "matched": "#a3217a"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3.0,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.direction": "in", "ytick.direction": "in", "grid.color": GRID, "grid.linewidth": 0.4,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
})
from matplotlib import font_manager as _fm
print(f"\nFIGURES matplotlib {matplotlib.__version__}, serif font file in use: {os.path.basename(_fm.findfont(_fm.FontProperties(family='serif')))}")

STYLE = {"ar_vp": dict(marker="o", mfc="white", mew=0.8), "ar_dds_nz": dict(marker="^", mfc="white", mew=0.8, ms=3.4),
         "ar_dds": dict(marker="^", mfc="white", mew=0.8, ms=3.4), "model": dict(marker="s", ms=2.6), "pad_ps": dict(marker="D", mfc="white", mew=0.8, ms=2.6),
         "blend_holddd_nz_fit": dict(marker="o"), "blend_dds_nz_fit": dict(marker="^", ms=3.4)}

# ----------------------------------------------------------------------------- Fig. 1
fig, ax = plt.subplots(figsize=(3.5, 2.05))
SER_STYLE = {"WiFo, D1--D18": dict(color=COL["wifo"], marker="o", ms=3.0),
             "WiFo-2, 11 other": dict(color=COL["model"], marker="s", ms=2.7),
             "WiFo-2, 7 pretraining config.": dict(color=COL["matched"], marker="s", ms=2.7),
             "WiFo-2, own 5 sets": dict(color=COL["model"], marker="^", ms=3.6),
             "WiFo-2, measured": dict(color=COL["model"], marker="D", ms=3.0)}
LEG = {"WiFo, D1--D18": "WiFo", "WiFo-2, 11 other": "WiFo-2", "WiFo-2, 7 pretraining config.": "WiFo-2, matched",
       "WiFo-2, own 5 sets": "WiFo-2, own sets", "WiFo-2, measured": "WiFo-2, measured"}
ys = np.array([p[3] for p in PTS])
xs = np.array([p[2] for p in PTS])
ax.axhline(0.0, color=INK, lw=0.6, zorder=1)
for sname, _, _, _ in SERIES:
    for sig in (True, False):
        pts = [p for p in PTS if p[0] == sname and p[4] == sig]
        if not pts:
            continue
        st = dict(SER_STYLE[sname])
        ms, c = st.pop("ms"), st.pop("color")
        ax.plot([p[2] for p in pts], [p[3] for p in pts], ls="none", color=c, ms=ms, mfc=(c if sig else "white"), mec=c, mew=0.8, zorder=3, **st)
ax.grid(True)
ax.set_axisbelow(True)
ax.tick_params(pad=1.5)
ax.set_xlabel("Step-1 NMSE of hold (dB)", labelpad=1.5)
ax.set_ylabel("Step-1 NMSE, VP $-$ model (dB)", labelpad=1.5)
ax.yaxis.set_major_locator(plt.MaxNLocator(7, integer=True))
ax.xaxis.set_major_locator(plt.MaxNLocator(7, integer=True))
x0, x1 = xs.min(), xs.max()
ax.set_xlim(x0 - 0.04 * (x1 - x0), x1 + 0.04 * (x1 - x0))
ylo, yhi = ys.min(), ys.max()
ax.set_ylim(ylo - 0.06 * (yhi - ylo), yhi + 0.06 * (yhi - ylo))
handles = [Line2D([], [], ls="none", mfc=c["color"], mec=c["color"], mew=0.8, **{k: v for k, v in c.items() if k != "color"}, label=LEG[n]) for n, c in SER_STYLE.items()]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.555, 1.012), handlelength=0.9, columnspacing=0.7, handletextpad=0.2,
           labelspacing=0.3)
fig.subplots_adjust(left=0.115, right=0.99, bottom=0.18, top=0.825)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG1}.{ext}", dpi=300)
    written.append(f"{FIG1}.{ext}")
plt.close(fig)

# ----------------------------------------------------------------------------- Fig. 2
fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.7), sharex=True)
hh = {}
for i, (store, ylab, meths) in enumerate(((NM, "NMSE (dB)", TOP), (RL, "Rate loss (bit/s/Hz)", BOT))):
    for j, (d, nm) in enumerate(PANELS):
        ax = axes[i, j]
        for m, lab in meths:
            st = dict(STYLE[m])
            z = 4 if m == "blend_dds_nz_fit" else 3
            hh[lab], = ax.plot(range(1, 9), store[(d, m)], color=COL[m], ms=st.pop("ms", 2.8), zorder=z, label=lab, lw=0.9, **st)
        ax.set_xticks([1, 4, 8])
        ax.set_xlim(0.4, 8.6)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(pad=1.5)
        if j == 0:
            ax.set_ylabel(ylab, labelpad=1.5)
        if i == 0:
            ax.text(0.94, 0.06, nm, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")
        else:
            ax.text(0.06, 0.94, nm + f", $U={USERS[d]}$", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
            ax.set_xlabel("Future step")
fig.legend(handles=[hh[lab] for _, lab in TOP], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.54, 1.008), handlelength=1.2, columnspacing=0.5,
           handletextpad=0.3)
fig.subplots_adjust(left=0.135, right=0.99, bottom=0.125, top=0.905, wspace=0.38, hspace=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG2}.{ext}", dpi=300)
    written.append(f"{FIG2}.{ext}")
plt.close(fig)

for f in (FIG1, FIG2):
    b = open(f + ".pdf", "rb").read()
    mb = re.search(rb"/MediaBox\s*\[([^\]]*)\]", b).group(1).decode().split()
    w, h = float(mb[2]) - float(mb[0]), float(mb[3]) - float(mb[1])
    print(f"  {f}.pdf: MediaBox {w:.1f} x {h:.1f} pt = {w / 72:.3f} x {h / 72:.3f} in")
print("\nFig. 1 points (series: n, filled / open, range of y in dB):")
for sname, _, _, _ in SERIES:
    s = [p for p in PTS if p[0] == sname]
    print(f"  {sname:<30} {len(s)}  {sum(p[4] for p in s)} / {sum(not p[4] for p in s)}   y {min(p[3] for p in s):+.2f} to {max(p[3] for p in s):+.2f}")
print("\nFILES WRITTEN")
for p in written:
    print("  ", p, f"{os.path.getsize(p):,} bytes")

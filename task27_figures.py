"""Task 27, item G: the two figures of the letter (this file: version 7.0 of the text, Task 37).

    python task27_figures.py

Reads (never modifies): results/task27_pairs.csv (ar_vp - model, step 1, with the verdict of the project's bootstrap rule), results/task27_distribution.csv (pooled_db),
    results/kaggle_task25_steps.csv, results/kaggle_task25_rate_steps.csv, results/task34_vp_rate_steps.csv (rate loss of ar_vp per step, Task 34).
Writes: paper/figs/fig_gap_vs_hold_v6.{pdf,png}   3.5 x 2.2 in
        paper/figs/fig_per_step_v6.{pdf,png}      3.5 x 2.9 in
        results/task27_fig_gap_vs_hold_values.csv, results/task27_fig_per_step_values.csv   (every plotted value)
A results/ file that already exists is left alone: the script stops unless the new content is byte-identical.

fig_gap_vs_hold_v6: one point per cell with history = horizon at 20 dB (groups u3_s20_r50: WiFo on 18 sets; u3b_s20_r50: WiFo-2 on the same 18 sets; u1_s20_r50: WiFo-2 on 7 sets).
    x = step-1 NMSE of hold (dB); y = step-1 NMSE of VP (ar_vp) minus that of the model (dB); below zero VP is better. Filled marker = verdict better or worse,
    open marker = tied (wider of the paired and the circular-block 95 % interval, 2,000 resamples, seed 1234).
fig_per_step_v6, group u1_s20_r50. Top: NMSE per step of hold, ar_vp, ar_dds_nz, model, blend_holddd_nz_fit, blend_dds_nz_fit on RMC8 (RM_070703) and QC17 (D17).
    Bottom: multi-user rate loss per step at gamma 10 dB, largest user count of the set, on DEC3 (O1drone) and QC17 (D17), for ar_vp (task34_vp_rate_steps.csv) and for ar_dds,
    model, blend_holddd_nz_fit, blend_dds_nz_fit (kaggle_task25_rate_steps.csv, rate_loss_10db). The unit files hold no rate for ar_dds_nz, so the AR-N curve of the bottom
    row is ar_dds (the same predictor in every cell). Version 7.0: the bottom row no longer shows RMC8, a single-antenna link stored as four identical antennas (Task 36),
    for which a multi-user rate is not defined; it gains the VP curve; the lettering is 8 pt and the panel names of the top row are at the lower right.
Style: that of task22_figures.py (Times serif, 8 pt since version 7, thin lines, inward ticks, light grid); the colours of the five hues validated there (blue WiFo-2, orange AR alone, magenta blend,
green noise-aware blend, violet noise-aware AR; scripts/validate_palette.js of the dataviz skill passes the order blue, orange, magenta, green, violet, and the pair blue, orange used for the gap
figure), grey for hold. Shape carries the rest: open marker = predictor alone, filled = blend, circle = standard, triangle = noise-aware.
"""
import csv
import io
import os
import re
import sys

import numpy as np
import pandas as pd

R, P = "results", "paper"
FIG1 = os.path.join(P, "figs", "fig_gap_vs_hold_v6")
FIG2 = os.path.join(P, "figs", "fig_per_step_v6")
os.makedirs(os.path.join(P, "figs"), exist_ok=True)


def stop(msg):
    sys.exit("STOP: " + msg)


pairs = pd.read_csv(os.path.join(R, "task27_pairs.csv"))
dist = pd.read_csv(os.path.join(R, "task27_distribution.csv"))
steps = pd.read_csv(os.path.join(R, "kaggle_task25_steps.csv"))
rsteps = pd.read_csv(os.path.join(R, "kaggle_task25_rate_steps.csv"))
vsteps = pd.read_csv(os.path.join(R, "task34_vp_rate_steps.csv"))          # rate loss of ar_vp per step (Task 34), gamma 10 dB
PAPER = {"RM_070703": "RMC8", "RM_070704": "RMC9", "SionnaRT15": "RTC3", "O1drone": "DEC3", "D17": "QC17", "D18": "QC18", "D19": "QC19"}
MEASURED = ("RM_070703", "RM_070704")


def one(df, **flt):
    m = df
    for k, v in flt.items():
        m = m[m[k] == v]
    if len(m) != 1:
        stop(f"{len(m)} rows for {flt}")
    return m.iloc[0]


# ----------------------------------------------------------------------------- Fig. 1 data
SERIES = (("WiFo, 18 sets", "u3_s20_r50", [f"D{i}" for i in range(1, 19)]),
          ("WiFo-2, 18 sets", "u3b_s20_r50", [f"D{i}" for i in range(1, 19)]),
          ("WiFo-2, 7 sets", "u1_s20_r50", list(PAPER)))
rows1, PTS = [], []
for sname, grp, sets in SERIES:
    for d in sets:
        pr = one(pairs, group=grp, set=d, statistic="step1", method_a="ar_vp", method_b="model")
        hold = float(one(dist, group=grp, set=d, method="hold", statistic="step1").pooled_db)
        vp = float(one(dist, group=grp, set=d, method="ar_vp", statistic="step1").pooled_db)
        mod = float(one(dist, group=grp, set=d, method="model", statistic="step1").pooled_db)
        y = float(pr.a_minus_b_db)
        if abs(y - (vp - mod)) > 1.1e-4:
            stop(f"{grp} {d}: pair difference {y} does not match the pooled values {vp - mod}")
        sig = pr.verdict != "tied"
        kind = "measured" if (grp == "u1_s20_r50" and d in MEASURED) else "standard"
        name = PAPER[d] if grp.startswith("u1") else d
        PTS.append((sname, name, hold, y, sig, kind))
        rows1.append([sname, grp, d, name, kind, hold, vp, mod, y, pr.wide_lo, pr.wide_hi, pr.verdict, int(sig)])
if len(PTS) != 43:
    stop(f"{len(PTS)} points in Fig. 1, expected 43")

# ----------------------------------------------------------------------------- Fig. 2 data
# version 7: the rate row shows two multi-antenna sets. The measured sets are single-antenna links stored as four identical antennas (Task 36), so a
# multi-user rate is not defined for them; the rate row also gains the VP curve (Task 34).
PANELS_TOP = (("RM_070703", "RMC8"), ("D17", "QC17"))
PANELS_BOT = (("O1drone", "DEC3"), ("D17", "QC17"))
G2 = "u1_s20_r50"
TOP = (("hold", "Hold"), ("ar_vp", "VP"), ("ar_dds_nz", "AR-N"), ("model", "WiFo-2"), ("blend_holddd_nz_fit", "Ctrl"), ("blend_dds_nz_fit", "Blend-N"))
BOT = (("ar_vp", "VP"), ("ar_dds", "AR-N"), ("model", "WiFo-2"), ("blend_holddd_nz_fit", "Ctrl"), ("blend_dds_nz_fit", "Blend-N"))
rows2, NM, RL, USERS = [], {}, {}, {}
for d, nm in PANELS_TOP:
    for m, _ in TOP:
        a = steps[(steps.group == G2) & (steps.set == d) & (steps.method == m)].sort_values("step")
        if a.step.tolist() != list(range(1, 9)):
            stop(f"steps of {d} {m} are not 1..8")
        NM[(d, m)] = a.nmse_db.to_numpy(float)
        rows2 += [[nm, d, "nmse_db", m, k + 1, f"{NM[(d, m)][k]:.4f}", "", "kaggle_task25_steps.csv", G2] for k in range(8)]
for d, nm in PANELS_BOT:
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


def csv_text(head, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()


def write_once(path, head, rows):
    text = csv_text(head, rows)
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
write_once(os.path.join(R, "task27_fig_gap_vs_hold_values.csv"),
           ["series", "group", "set_repository", "set_plotted", "marker_kind", "hold_step1_db", "vp_step1_db", "model_step1_db", "vp_minus_model_db", "wide_lo", "wide_hi",
            "verdict", "filled"], rows1)
write_once(os.path.join(R, "task27_fig_per_step_values.csv"),
           ["panel", "set_repository", "quantity", "method", "step", "value", "users", "file", "group"], rows2)

# ----------------------------------------------------------------------------- style (as task22_figures.py)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, GRID = "#191919", "#dddddd"
COL = {"model": "#1b64be", "ar_vp": "#d9541e", "blend_holddd_nz_fit": "#a3217a", "blend_dds_nz_fit": "#1f8a5a", "ar_dds_nz": "#7a52c7", "ar_dds": "#7a52c7",
       "hold": "#707070", "wifo": "#d9541e"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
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
         "ar_dds": dict(marker="^", mfc="white", mew=0.8, ms=3.4), "model": dict(marker="s", ms=2.6),
         "blend_holddd_nz_fit": dict(marker="o"), "blend_dds_nz_fit": dict(marker="^", ms=3.4), "hold": dict(marker="x", mew=0.8, ms=3.0)}

# ----------------------------------------------------------------------------- Fig. 1
fig, ax = plt.subplots(figsize=(3.5, 2.2))
SER_STYLE = {"WiFo, 18 sets": dict(color=COL["wifo"], marker="o", ms=3.0),
             "WiFo-2, 18 sets": dict(color=COL["model"], marker="s", ms=2.7),
             "WiFo-2, 7 sets": dict(color=COL["model"], marker="^", ms=3.6)}
MEAS_STYLE = dict(color=COL["model"], marker="D", ms=3.0)
ys = np.array([p[3] for p in PTS])
xs = np.array([p[2] for p in PTS])
ax.axhline(0.0, color=INK, lw=0.6, zorder=1)
for sname, _, _ in SERIES:
    for kind in ("standard", "measured"):
        for sig in (True, False):
            sel = [p for p in PTS if p[0] == sname and p[5] == kind and p[4] == sig]
            if not sel:
                continue
            st = dict(MEAS_STYLE if kind == "measured" else SER_STYLE[sname])
            ms, c = st.pop("ms"), st.pop("color")
            ax.plot([p[2] for p in sel], [p[3] for p in sel], ls="none", color=c, ms=ms, mfc=(c if sig else "white"), mec=c, mew=0.8, zorder=3, **st)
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
handles = [Line2D([], [], ls="none", mfc=c["color"], mec=c["color"], mew=0.8, **{k: v for k, v in c.items() if k != "color"}, label=n) for n, c in SER_STYLE.items()]
handles.append(Line2D([], [], ls="none", mfc=MEAS_STYLE["color"], mec=MEAS_STYLE["color"], mew=0.8, marker="D", ms=3.0, label="WiFo-2, measured"))
handles.append(Line2D([], [], ls="none", marker="o", ms=3.0, mfc=INK, mec=INK, mew=0.8, label="significant"))
handles.append(Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=INK, mew=0.8, label="tied"))
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.56, 1.012), handlelength=1.0, columnspacing=1.0, handletextpad=0.4,
           labelspacing=0.3)
fig.subplots_adjust(left=0.115, right=0.99, bottom=0.17, top=0.835)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG1}.{ext}", dpi=300)
    written.append(f"{FIG1}.{ext}")
plt.close(fig)

# ----------------------------------------------------------------------------- Fig. 2
fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True)
hh = {}
for i, (store, ylab, meths, panels) in enumerate(((NM, "NMSE (dB)", TOP, PANELS_TOP), (RL, "Rate loss (bit/s/Hz)", BOT, PANELS_BOT))):
    for j, (d, nm) in enumerate(panels):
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
        if i == 0:                                            # top row: lower right, clear of the curves
            ax.text(0.94, 0.06, nm, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")
        else:
            ax.text(0.06, 0.94, nm + f", $U={USERS[d]}$", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
        if i == 1:
            ax.set_xlabel("Future step")
fig.legend(handles=[hh[lab] for _, lab in TOP], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.54, 1.008), handlelength=1.2, columnspacing=0.6,
           handletextpad=0.3)
fig.subplots_adjust(left=0.135, right=0.99, bottom=0.115, top=0.91, wspace=0.38, hspace=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG2}.{ext}", dpi=300)
    written.append(f"{FIG2}.{ext}")
plt.close(fig)

# ----------------------------------------------------------------------------- page sizes of the PDFs
for f in (FIG1, FIG2):
    b = open(f + ".pdf", "rb").read()
    mb = re.search(rb"/MediaBox\s*\[([^\]]*)\]", b).group(1).decode().split()
    w, h = float(mb[2]) - float(mb[0]), float(mb[3]) - float(mb[1])
    print(f"  {f}.pdf: MediaBox {w:.1f} x {h:.1f} pt = {w / 72:.3f} x {h / 72:.3f} in")
print("\nFig. 1 points (series: n, filled / open, range of y in dB):")
for sname, _, _ in SERIES:
    s = [p for p in PTS if p[0] == sname]
    print(f"  {sname:<16} {len(s)}  {sum(p[4] for p in s)} / {sum(not p[4] for p in s)}   y {min(p[3] for p in s):+.2f} to {max(p[3] for p in s):+.2f}")
print("\nFILES WRITTEN")
for p in written:
    print("  ", p, f"{os.path.getsize(p):,} bytes")

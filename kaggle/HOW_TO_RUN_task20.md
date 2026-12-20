# Task 20 on Kaggle (stabilised noise-aware joint AR, on top of Tasks 15b and 17b): how to run it

This is an add-on run, like Task 17. It reuses the `wireless_tsfm_code_task15b` folder that is already in your Kaggle dataset `wireless-tsfm-code` (the 82 MB zip with the Task 15b code and the WiFo-Base
weights), so **you upload one small zip (72 KB), not the 82 MB again.** No file of Task 15b or Task 17 is changed; every new file has a `task20` name. The notebook has the conventions of Tasks 11c, 15b and 17:
a switch `MODE = "TINY"` / `"FULL"`, units saved one by one and skipped when the notebook is run again, files found by name under `/kaggle/input` and checked by sha256, and a `STOP:` message that names the file or the gate.
It was run end to end on the laptop in TINY mode three times (CPU, Tiny-dense WiFo-2 checkpoint, 32 samples): normal; with WiFo-2 inside `torch.autocast("cpu", dtype=torch.bfloat16)`; and with that plus `einsum` returning
bfloat16 inside autocast as it does on CUDA. All three ended with `TINY RUN OK (laptop dry run: ...)`. It has **not** run on a GPU (there is none on the laptop), so the TINY run on Kaggle is the first test on the GPU. Do not skip it.

## What is new against Task 17b

Everything of Task 17b is repeated unchanged (the same 60 units, every Task 17 method, the statistics, the per-step CSV files, the timing, the output layout). New:

1. **`ar_dds`** ("AR-N, stabilised"): exactly `ar_dd`, but before the fitted AR(p) of a sample is rolled forward, the roots of its characteristic polynomial `z^p - a_1 z^(p-1) - ... - a_p` (`a_j = w[p-j]`, the eigenvalues of the companion matrix)
   are computed and every root with modulus above 1 is moved radially onto the unit circle (`r -> r / |r|`); the coefficients are rebuilt from the roots (`numpy`-style polynomial from roots, highest power first). A sample with no root outside keeps its coefficients bit for bit,
   so for those samples `ar_dds` equals `ar_dd` exactly. (q, order) are chosen jointly on the selection half as for `ar_dd`, with the stabilised recursion in the scoring.
2. **`blend_dds_fit`, `blend_dds_w16`**: the blends of `ar_dds` with the model, weights as before (fitted on the selection half; first 16 samples).
3. **Multi-user rate** for `ar_dds`, `blend_dds_fit`, `blend_dds_w16` (all gammas and user counts as in Task 17).
4. **Diagnostics, NMSE only**: `ar_sel_s` (the plain joint AR with the same projection, at the order selected for `ar_sel`; it has no selection of its own) and `ar_dds_refl` (as `ar_dds`, but roots outside are reflected, `r -> 1 / conj(r)`; it has its own joint choice of (q, order), because the recursion differs).
5. **Per cell:** the share of test samples with at least one root outside the unit circle before the projection, and the median and maximum of the largest root modulus, for `ar_sel`, `ar_dd` (and `ar_dds`); for every method the median over test samples of the per-sample overall NMSE and the number of test samples whose
   overall error exceeds the signal power (per-sample overall ratio above 1); the timing of `ar_dds` with the root step reported separately.
6. **Pairs added to every table:** `ar_dds - ar_dd`, `ar_dds - ar_sel`, `ar_dds - model`, `blend_dds_fit - model`, `blend_dds_w16 - model`, `blend_dds_fit - blend_dd_fit`, `blend_dds_fit - blend_fit`, `blend_dds_fit - ar_dds`, `ar_sel_s - ar_sel` (the rate tables have all but the last).
7. **Gates G12 and G13** (below). G1, G5, G8, G9, G10, G11 and G-noise are kept.
8. **The last cell of the notebook now holds the tables, the zip and the verdict** (there is no separate last cell: on Kaggle the last cell was once turned into a text cell and did not run). The last printed line states the verdict in both modes:
   `TINY RUN OK` / `TINY RUN FAILED` or `FULL RUN OK (60 of 60 units, zip written)` / `FULL RUN NOT FINISHED`.

## What the notebook does

Same noise (seed 20261207, power reference = the whole test file, added to all time samples, only the history reaches the models), same splits (first half selects, second half tests), same order grid and same selection criterion as Task 15b.

| Unit | What | Cells |
|---|---|---|
| U1 | WiFo-2 (Base-Dense) on the 7 WiFo-2 sets x SNR {20, 10} dB x ratio {50%, 25%} | 28 |
| U1c | WiFo (first model) on the 7 WiFo-2 sets, 20 dB, both ratios (25% is not WiFo's training ratio; the output says so) | 14 |
| U3 | WiFo (first model) on its 18 test sets, 20 dB, ratio 50% | 18 |

Methods per cell, NMSE (21): hold, ar_sel, ar_dd, ar_auto, model, blend_fit, blend_w16, blend_dd_fit, blend_dd_w16, blend_auto_fit, blend_auto_w16, ar_ddk, hold_dd, ar_dd_q10, ar_dd_q25, ar_dd_q50 (these 16 are those of Task 17b) and ar_dds, blend_dds_fit, blend_dds_w16, ar_sel_s, ar_dds_refl (new).
Multi-user rate (11): hold, ar_sel, ar_dd, model, blend_fit, blend_dd_fit, blend_w16, blend_dd_w16 (Task 17b) and ar_dds, blend_dds_fit, blend_dds_w16. `ar_auto` and the `*_auto` blends are those of Task 17 (between `ar_sel` and `ar_dd`); `ar_dds` is not part of `ar_auto`.

**Gates.** A failed gate in FULL stops the notebook with a message that names it, after the unit has been saved.

| Gate | What | Limit |
|---|---|---|
| G12 | (self-test, before the units) on random AR polynomials of every order of the grid (1, 2, 4, 6): the companion roots equal `numpy.roots`; rebuilding the coefficients from the unmodified roots reproduces them (also against `numpy.poly`); after the projection every root has modulus at most 1 + 1e-9 (also for the roots of the rebuilt polynomial, on rows with well-separated roots); the reflection stays inside; rows without a root outside keep their coefficients bit for bit; fit + roll equal `baselines_wifo.predict_ar_joint` bit for bit. **Per cell:** in every block, order and q of the cell the rows without a root outside give exactly `ar_dd` (and `ar_sel_s` exactly `ar_sel`); every moved root has modulus at most 1 + 1e-9; the rebuilt polynomial vanishes at its roots (first block) | relative 1e-9; modulus 1e-9; rows that differ: 0 |
| G13 | every Task 17 method reproduces the imported Task 17 values in every cell: step-1 and overall NMSE of the 16 methods, the rate loss of the 8 Task 17 methods (all gammas, all user counts, step 1 and average) and the rate with perfect CSI, and the selected order of `ar_sel` (the other choices are printed). FULL: against the packed values (`results/kaggle_task17_cells.csv`, `kaggle_task17_rate.csv`); TINY: against `task17_core.run_cell17` replayed on the same blocks with the same model predictions | 0.01 dB; rate loss 2e-5 + 0.5% of the value; perfect-CSI rate 1e-5 |
| G9, G10, G11 | as in Task 17 (noise-aware AR with gain 1 equals `ar_sel`; Task 15b values; multi-user code with U = 1 against Task 15b's single-user rate loss) | 1e-9; 0.01 dB; 2e-5 + 0.5% / 1e-9 |
| G-noise, G5, G1, G8 | as in Task 15b (G5 now also checks the stabilised blend with forced weights 0 and 1) | |

## The files

Both are in this folder (`kaggle`). Hashes are of the files as built.

- `task20_kaggle.ipynb` (105,902 bytes, sha256 b611b5f02f2b0fbd3a07a50ae72315764ddabdae13eac9aa2680eb769b58b853). 10 cells, 9 of them code; the last cell is code and prints the verdict. The reference numbers are not inside it.
- `wireless_tsfm_code_task20.zip` (72,186 bytes, sha256 30fc639506d997c46f9d4532cdcd7e943eb9a3291d1913beafe5289791098f13). Kaggle unpacks an uploaded zip into a folder named after it: `wireless_tsfm_code_task20`. It holds three files:
  - `task20_core.py` (47,063 bytes, sha256 73458bfd1bd63adb03a8bd7feb6ce5bedc91fe5bf28f385e38140c6ffdd2086a);
  - `task17_core.py` (44,715 bytes, sha256 440e9d205516b959166f54dc62630a28b7bdd1373ac1ec7a1d8582d46b1d6441), the file that the Task 17 run used, unchanged (the add-on carries it so that it does not depend on the old Task 17 folder);
  - `task20_reference.json.gz` (45,170 bytes, sha256 8ba75e21314bdb43aa4029ca6f1998959b9a663c98f70db4aa93f0344baa4249; decompressed sha256 256635b4373abe87b3eaf8984b1ca37805ee6290818d4fac57fbfc50ed6b9220): the pins of Task 15b (WiFo-2 and WiFo files), the sha256 of the nine code files, the Task 15b values of the 60 cells for G10 and of 46 cells for G11,
    the imported Task 17 values of the 60 cells for G13 (960 NMSE values, 2,835 rate values), and the time estimates.

Everything else is found in the folder `wireless_tsfm_code_task15b` (already in your dataset) by sha256: `switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `baselines_wifo.py`, `fair_wifo.py`, `task15b_core.py`, `task15b_bf16_force.py`, and the folder `WiFo/` with the official code and `wifo_base.pkl`.
Kaggle's menus change from time to time. The labels below are those of `HOW_TO_RUN_task17.md`, which worked. If a button is not where the step says, look for the same word elsewhere on the page.

## A. Upload the add-on zip as a new version of the dataset `wireless-tsfm-code`

1. Left menu **Datasets**, or your picture -> **Your Work** -> **Datasets**; open `wireless-tsfm-code`.
2. Click **New Version**.
3. Drag `wireless_tsfm_code_task20.zip` into the box (or **Upload more files** / **Browse Files**). Kaggle unpacks it (72 KB). The new version holds this zip's files **and** the files of the older versions (including `wireless_tsfm_code_task17`). Nothing needs to be deleted and **nothing else is uploaded**.
4. Check that the file list shows the new folder `wireless_tsfm_code_task20` (3 files) **and** the old folder `wireless_tsfm_code_task15b` with `task15b_core.py` and a folder `WiFo` that holds `wifo_base.pkl`. Keep visibility **Private**.
   If the folder `wireless_tsfm_code_task15b` is not there (the dataset was recreated), upload `wireless_tsfm_code_task15b.zip` (82 MB, same folder) in the same version. If one of the two folders is missing, the notebook stops in its second code cell (reference numbers) with `not found:` or `content differs:` and the folder it searched, before anything is installed or downloaded.
5. Version notes: `add task20 package`. Click **Create**. Wait until the page shows the new version.

## B. Create the notebook

6. Left menu **Code** -> **New Notebook** -> **File** -> **Import Notebook** -> `task20_kaggle.ipynb` from this folder -> **Import** (10 cells; the first is the title "Task 20"). Do not edit the Task 15b or Task 17 notebooks.

## C. Attach the dataset, switch on GPU and internet

7. Right-hand panel -> **Input** -> **Add Input** -> **Your Work** -> `wireless-tsfm-code` -> **+**. Do **not** attach outputs of earlier tasks. If the dataset is listed already, check that it is the **newest version** (three dots -> update).
   The cell "reference numbers" must print `reference numbers from /kaggle/input/.../wireless_tsfm_code_task20/task20_reference.json.gz (sha256 equal): ... Task 15b values of 60 cells (G10) and 46 cells (G11); Task 17 values of 60 cells (G13)`, followed by `add-on folder: ...`.
8. Same panel -> **Session options** -> **Accelerator** -> **GPU T4 x2** (one GPU is used). **Internet** -> **on** (the notebook downloads the WiFo-2 code, the WiFo-2 checkpoint and the test files, and checks each by sha256 or git blob id, as in Task 15b).

## D. The TINY run, in the editor (estimate 8.1 minutes, range 3.4 to 21.5)

9. The first line of the first code cell is `MODE = "TINY"` (as delivered). Leave it. In the editor use **Run** -> **Run All** (not Save Version).
10. What TINY does: the real installs and downloads (WiFo-2 checkpoint Base-Dense 65.9 MB; test files RM_070703 65.5 MB and D17 131 MB; WiFo test sets D3 and D5; 485 MB in all), a pre-flight (one range request for each of the 26 files of the whole plan), then every unit on
    **64 samples** of RM_070703 and D17 (U1: 8 cells, U1c: 4 cells) and of D3 and D5 (U3: 2 cells): 14 units. Units and outputs go to `/kaggle/working/task20_tiny_base` and `/kaggle/working/task20_tiny_outputs.zip`, never to the folder of the FULL run.
    Numbers from TINY are not results. In TINY, G10 and G11 compare with Task 15b's own `run_cell`, and G13 with Task 17's own `run_cell17`, replayed on the same 64 samples with the same model predictions (the packed full-file values cannot be compared with 64 samples); in FULL they use the packed values.
11. The run ends with one of these as the very last line (the verdict cell is the last cell; it prints the tables, writes the zip, then the verdict):
    - `TINY RUN OK`: go to part E.
    - `TINY RUN FAILED` (above it: `TINY RUN FAILED: <n> thing(s) did not work:` and a numbered list). Copy the list and the file `/kaggle/working/task20_tiny_base/out/kaggle_task20_log.txt` (right-hand panel -> Data -> Output, or `!cat` it in a new cell) into the planning chat. **Do not start FULL.**
    - `TINY RUN OK (CPU only: the GPU path was NOT tested; ...)`: the session had no GPU. That is not enough: set the accelerator and run TINY again.
    A `STOP:` in an early cell (reference file, project code, WiFo code, WiFo-2 code, checkpoint, installs, pre-flight) ends the run at once; the message starts with `not found:` or `content differs:` and says which file and where.
12. What a good TINY output looks like: the cell "reference numbers" prints the estimate table of this TINY run; the cell "environment" prints `GPU used by this notebook: [...Tesla T4...]` and the autocast probe; the cell "models" prints
    `G1 WiFo-2 parameter count and keys: passed: 16,462,336 parameters`, `G8 bf16 path ... passed` (with the dtype of every stage), `G-noise`, `G5 link metric self-test`, `G9 noise-aware AR: self-test`, `G12 stabilised AR: self-test` and `G11 multi-user metric: self-test`, all `passed`;
    then each cell prints six `passed` lines (G5 blend self-test, G9, G10, G11, G12, G13); at the end the list of gates shows `14 of 14 cells passed` for each of the six per-cell gates, and the printed tables (NMSE overall and step 1 for the 21 methods, rate loss at 10 dB for 11 methods,
    the roots of the fitted AR, the noise-estimate diagnostics of `ar_dd`, the timing). The last lines are `time of this run: <m> minutes`, the size of the zip (`target at most 25 MB`) and `TINY RUN OK`.

| Part | Minutes, likely [range] |
|---|---|
| installs of the packages, imports | 1.5 [0.5 to 4.0] |
| downloads (485 MB) and checksums | 2.0 [1.0 to 5.0] |
| pre-flight (26 requests) | 0.3 [0.1 to 1.0] |
| U1, U1c: 2 sets x 12 cells of 64 samples, G8 bf16 test, model loading | 3.5 [1.5 to 9.0] |
| U3: 2 WiFo sets of 64 samples | 0.5 [0.2 to 1.5] |
| statistics, tables, zip | 0.3 [0.1 to 1.0] |
| **total** | **8.1 [3.4 to 21.5]** |

These are estimates, not measurements of Kaggle. The notebook prints the measured time at the end. (On the laptop the same TINY run took 2.0 to 3.1 minutes with the Tiny-dense checkpoint and range reads instead of downloads.)

## E. The FULL run (estimate 1.68 GPU hours, range 1.39 to 2.56)

13. Only after `TINY RUN OK`: change the first line of the first code cell to `MODE = "FULL"`. Leave `W2_SIZE = "base"`.
14. **Save Version** -> **Save & Run All (Commit)** -> check in **Advanced Settings** that the accelerator is **GPU T4 x2** and Internet is on -> **Save**. The run continues if you close the browser; **View Active Events** (lower left) shows it.
    The commit starts on a fresh machine and does not see the TINY units.
15. The notebook prints a table of estimated GPU hours per unit right after the reference numbers, before anything is installed or downloaded:

| Unit | What | Estimate (T4), likely [range] |
|---|---|---|
| U1 | 28 cells, 60,000 samples | 0.78 h [0.64 to 1.19] |
| U1c | WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples | 0.39 h [0.32 to 0.59] |
| U3 | WiFo on its 18 sets, 18,000 samples | 0.48 h [0.40 to 0.71] |
| setup | installs, checkpoint, pre-flight, model loading, tables, zip | 0.03 h [0.02 to 0.04] |
| tables | statistics (bootstrap of every cell) and tables | 0.01 h [0.01 to 0.02] |
| **total** | | **1.68 h [1.39 to 2.56]** |

    Basis: what Task 17 measured on the T4 for the same 60 cells (U1 1,813 s, U1c 900 s, U3 1,165 s; the whole Task 17 run used 1.11 h), plus what the new code adds, measured on the laptop (`task20_timing.py`: `run_cell20` against `run_cell17` on the same synthetic data with the shapes of the real sets)
    and taken to Kaggle speed with the ratio of laptop to Kaggle seconds that Task 17 shows for the noise-aware part (2.41 for the WiFo-2 shapes, 2.66 for the WiFo shapes): the stabilised AR with its root steps and the other new work (the stabilised and reflected recursions run for every q and order, plus `ar_sel_s`) 859 s for U1, 429 s for U1c, 463 s for U3;
    the three extra multi-user methods 131, 65 and 85 s (ratio 1.29 to 1.38 for the multi-user part); the bootstrap of the new pairs a few seconds. Likely = Task 17 plus the extra; the range is Task 17 plus 0.5 times and 2.5 times the extra. Kaggle counts wall-clock time of the session, including the CPU parts and the downloads.
    The notebook prints the hours used so far after each unit: if the first cells of U1 take much longer than the table says, stop the commit and tell the planning chat.
16. Gates in FULL stop the notebook with a message that names the gate (see the table of gates above). **If a commit stops, fix nothing**: copy the message into the planning chat. Units that finished are kept in the run's own folder; **Run All** again in the editor continues from them, a new commit starts from nothing.
17. The run ends with `ALL UNITS FINISHED.`, the size of the zip and, as the very last line, `FULL RUN OK (60 of 60 units, zip written)` (or `FULL RUN NOT FINISHED`, with the reasons printed above it: `NOT FINISHED: <n> units left. Run again; finished units are skipped.`). Expected count: 60 units (28 U1 + 14 U1c + 18 U3).

## F. What to download

18. When the commit has finished: **Output** tab -> `task20_outputs.zip`. Expected size **about 19 to 20 MB, at most 25 MB** (the notebook prints the size and the target). It holds `task20/out/` (21 CSV files, `kaggle_task20_tables.txt`, the log, the status file, the environment file) and `task20/units/` (one file per cell with the per-sample step-1 and overall error power of each method, the signal power,
    the blend weights, the largest root modulus of `ar_sel`, `ar_dd`, `ar_dds` per test sample, and the per-group rates). Basis of the size: the unit-file size measured on the laptop with the shapes of the real sets (`task20_timing.py`: 9.8 MB for U1, 4.9 MB for U1c, 3.0 MB for U3, deflated; total 17.7 MB; the same method gave 13.15 MB for Task 17, whose real unit files came to 13.74 MB, so about 18.5 MB),
    plus about 0.7 to 1.0 MB of tables and logs (Task 17: 0.43 MB; more methods and pairs, plus the G12 and G13 detail files).
19. Put `task20_outputs.zip` into the `kaggle` folder of the project, then from the project root:

```powershell
python import_task20_results.py
python task20_summary_tables.py
```

    The first copies the CSV files into `results/` as `kaggle_task20_*.csv` and refuses to overwrite or to import a TINY, unfinished or failed run. The second reads the unit files from the zip and writes `results/task20_summary_*.csv`
    (mean NMSE over the sets of each group, verdict counts of every pair, rate loss and rate-difference verdicts, the choices of `ar_auto`, of the quantile q and of (q, order) of `ar_dds`, the robustness and the root tables) and prints the tables. `python task20_summary_tables.py --recheck` also recomputes every NMSE, rate loss, bootstrap interval, robustness and root value from the unit files and compares it with the CSV files of the notebook.

| CSV in `results/` | What |
|---|---|
| `kaggle_task20_cells.csv` | step-1 and overall NMSE (dB) of the 21 methods per cell, with the choices (q, order) of `ar_dd`, `ar_dds`, `ar_dds_refl` |
| `kaggle_task20_diffs.csv` | NMSE differences (29 pairs), paired and block intervals, wider interval, verdict |
| `kaggle_task20_rate.csv`, `kaggle_task20_rate_diffs.csv` | rate loss per method (11), gamma and user configuration; differences (21 pairs) with the group bootstrap and verdicts |
| `kaggle_task20_robust.csv` | per cell and method: median over test samples of the per-sample overall NMSE (dB) and the number of test samples whose overall error exceeds the signal power |
| `kaggle_task20_roots.csv` | per cell for `ar_sel`, `ar_dd`, `ar_dds`: the share of test samples with a root outside the unit circle before the projection, median and maximum of the largest root modulus |
| `kaggle_task20_g12.csv`, `_g13.csv`, `_g10.csv`, `_g11.csv`, `_gates.csv`, `_timing.csv`, `_sets.csv`, `_preflight.csv` | gate details (G13: every compared value with its reference), timing, set and file checks |
| `kaggle_task20_orders.csv`, `_weights.csv`, `_auto.csv` | selection scores and selected orders (`ar_sel`, `ar_sel_s`; `ar_dd`, `ar_dds`, `ar_dds_refl` for every q; `ar_ddk`), blend weights per step (fitted and 16-sample, standard, noise-aware, stabilised and auto blend), `ar_auto` choices and the chosen q |
| `kaggle_task20_noise_estimate.csv`, `_steps.csv`, `_rate_steps.csv`, `_corr.csv` | as in Task 17 (the error correlation now also between the model and `ar_dds`) |
| `kaggle_task20_timing_ar.csv` | seconds per 1,000 samples for `ar_sel`, `ar_dd`, `ar_dds` (fit plus forecast of the chosen predictor, the search over the other candidates, and for `ar_dds` and `ar_sel_s` the root step apart) |

## Packages installed by the notebook

`timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard`, `joblib` (the WiFo requirements, as in Task 15b; nothing else). They are installed only if missing. Python 3.10 or 3.11 on Kaggle: the cells were checked for syntax of those versions.

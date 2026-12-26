# Task 25, revision 25b, on Kaggle (control run on top of Task 20: hold blends, a gain on the model, longer AR orders, vector Prony, U3b; and, new in 25b, selection without clean data, fixed settings, PAD, SGCS): how to run it

These are the authors' run notes, kept as they were used. `wireless-tsfm-code` is a private Kaggle dataset that you create yourself; its base folder `wireless_tsfm_code_task15b` is described in `HOW_TO_RUN_task15b.md`. The upload packages are not part of this repository (see the README).

This is an add-on run, like Tasks 17 and 20. It reuses the `wireless_tsfm_code_task15b` folder that is already in your Kaggle dataset `wireless-tsfm-code` (the 82 MB zip with the Task 15b code and the WiFo-Base
weights), so **you upload one small zip (138 KB), not the 82 MB again.** No earlier file or result is changed; every new file has a `task25` name. **Revision 25b replaces the first Task 25 build under the same file names: if you uploaded the first build, upload the new zip as a further new version of the dataset (part A) and import the notebook again (part B). A zip written by the first build is not accepted by `import_task25_results.py`.** The notebook has the conventions of Tasks 11c, 15b, 17 and 20:
a switch `MODE = "TINY"` / `"FULL"`, units saved one by one and skipped when the notebook is run again, files found by name under `/kaggle/input` and checked by sha256, and a `STOP:` message that names the file or the gate.
This revision (25b) was run end to end on the laptop in TINY mode three times (CPU, Tiny-dense WiFo-2 checkpoint, 32 samples; 215, 210 and 208 s): normal; with WiFo-2 inside `torch.autocast("cpu", dtype=torch.bfloat16)`; and with that plus `einsum` returning
bfloat16 inside autocast as it does on CUDA. All three ended with `TINY RUN OK (laptop dry run: ...)`, and in all three every array of the 16 unit files of the first Task 25 build (2,280 arrays, the first pass and all Task 25 methods) is bit-identical to the first build's. It has **not** run on a GPU (there is none on the laptop), so the TINY run on Kaggle is the first test on the GPU. Do not skip it.

## What is new against Task 20

Everything of Task 20 is repeated unchanged (the same 60 units, the 21 NMSE methods and 11 rate methods of Task 20, the statistics, the per-step CSV files, the timing, the output layout), and **gate G14 checks that all of it
reproduces the imported Task 20 values**. New:

1. **`blend_hold_fit`, `blend_hold_w16`**: the blend procedure of `blend_fit` with `hold` (the last noisy history sample, repeated) in place of the AR predictor: one real weight per future step, fitted on the selection half against the noisy future, clipped to [0, 1]; `_w16` fits on the first 16 samples of the selection half.
2. **`blend_holddd_fit`**: the same with `hold_dd` (the denoised hold) and the quantile q that `ar_dds` chose.
3. **`model_gain_fit`, `model_gain_w16`**: the model times one real gain per future step, `g_k = sum Re(conj(model) noisy future) / sum |model|^2` over the selection half (the least-squares solution against the noisy future; no clipping; 1 if the model is zero). The gains are stored (`kaggle_task25_gains.csv`).
4. **Diagnostics, NMSE only**: `ar_ext` (joint AR, order grid extended to {1, 2, 4, 5, 6, 7} for 8 history samples and {1, 2, 4, 6, 8, 10, 11} for 12; selection as for `ar_sel`, chosen order recorded in `kaggle_task25_ext_orders.csv`) and `ar_vp` (vector Prony, Algorithm 1 of Yin et al. 2020 as specified in the task: order = history length minus 1, one target per series, coefficients shared over all series, pseudo-inverse, no ridge, rolled forward).
5. **NMSE pairs (step 1 and overall):** `blend_hold_fit - model`, `blend_holddd_fit - model`, `model_gain_fit - model`, `blend_fit - blend_hold_fit`, `blend_dds_fit - blend_holddd_fit`, `blend_dds_fit - blend_hold_fit`, `blend_fit - model_gain_fit`, `blend_dds_fit - model_gain_fit`, `ar_ext - ar_sel`, `ar_vp - ar_sel` (a minus b, negative = a better; same bootstrap and verdict rule as before) in addition to the 29 pairs of Task 20.
6. **Multi-user rate** (all gammas and user counts) for `blend_hold_fit` and `blend_holddd_fit`, with the pairs against `model` and against `blend_dds_fit`.
7. **U3b**: WiFo-2 Base-Dense on the 18 WiFo test sets, 20 dB, history = horizon (ratio 50%), every method above: 18 new cells, 78 units in all. The released WiFo-2 code accepts these shapes unchanged (gate G18 checks two noisy samples of every set through the notebook's own WiFo-2 path before the unit starts). No earlier value exists for these cells, so G10, G13 and G14 are marked "not applicable" for them in FULL (in TINY they are checked by replay like all cells).
8. **Gates G14 to G21** (below). G1, G5, G8, G9, G10, G11, G12, G13 and G-noise are kept.
9. **Output zip at most 45 MB.** The unit files inside it are written with LZMA (13% smaller than deflate on the Task 20 unit files); the CSV and text files use deflate. Python's `zipfile` reads both; the import and summary scripts need nothing special. (Windows Explorer may not open the LZMA members.)

### Revision 25b: what is added (second pass of all 78 units; the first pass and every value above are unchanged)

A. **Selection without clean data.** `ar_sel_nz` and `ar_dds_nz` select the order (and, for `ar_dds`, the quantile q) with the same grids and tie rules as `ar_sel` and `ar_dds`, but the selection score is computed on the **noisy** future of the selection half: per sample the ratio (mean over the future steps of |prediction - noisy future|^2) / (mean over the steps of |noisy future|^2), averaged over the selection half. `ar_sel_nz16` and `ar_dds_nz16` do the same on the first 16 samples of the selection half only. The chosen order and q are written beside the Task 20 choice (`kaggle_task25_nz_choices.csv`). Blends with the model, weights from the noisy future and clipped, as before: `blend_nz_fit` (`ar_sel_nz` + model) and `blend_dds_nz_fit` (`ar_dds_nz` + model), weights from the selection half; `blend_nz16` and `blend_dds_nz16`, weights from the first 16 samples. Controls: `blend_holddd_nz_fit` (hold_dd at the q of `ar_dds_nz` + model, selection half) and `blend_holddd_nz16` (q of `ar_dds_nz16`, first 16 samples). Fixed settings (NMSE only): `ar_fix` (joint AR, order = history / 2) and `ar_dds_fq10`, `ar_dds_fq25`, `ar_dds_fq50` (`ar_dds` with order = history / 2 and q fixed at 0.10, 0.25, 0.50).

B. **More controls and diagnostics (NMSE only).** `blend_ar_hold_fit` (`ar_sel` + hold) and `blend_dds_holddd_fit` (`ar_dds` + hold_dd at the q of `ar_dds`): blends without the model. `blend_ext_fit` (`ar_ext` + model). `ar_pad_g90`, `ar_pad_g99`, `ar_pad_g100`: the PAD predictor of Yin et al. 2020, Algorithm 2: per sample, unitary DFT of the noisy history over the antenna axis (as stored) and over the subcarrier axis; the strongest taps that together hold the fraction g of the history energy are kept (the fewest taps whose energy reaches g; g = 1 keeps all); for each kept tap a square N-by-N Prony system (N = history / 2) is built from that tap's own history samples and solved with the pseudo-inverse (no ridge); the forecast is rolled forward; the other taps are zero; inverse DFT. (PAD is computed on the test half only.) SGCS against the clean channel, per sample, future step and subcarrier |h_pred^H h|^2 / (|h_pred|^2 |h|^2) over the antenna axis, averaged over the subcarriers, for `hold`, `ar_sel`, `ar_dds`, `model`, `blend_fit`, `blend_dds_fit`, `blend_hold_fit`: the mean per step in `kaggle_task25_sgcs.csv` (step 0 = the mean over the steps), the per-sample values of step 1 and of the horizon mean in the unit files.

C. **Pairs and rate.** 28 new NMSE pairs (step 1 and overall; the list is in the task text of 25b and in `kaggle_task25_diffs.csv`: the four selection pairs, the four blends against the model, the controls, the fixed settings, PAD, `ar_vp - ar_pad_g100`). Multi-user rate (all gammas and user counts) for `blend_dds_nz_fit`, `blend_dds_nz16`, `blend_holddd_nz_fit`, `blend_holddd_nz16`, `blend_hold_w16`, `model_gain_fit`, with the pairs against `model` and the three pairs `blend_dds_nz_fit - blend_dds_fit`, `blend_dds_nz_fit - blend_holddd_nz_fit`, `blend_dds_nz16 - blend_holddd_nz16`.

D. **The diagonal of the Gram matrix of the AR fit** is recorded per cell and AR order (`kaggle_task25_gram_diag.csv`): the normal equations of the joint AR fit are `G = sum over all equations of conj(A) A + ridge * I` with ridge 1e-3, a sum (not a mean) over the equations of all series and windows; the file holds the median over samples of the mean diagonal entry, its 5th and 95th percentile and the ratio ridge / mean diagonal.

**New gates.** G19: where `ar_sel_nz` or `ar_dds_nz` (or the 16-sample versions) picks the same order (and q) as the Task 20 method, its per-sample errors equal that method's exactly; the same for `ar_fix` and the `fq` versions where they coincide with the selected setting; the blends and weights that follow from coinciding choices are compared in the same way. G20 (self-test): `ar_pad_g100` on noise-free data in which every tap is a sum of at most N complex exponentials has a relative error below 1e-8 (the test uses tap amplitudes between 0.5 and 2: a tap whose amplitude is at the 1e-15 round-off of the transform has a rank-deficient system below the default tolerance of the pseudo-inverse and its forecast is not defined). G21 (self-test): the SGCS of the clean channel with itself is 1 and does not change when a prediction is multiplied by a different complex scalar on each subcarrier. All Task 25 gates still apply, and the first pass has to give the same values as in the first Task 25 build (checked on the laptop on the 16 dry-run units, see above; the notebook checks it through G14 and G15).

The last cell of the notebook holds the tables, the zip and the verdict. The last printed line states the verdict in both modes:
`TINY RUN OK` / `TINY RUN FAILED` or `FULL RUN OK (78 of 78 units, zip written)` / `FULL RUN NOT FINISHED`.

## What the notebook does

Same noise (seed 20261207, power reference = the whole test file, added to all time samples, only the history reaches the models), same splits (first half selects, second half tests), same order grids and selection criterion as Tasks 15b and 20.
The cell code runs `task20_core.run_cell20` unchanged (first pass, with the model predictions kept), then a second pass over the same noisy stream that replays those predictions and computes the new methods (`task25_core.run_cell25`).

| Unit | What | Cells |
|---|---|---|
| U1 | WiFo-2 (Base-Dense) on the 7 WiFo-2 sets x SNR {20, 10} dB x ratio {50%, 25%} | 28 |
| U1c | WiFo (first model) on the 7 WiFo-2 sets, 20 dB, both ratios (25% is not WiFo's training ratio; the output says so) | 14 |
| U3 | WiFo (first model) on its 18 test sets, 20 dB, ratio 50% | 18 |
| U3b | WiFo-2 (Base-Dense) on the 18 WiFo test sets, 20 dB, ratio 50% (new) | 18 |

Methods per cell, NMSE (48): the 21 of Task 20, `blend_hold_fit`, `blend_hold_w16`, `blend_holddd_fit`, `model_gain_fit`, `model_gain_w16`, `ar_ext`, `ar_vp` (Task 25) and the 20 of revision 25b (`ar_sel_nz`, `ar_dds_nz`, `ar_sel_nz16`, `ar_dds_nz16`, `blend_nz_fit`, `blend_dds_nz_fit`, `blend_nz16`, `blend_dds_nz16`, `blend_holddd_nz_fit`, `blend_holddd_nz16`, `ar_fix`, `ar_dds_fq10`, `ar_dds_fq25`, `ar_dds_fq50`, `blend_ar_hold_fit`, `blend_dds_holddd_fit`, `blend_ext_fit`, `ar_pad_g90`, `ar_pad_g99`, `ar_pad_g100`).
Multi-user rate (19): the 11 of Task 20, `blend_hold_fit`, `blend_holddd_fit` and the 6 of revision 25b (`blend_dds_nz_fit`, `blend_dds_nz16`, `blend_holddd_nz_fit`, `blend_holddd_nz16`, `blend_hold_w16`, `model_gain_fit`). SGCS (7 methods).

**Gates.** A failed gate in FULL stops the notebook with a message that names it, after the unit has been saved.

| Gate | What | Limit |
|---|---|---|
| G14 | every Task 20 method reproduces the imported Task 20 values in every one of the 60 Task 20 cells: step-1 and overall NMSE of the 21 methods, the rate loss of the 11 methods (all gammas, all user counts, step 1 and average), the rate with perfect CSI, and the selected order of `ar_sel` (the other choices are printed). FULL: against the packed values (`results/kaggle_task20_cells.csv`, `kaggle_task20_rate.csv`); TINY: against `task20_core.run_cell20` replayed on the same blocks and predictions | NMSE 0.01 dB; rate 2e-5 + 0.5% of the value; perfect CSI 1e-5 |
| G15 | the second pass reproduces the first: model, hold, hold_dd (q of `ar_dd`) and `ar_sel` test-half errors (step 1 and overall), the powers, the user groups and the perfect-CSI rates are the same in both passes | 1e-12 relative (0 expected, the same code on the same arrays) |
| G16 | blend with weight 0 equals the model and with weight 1 the predictor (hold, hold_dd); gain 1 equals the model; the fitted gains solve their normal equation | 1e-8; 1e-9 |
| G17 | (self-test, before the units) `ar_vp` on noise-free exponentials (8 and 12 history samples, vector coefficients of full column rank, poles inside, on and outside the unit circle) is exact; the pseudo-inverse equals the ridge-free normal equations; the extended order grids contain the standard grids; weight 0 / weight 1 / gain 1 on random predictions; the gain beats both neighbours | 1e-8 |
| G18 | (per U3b cell, before the unit) the released WiFo-2 code accepts the shape of the WiFo set unchanged: output `[2, 2, future, antennas, subcarriers]` and finite | |
| G19 | (per cell) selection on noisy data: wherever the choice of `ar_sel_nz`, `ar_dds_nz`, `ar_sel_nz16`, `ar_dds_nz16` or the fixed setting of `ar_fix`, `ar_dds_fq10/25/50` coincides with the Task 20 choice, the per-sample errors (step 1 and overall) of the method equal those of the Task 20 method, and the blend weights and blends that follow equal the Task 20 ones; the Task 20 methods recomputed at their own choice equal the first pass | exact (0) |
| G20 | (self-test, before the units) `ar_pad_g100` is exact on noise-free taps that are sums of at most N complex exponentials (8 and 12 history samples); the transform is unitary and invertible; g < 1 keeps the strongest taps | 1e-8 |
| G21 | (self-test) SGCS of the clean channel with itself is 1; SGCS is the same when each subcarrier of a prediction is multiplied by its own complex scalar; the vectorised SGCS equals a loop | 1e-12 |
| G5, G9, G10, G11, G12, G13, G1, G8, G-noise | as in Task 20 | as before |

## The files

Both are in this folder (`kaggle`). Hashes are of the files as built.

- `task25_kaggle.ipynb` (137,936 bytes, sha256 3e33890983b0adaedad2d6f69a01ef770a6ebb2c68ce5d6c64b6e20948254f41). 11 cells, 10 of them code; the last cell is code and prints the verdict. The reference numbers are not inside it.
- `wireless_tsfm_code_task25.zip` (138,403 bytes, sha256 d7a52573041c7f46ecce01c335a9b867d8c9d87efce321bb24d6f74c52d8355e). Kaggle unpacks an uploaded zip into a folder named after it: `wireless_tsfm_code_task25`. It holds four files:
  - `task25_core.py` (64,336 bytes, sha256 fc3385b8703cd380b41592c1166a4c1f318146248cedde16cb18ed0528bdc098);
  - `task20_core.py` (47,063 bytes, sha256 73458bfd1bd63adb03a8bd7feb6ce5bedc91fe5bf28f385e38140c6ffdd2086a), the file that the Task 20 run used, unchanged;
  - `task17_core.py` (44,715 bytes, sha256 440e9d205516b959166f54dc62630a28b7bdd1373ac1ec7a1d8582d46b1d6441), unchanged (the add-on carries both so that it does not depend on the old add-on folders);
  - `task25_reference.json.gz` (93,635 bytes, sha256 e4253047ae17e82d292e319b4c5bd34fa78e109d8e6c72357f75196eaa8ef95f; decompressed sha256 57b6823d4542cc8da53a86e1be2936e01c042fd17dbc6fda6d222ecee1aed4b4): the pins of Task 15b (WiFo-2 and WiFo files), the sha256 of the ten code files, the Task 15b, Task 17 and Task 20 values of the 60 cells (gates G10, G11, G13, G14), and the time estimates.

Everything else is found in the folder `wireless_tsfm_code_task15b` (already in your dataset) by sha256: `switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `baselines_wifo.py`, `fair_wifo.py`, `task15b_core.py`, `task15b_bf16_force.py`, and the folder `WiFo/` with the official code and `wifo_base.pkl`.
Kaggle's menus change from time to time. If a button is not where the step says, look for the same word elsewhere on the page.

## A. Upload the add-on zip as a new version of the dataset `wireless-tsfm-code`

1. Left menu **Datasets**, or your picture -> **Your Work** -> **Datasets**; open `wireless-tsfm-code`.
2. Click **New Version**.
3. Drag `wireless_tsfm_code_task25.zip` into the box (or **Upload more files** / **Browse Files**). Kaggle unpacks it (138 KB). The new version holds this zip's files **and** the files of the older versions (including `wireless_tsfm_code_task17` and `wireless_tsfm_code_task20`). Nothing needs to be deleted and **nothing else is uploaded**.
4. Check that the file list shows the new folder `wireless_tsfm_code_task25` (4 files) **and** the old folder `wireless_tsfm_code_task15b` with `task15b_core.py` and a folder `WiFo` that holds `wifo_base.pkl`. Keep visibility **Private**.
   If the folder `wireless_tsfm_code_task15b` is not there (the dataset was recreated), upload `wireless_tsfm_code_task15b.zip` (82 MB, same folder) in the same version. If one of the two folders is missing, the notebook stops in its second code cell (reference numbers) with `not found:` or `content differs:` and the folder it searched, before anything is installed or downloaded.
5. Version notes: `add task25 package`. Click **Create**. Wait until the page shows the new version.

## B. Create the notebook

6. Left menu **Code** -> **New Notebook** -> **File** -> **Import Notebook** -> `task25_kaggle.ipynb` from this folder -> **Import** (11 cells; the first is the title "Task 25"). Do not edit the notebooks of earlier tasks.

## C. Attach the dataset, switch on GPU and internet

7. Right-hand panel -> **Input** -> **Add Input** -> **Your Work** -> `wireless-tsfm-code` -> **+**. Do **not** attach outputs of earlier tasks. If the dataset is listed already, check that it is the **newest version** (three dots -> update).
   The cell "reference numbers" must print `reference numbers from /kaggle/input/.../wireless_tsfm_code_task25/task25_reference.json.gz (sha256 equal): ...`, followed by `add-on folder: ...`.
8. Same panel -> **Session options** -> **Accelerator** -> **GPU T4 x2** (one GPU is used). **Internet** -> **on** (the notebook downloads the WiFo-2 code, the WiFo-2 checkpoint and the test files, and checks each by sha256 or git blob id, as in Task 15b).

## D. The TINY run, in the editor (estimate 11.4 minutes, range 4.6 to 28.7)

9. The first line of the first code cell is `MODE = "TINY"` (as delivered). Leave it. In the editor use **Run** -> **Run All** (not Save Version).
10. What TINY does: the real installs and downloads (WiFo-2 checkpoint Base-Dense 65.9 MB; test files RM_070703 65.5 MB and D17 131 MB; WiFo test sets D3 and D5; 485 MB in all), a pre-flight (one range request for each of the 26 files of the whole plan), then every unit on
    **64 samples** of RM_070703 and D17 (U1: 8 cells, U1c: 4 cells) and of D3 and D5 (U3: 2 cells, U3b: 2 cells): 16 units. Units and outputs go to `/kaggle/working/task25_tiny_base` and `/kaggle/working/task25_tiny_outputs.zip`, never to the folder of the FULL run.
    Numbers from TINY are not results. In TINY, G10 and G11 compare with Task 15b's own `run_cell`, G13 with Task 17's own `run_cell17` and G14 with Task 20's own `run_cell20`, replayed on the same 64 samples with the same model predictions (the packed full-file values cannot be compared with 64 samples); in FULL they use the packed values.
11. The run ends with one of these as the very last line (the verdict cell is the last cell; it prints the tables, writes the zip, then the verdict):
    - `TINY RUN OK`: go to part E.
    - `TINY RUN FAILED` (above it: `TINY RUN FAILED: <n> thing(s) did not work:` and a numbered list). Copy the list and the file `/kaggle/working/task25_tiny_base/out/kaggle_task25_log.txt` (right-hand panel -> Data -> Output, or `!cat` it in a new cell) into the planning chat. **Do not start FULL.**
    - `TINY RUN OK (CPU only: the GPU path was NOT tested; ...)`: the session had no GPU. That is not enough: set the accelerator and run TINY again.
    A `STOP:` in an early cell (reference file, project code, WiFo code, WiFo-2 code, checkpoint, installs, pre-flight) ends the run at once; the message starts with `not found:` or `content differs:` and says which file and where.
12. What a good TINY output looks like: the cell "reference numbers" prints the estimate table of this TINY run; the cell "environment" prints `GPU used by this notebook: [...Tesla T4...]` and the autocast probe; the cell "models" prints
    `G1 WiFo-2 parameter count and keys: passed: 16,462,336 parameters`, `G8 bf16 path ... passed`, `G-noise`, `G5 link metric self-test`, `G9`, `G12`, `G11`, `G17 ar_vp and the new blends: self-test`, `G20 PAD predictor: self-test` and `G21 SGCS: self-test`, all `passed`;
    then each cell prints passed lines (G5, G9, G10, G11, G12, G13, G14, G15, G16, G19; and G18 before each U3b cell); at the end the list of gates shows `16 of 16 cells passed` for each of the ten per-cell gates and `2 of 2 cells passed` for G18, followed by the printed tables
    (NMSE overall and step 1 for the 21 methods of Task 20, then the new methods and the ten new pairs, the fitted gains, then for 25b the NMSE of the 20 new methods, their 28 pairs, the rate loss of the six new methods with its pairs, the SGCS, the diagonal of the Gram matrix and the choices on noisy data, the multi-user rate loss at 10 dB, the roots of the fitted AR, the noise-estimate diagnostics, the timing).
    The last lines are `time of this run: <m> minutes`, the size of the zip (`target at most 45 MB`) and `TINY RUN OK`.

| Part | Minutes, likely [range] |
|---|---|
| installs of the packages, imports | 1.5 [0.5 to 4.0] |
| downloads (485 MB) and checksums | 2.0 [1.0 to 5.0] |
| pre-flight (26 requests) | 0.3 [0.1 to 1.0] |
| U1, U1c (12 cells), G8 bf16 test, model loading, second pass and replays | 5.6 [2.2 to 13.5] |
| U3, U3b: 2 WiFo sets of 64 samples with WiFo (first model) and with WiFo-2 | 1.4 [0.6 to 3.4] |
| statistics, tables, zip | 0.6 [0.15 to 1.8] |
| **total** | **11.4 [4.6 to 28.7]** |

These are estimates, not measurements of Kaggle. The notebook prints the measured time at the end. (On the laptop the same TINY run took about 3 minutes with the Tiny-dense checkpoint, 32 samples and range reads instead of downloads.)

## E. The FULL run (estimate 3.45 GPU hours, range 2.61 to 5.82)

13. Only after `TINY RUN OK`: change the first line of the first code cell to `MODE = "FULL"`. Leave `W2_SIZE = "base"`.
14. **Save Version** -> **Save & Run All (Commit)** -> check in **Advanced Settings** that the accelerator is **GPU T4 x2** and Internet is on -> **Save**. The run continues if you close the browser; **View Active Events** (lower left) shows it.
    The commit starts on a fresh machine and does not see the TINY units.
15. The notebook prints a table of estimated GPU hours per unit right after the reference numbers, before anything is installed or downloaded:

| Unit | What | Estimate (T4), likely [range] |
|---|---|---|
| U1 | 28 cells, 60,000 samples | 1.28 h [1.02 to 2.05] |
| U1c | WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples | 0.62 h [0.49 to 0.99] |
| U3 | WiFo on its 18 sets, 18,000 samples | 0.75 h [0.60 to 1.20] |
| U3b | WiFo-2 Base-Dense on the 18 WiFo sets, 18,000 samples (new cells) | 0.76 h [0.47 to 1.48] |
| setup | installs, checkpoint, pre-flight, model loading, tables, zip | 0.02 h [0.02 to 0.04] |
| tables | statistics (bootstrap of every cell) and tables | 0.02 h [0.01 to 0.06] |
| **total** | | **3.45 h [2.61 to 5.82]** |

    Basis: what Task 20 measured on the T4 for the same 60 cells (U1 2,748 s, U1c 1,326 s, U3 1,636 s; the whole Task 20 run used 1.62 h), plus the second pass of the new methods, measured on the laptop (`task25_timing.py`: 66.7 ms per sample for the WiFo-2 shapes, 126.3 ms for the WiFo shapes, against 102.6 and 198.3 ms for the first pass; the first Task 25 build had 21.4 and 40.0 ms)
    and taken to Kaggle speed with the ratio of laptop to Kaggle seconds that Task 20 shows for the non-model work (2.18, 2.25 and 2.14): 1,838, 888 and 1,063 s. U3b: the non-model work of U3 (1,563 s on the T4, the same shapes and pipeline), the WiFo-2 forward passes on those shapes (90 s: the model seconds per sample of U1 times the ratio of the mean token counts, 265 to 165),
    and the second pass (1,072 s with the bootstrap). The largest new costs are the AR candidates of `ar_dds` that are now scored and stored for every (q, order), and the PAD predictor. Likely = Task 20 plus the extra; the range is Task 20 plus 0.5 times and 2.5 times the extra (U3b: 0.7 to 1.6 times the base). Kaggle counts wall-clock time of the session, including the CPU parts and the downloads.
    The notebook prints the hours used so far after each unit: if the first cells of U1 take much longer than the table says, stop the commit and tell the planning chat.
16. Gates in FULL stop the notebook with a message that names the gate (see the table of gates above). **If a commit stops, fix nothing**: copy the message into the planning chat. Units that finished are kept in the run's own folder; **Run All** again in the editor continues from them, a new commit starts from nothing.
17. The run ends with `ALL UNITS FINISHED.`, the size of the zip and, as the very last line, `FULL RUN OK (78 of 78 units, zip written)` (or `FULL RUN NOT FINISHED`, with the reasons printed above it: `NOT FINISHED: <n> units left. Run again; finished units are skipped.`). Expected count: 78 units (28 U1 + 14 U1c + 18 U3 + 18 U3b).

## F. What to download

18. When the commit has finished: **Output** tab -> `task25_outputs.zip`. Expected size **about 38 MB, at most 45 MB** (the notebook prints the size and the target; if it is above 45 MB it prints a WARNING line, the units are still valid). It holds `task25/out/` (the CSV files, `kaggle_task25_tables.txt`, the log, the status file, the environment file) and `task25/units/` (one file per cell with the per-sample step-1 and overall error power of each method, the signs,
    the blend weights, the gains, the largest root modulus of `ar_sel`, `ar_dd`, `ar_dds` per test sample, and the per-group rates). Basis of the size: the Task 20 outputs zip (19.49 MB, 60 units) scaled by the growth of a unit file measured on the laptop with the shapes of the real sets (`task25_timing.py`: 33.06 MB against 17.60 MB for the 60 cells, deflated), times 0.867 for LZMA,
    plus 18 U3b units of U3 size, plus 0.54 MB for the G14 lists and 1.83 MB of tables and logs (18.7 KB per cell measured in the TINY dry run, times 1.25). Estimate 38.3 MB (43.8 MB with deflate). The unit files hold, per test sample, the step-1 and overall error of 48 methods, so this is the item to watch: if the real unit files do not compress like the Task 20 ones, the zip can be larger than the estimate.
19. Put `task25_outputs.zip` into the `kaggle` folder of the project, then from the project root:

```powershell
python import_task25_results.py
python task25_summary_tables.py
```

    The first copies the CSV files into `results/` as `kaggle_task25_*.csv` and refuses to overwrite or to import a TINY, unfinished or failed run. The second reads the unit files from the zip and writes `results/task25_summary_*.csv`
    (mean NMSE over the sets of each group, verdict counts of every pair, rate loss and rate-difference verdicts, the choices of `ar_auto`, of the quantile q and of (q, order) of `ar_dds`, the robustness and the root tables, the order chosen by `ar_ext`, the fitted gains, and for 25b the choices on noisy data, the SGCS and the diagonal of the Gram matrix) and prints the tables. `python task25_summary_tables.py --recheck` also recomputes every NMSE, rate loss, bootstrap interval, robustness and root value from the unit files and compares it with the CSV files.

| CSV in `results/` | What |
|---|---|
| `kaggle_task25_cells.csv` | step-1 and overall NMSE (dB) of the 48 methods per cell, with the choices (q, order) of `ar_dd`, `ar_dds`, `ar_dds_refl` |
| `kaggle_task25_diffs.csv` | NMSE differences (67 pairs: 29 of Task 20, 10 of Task 25, 28 of 25b), paired and block intervals, wider interval, verdict |
| `kaggle_task25_rate.csv`, `kaggle_task25_rate_diffs.csv` | rate loss per method (19), gamma and user configuration; differences with the group bootstrap and verdicts (34 pairs: the 21 of Task 20, 4 of Task 25, 9 of 25b) |
| `kaggle_task25_nz_choices.csv` | per cell, for `ar_sel` and `ar_dds`: the Task 20 choice (q, order), the choice on the noisy selection half and the choice on its first 16 samples |
| `kaggle_task25_sgcs.csv` | SGCS against the clean channel, mean over the test half, per cell, method (7) and future step (step 0 = mean over the steps) |
| `kaggle_task25_gram_diag.csv` | per cell and AR order: median over samples of the mean diagonal entry of the Gram matrix of the AR fit, its 5th and 95th percentile, the smallest entry, the ridge and ridge / diagonal |
| `kaggle_task25_g19.csv` | every comparison of gate G19 (method, compared with, whether the choices coincide, largest difference) |
| `kaggle_task25_g14.csv` | every compared value of gate G14 (Task 20 method, cell, statistic, this run, Task 20, difference, tolerance) |
| `kaggle_task25_g15.csv`, `_g16.csv` | the identity checks of the second pass and the self-tests of the new methods, per cell |
| `kaggle_task25_ext_orders.csv`, `_gains.csv` | selection score of every order of the extended grid and the chosen one; the fitted gains of `model_gain_fit` and `model_gain_w16` per step |
| `kaggle_task25_robust.csv`, `_roots.csv`, `_g10.csv`, `_g11.csv`, `_g12.csv`, `_g13.csv`, `_gates.csv`, `_timing.csv`, `_sets.csv`, `_preflight.csv` | as in Task 20 (the timing file has the seconds of the second pass in extra columns) |
| `kaggle_task25_orders.csv`, `_weights.csv`, `_auto.csv` | selection scores and orders; blend weights per step, now also `fit_hold`, `w16_hold`, `fit_holddd` (the column is called `weight_on_predictor`: the predictor is the AR for the old blends, hold or hold_dd for the new ones); `ar_auto` choices |
| `kaggle_task25_noise_estimate.csv`, `_steps.csv`, `_rate_steps.csv`, `_corr.csv`, `_timing_ar.csv` | as in Task 20 (per-step tables now for 28 and 13 methods) |

## Packages installed by the notebook

`timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard`, `joblib` (the WiFo requirements, as in Task 15b; nothing else). They are installed only if missing. Python 3.10 or 3.11 on Kaggle: the cells were checked for syntax of those versions.

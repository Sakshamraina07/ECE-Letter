# Task 15b on Kaggle (WiFo-2 on the project's protocol): how to run it

This is the notebook of Task 15b (Task 15 rebuilt after the failure of its TINY run on the T4; what changed is in the next section), built from `task14_wifo2_notebook_design.md` and the decisions on its four questions. It follows the conventions of the
Task 11c package: a switch `MODE = "TINY"` / `"FULL"`, units that are saved one by one and skipped when the notebook is run again, a code folder found
and checked by sha256, and a `STOP:` message that names the file or the gate. It was run end to end on the laptop in TINY mode three times (CPU, the Tiny-dense
checkpoint, 32 samples): normal; with WiFo-2 inside `torch.autocast("cpu", dtype=torch.bfloat16)` (outputs bfloat16 on the CPU); and with that plus `einsum` returning bfloat16 inside autocast, as the Kaggle traceback shows it does on CUDA. It has **not** run on a GPU,
because there is none on the laptop. The TINY run of this version on Kaggle is therefore the first test of the fix on the GPU. Do not skip it.

## What changed since Task 15 (for you)

**Use the new files. Do not use the old ones.** New zip: `wireless_tsfm_code_task15b.zip` (dataset `wireless-tsfm-code`, new version). New notebook file: `task15b_kaggle.ipynb`
(import it as a new notebook; do not edit the old one). The old `task15_kaggle.ipynb` and `wireless_tsfm_code_task15.zip` cannot run against the new zip: the notebook looks for
`task15b_reference.json(.gz)` and `task15b_core.py` and stops with `not found:` if only the old package is attached. Work folders and outputs carry the new name:
`/kaggle/working/task15b_tiny_base`, `task15b_tiny_outputs.zip`, `task15b_outputs.zip`. The result files inside keep their names (`kaggle_task15_*.csv`), so `import_task15_results.py` and
`task15_summary_tables.py` are used as before (their default zip name is now `kaggle/task15b_outputs.zip`; they import `task15b_core`).

Cause of the failure of the TINY run (U0, U1 and U1b: `TypeError: Got unsupported ScalarType BFloat16` in `tokens_to_array`): the conversion of the WiFo-2 output used `torch.einsum` inside
the bf16 autocast region, and on CUDA that call returned a bfloat16 tensor, which numpy cannot hold (inferred from the traceback; on the laptop CPU autocast leaves that einsum in float32, which is why Task 15 did not fail there; the autocast probe of this notebook now prints the dtype that einsum gives on the GPU). Fixed: the conversion is reshape and permute only, with autocast switched off,
and the tensor is cast to float32 inside torch before `.cpu().numpy()`; every WiFo-2 path goes through that one function. Gate G8 (new, runs right after G1) pushes a few random samples
through the notebook's own path with autocast and without and stops the run if the result is not float32 numpy; it prints the dtype of every stage.

U0 changed in two ways. (1) Our wrapper now computes the NMSE with the arithmetic of the released `inference.py` (target = `patchify` of the clean batch, prediction = the two halves of the output
of `decoder_pred`, squares, sums and means in the dtypes that autocast leaves, `clamp_min(1e-12)`), so that gate G2 compares like with like. (2) For each set the wrapper is also run with autocast off
(fp32, same noise); the table prints both numbers and the difference in dB (information only, not a gate). The U0 time estimate is now for three runs per set.

Laptop test of this path: `python task15b_bf16_test.py --old task15_core` from the project root (a few seconds, no download; the test file is also in the zip, without the `--old` part). It checks the new functions on a stand-in model and shows that the
Task 15 function raises the error of the Kaggle run once `einsum` returns bfloat16 inside autocast. The notebook ignores the forcing variable (`TASK15_FORCE_BF16`) on Kaggle.

**What the notebook does** (details are in the first cell of the notebook):

| Unit | What | Cells |
|---|---|---|
| U0 | The released command (`main.py`, 20 dB, ratio 25%, batch 16, seed 100) on the 7 WiFo-2 sets, and our wrapper on the same path. Gate G2: equal to 0.01 dB. Our wrapper is also run with autocast off (fp32): both numbers and the difference in dB are printed (information only), and our numbers beside the arXiv v1 values (information only). | 7 sets |
| U1 | Our protocol: hold, joint AR (order selected on the first half, and p = L/2), WiFo-2 Base-Dense, blend of joint AR and the model (weights fitted on the selection half, on its first 16 samples, and borrowed from the other sets), link metrics. Noise on the history only, power reference = the whole test file, seed 20261207. | 7 sets x SNR {20, 10} dB x ratio {50%, 25%} = 28 |
| U1b | 20 dB only, both ratios: noise scaled to each sample's own mean power (every sample at exactly 20 dB). Same methods and metrics. | 14 |
| U1c | WiFo (first model, our Task 11 wrapper) on the 7 WiFo-2 sets, 20 dB, both ratios, with hold, joint AR and its own blend (weights from 16 samples, borrowed). 25% is not WiFo's training ratio; the output says so. | 14 |
| U3 | WiFo (first model) on its 18 test sets, ratio 50%, 20 dB, with the link metrics. Gate G4: the Task 11 numbers are reproduced. | 18 |

The notebook downloads the WiFo-2 code (GitHub `PKU-PCNI/WiFo-2`, commit `f9a9368cffb05f66716404960b89b4bcf90db7e9`), the checkpoint (Hugging Face
model repository `pku-pcni-lab/WiFo-2`, revision `133910df06cb1808ed3adf3c16ca8a62a92b10fd`) and the test files (Hugging Face dataset repository
`pku-pcni-lab/WiFo-2`, revision `d624bd7211a3c12c5599f3d0fdde16b0c452a414`) and checks the git blob id or the sha256 of every file. None of them is in
our package. **Internet must be on.**

## The two files

Both are in this folder.

- `task15b_kaggle.ipynb` (97,829 bytes, sha256 c1cba5d3a308bdf18386f0404e60f59e0a5358a052890c7171692a9569fc016c). 12 cells, 11 of them code. The reference numbers are not
  inside it (Kaggle refuses notebook sources over 1 MB; the cell sources together are 81 KB).
- `wireless_tsfm_code_task15b.zip` (81,809,795 bytes, sha256 d714cb9c3a2d1f4a69777cf597e2456bc2ca586b234d455f93a90fb92b34fe6e). Kaggle unpacks an uploaded
  zip into a folder named after it: `wireless_tsfm_code_task15b`. It holds 21 files:
  - the five code files of Tasks 07 and 08, `task15b_core.py` and the three small files of the bf16 test (`task15b_bf16_force.py`, `task15b_official_bf16.py`, `task15b_bf16_test.py`); the notebook checks their sha256;
  - `task15b_reference.json.gz` (1,706,427 bytes, sha256 bcae7bf64fb72726a8efbab799139341017b0fa169653a1bde2262dfd2e5bf61): the pins and hashes of the WiFo-2 code,
    checkpoints and test files, the sizes and sha256 of the 18 WiFo test sets, the laptop's per-sample numbers of D3 and D5 (gate G4), the Task 11 set-level
    values of the 18 sets, the published v1 values shown beside U0, and the time estimates. Kaggle may unpack the `.gz`; the notebook also accepts
    `task15b_reference.json` (decompressed sha256 16b5946ff8e7c950b39205a5e3a10d55d42870bd784b0cbc30af362b9bc072cc);
  - the folder `WiFo/`: the official WiFo code as committed at `313cc09f55` (seven files in `WiFo/src`, README, requirements), and the WiFo-Base checkpoint
    `wifo_base.pkl` (86,445,555 bytes, sha256 5681e6dfbe3ebd358b01510f476b18a25a6616dcb5b88a31595b288aeba22fce), as in the Task 11c package.

Kaggle's menus change from time to time. The labels below are those of `HOW_TO_RUN_task11.md`, which worked. If a button is not where the step says, look for
the same word elsewhere on the page.

## A. Upload the zip as a new version of the dataset `wireless-tsfm-code`

1. Left menu **Datasets**, or your picture -> **Your Work** -> **Datasets**; open `wireless-tsfm-code`.
2. Click **New Version**.
3. Drag `wireless_tsfm_code_task15b.zip` into the box (or **Upload more files** / **Browse Files**). Kaggle unpacks it (82 MB; allow a few minutes). The new
   version holds this zip's files **and** the files of the older versions. Nothing needs to be deleted.
4. Check that the file list shows a folder `wireless_tsfm_code_task15b` with `switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `baselines_wifo.py`,
   `fair_wifo.py`, `task15b_core.py`, the three `task15b_bf16_*` / `task15b_official_bf16.py` files, `task15b_reference.json` (or `.json.gz`) and a folder `WiFo` (with `src`, `wifo_base.pkl`, ...). The folders of the older tasks
   may stay. Keep visibility **Private**.
5. Version notes: `add task15b package`. Click **Create**. Wait until the page shows the new version.

## B. Create the notebook

6. Left menu **Code** -> **New Notebook** -> **File** -> **Import Notebook** -> `task15b_kaggle.ipynb` from this folder -> **Import** (12 cells; the first is the
   title "Task 15").

## C. Attach the dataset, switch on GPU and internet

7. Right-hand panel -> **Input** -> **Add Input** -> **Your Work** -> `wireless-tsfm-code` -> **+**. Do **not** attach outputs of earlier tasks. If the dataset is listed
   already, check that it is the **newest version** (three dots -> update). The cell "reference numbers" must print
   `reference numbers from /kaggle/input/.../wireless_tsfm_code_task15b/task15b_reference.json.gz (sha256 equal): WiFo-2 7 test sets, WiFo 18 test sets, ...`.
8. Same panel -> **Session options** -> **Accelerator** -> **GPU T4 x2** (one GPU is used). **Internet** -> **on**.

## D. The TINY run, in the editor (estimate 8.5 minutes, range 4 to 23)

9. The first line of the first code cell is `MODE = "TINY"` (as delivered). Leave it. In the editor use **Run** -> **Run All** (not Save Version).
10. What TINY does: the real installs and downloads (the checkpoint Base-Dense, 65.9 MB; the test files RM_070703, 65.5 MB, and D17, 131 MB; the WiFo test sets D3 and
    D5), a pre-flight (one range request for each of the 26 files of the whole plan: 7 WiFo-2 sets, 18 WiFo sets, the checkpoint), then every unit on **64 samples** of
    RM_070703 and D17 (U0: 2 units, each with the released command, our wrapper in bf16 and our wrapper in fp32; U1: 8 cells; U1b: 4; U1c: 4) and of D3 and D5 (U3: 2 cells, with gate G4), plus 8 units of borrowed weights: 28 units in all. The released
    `main.py` runs on the 64-sample files; then come the tables and the zip. The downloads in TINY are 485 MB (checkpoint 65.9 MB, RM_070703 65.5 MB, D17 131 MB, D3 126.7 MB, D5 95.6 MB). Its units and outputs go to `/kaggle/working/task15b_tiny_base` and
    `/kaggle/working/task15b_tiny_outputs.zip`, never to the folder of the FULL run. Numbers from TINY are not results.
11. The run ends with one of these as the very last line:
    - `TINY RUN OK`: go to part E.
    - `TINY RUN FAILED: <n> thing(s) did not work:` and a numbered list. Copy the list and the file `/kaggle/working/task15b_tiny_base/out/kaggle_task15_log.txt`
      (right-hand panel -> Data -> Output, or `!cat` it in a new cell) into the planning chat. **Do not start FULL.**
    - `TINY RUN OK (CPU only: the GPU path was NOT tested; ...)`: the session had no GPU. That is not enough: set the accelerator and run TINY again.
    A `STOP:` in an early cell (reference file, project code, WiFo code, WiFo-2 code, checkpoint, installs, pre-flight) ends the run at once; the message starts with
    `not found:` or `content differs:` and says which file and where.
12. What a good TINY output looks like: the cell "reference numbers" prints the estimate table of this TINY run (total 8.5 minutes likely, 3.8 to 23.0); the cell
    "environment" prints `GPU used by this notebook: [...Tesla T4...]` and the autocast probe (T4 has no native bf16: the output says whether bf16 autocast runs,
    with which matmul dtype, and, new, the dtype that a float32 tensor has after `einsum` and after `permute` inside autocast); the cell "models" prints the parameter count `16,462,336` and no missing or unexpected checkpoint keys (gate G1) and `G8 bf16 path: WiFo-2 output reaches numpy as float32 ... passed` (with the dtype of every stage), then
    `G-noise ... passed`, `G5 link metric self-test ... passed`; U0 prints a table with one row per set and `diff dB` under 0.01 (gate G2), then the information table with the bf16 and fp32 numbers of our wrapper and their difference; each cell of U1, U1b and
    U1c prints `forced weight 0 reproduces the model to <1e-8`; U3 prints `G4 ... passed`; the last lines are `TINY RUN OK` preceded by `time of this run: <m> minutes`.
    The time should be under 15 minutes.

| Part | Minutes, likely [range] |
|---|---|
| installs of the packages, imports | 1.5 [0.5 to 4.0] |
| downloads (485 MB) and checksums | 2.0 [1.0 to 5.0] |
| pre-flight (26 requests) | 0.3 [0.1 to 1.0] |
| U0: released command, wrapper (bf16) and wrapper (fp32) on 2 sets of 64 samples, and G8 | 0.9 [0.4 to 2.5] |
| U1, U1b, U1c: 2 sets x 8 cells of 64 samples | 3.0 [1.5 to 8.0] |
| U3: 2 WiFo sets of 64 samples | 0.5 [0.2 to 1.5] |
| tables, zip | 0.3 [0.1 to 1.0] |
| **total** | **8.5 [3.8 to 23.0]** |

These are estimates, not measurements of Kaggle. The notebook prints the measured time at the end.

## E. The FULL run (estimate 1.1 GPU hour, range 0.5 to 2.5)

13. Only after `TINY RUN OK`: change the first line of the first code cell to `MODE = "FULL"`. Leave `W2_SIZE = "base"` (Base-Dense; the other sizes are a switch
    that is not part of the plan).
14. **Save Version** -> **Save & Run All (Commit)** -> check in **Advanced Settings** that the accelerator is **GPU T4 x2** and Internet is on -> **Save**. The run
    continues if you close the browser; **View Active Events** (lower left) shows it. The commit starts on a fresh machine and does not see the TINY units.
15. The notebook prints a table of estimated GPU hours per unit right after the reference numbers, before anything is installed or downloaded:

| Unit | What | Estimate (T4), likely [range] |
|---|---|---|
| U0 | released command, our wrapper (bf16) and our wrapper (fp32), 7 sets, 15,000 samples each | 0.17 h [0.09 to 0.42] |
| U1 | 28 cells, 60,000 samples | 0.23 h [0.11 to 0.57] |
| U1b | 14 cells, per-sample noise power, 30,000 samples | 0.11 h [0.06 to 0.28] |
| U1c | WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples | 0.11 h [0.06 to 0.28] |
| U3 | WiFo on its 18 sets, 18,000 samples, with link metrics | 0.07 h [0.03 to 0.17] |
| setup | installs, downloads (1.25 GB WiFo-2 sets, 66 MB checkpoint, 4.72 GB WiFo sets), loading | 0.40 h [0.20 to 0.80] |
| **total** | | **1.09 h [0.55 to 2.53]** |

    The basis is the rate of Task 11 (WiFo-Base, hold and joint AR on a T4: 6.8 ms per sample), taken at 2x (likely), 1x (low) and 5x (high), because the cells here add the blend
    statistics, link metrics and correlations and the model is a different one. The target of at most 1.5 GPU hours is met by the likely value and not by the high end.
    Kaggle counts wall-clock time of the session, including the CPU parts and the downloads. If U0 and the first cells of U1 take much longer than the table says, the notebook prints the hours used so far
    after each unit: stop the commit and tell the planning chat.
16. Gates in FULL stop the notebook with a message that names the gate: G0 (a file is missing at the pinned revision, or its size or sha256 differs), G1 (parameter count or checkpoint keys),
    G2 (the released command and our wrapper differ by more than 0.01 dB on a set), G8 (a bfloat16 tensor would reach numpy, or the WiFo-2 output is not finite), G2b (the array arithmetic of the cells differs from the released arithmetic in fp32 by more than 0.001 dB), G-noise (our noise differs from `wifo_eval.noisy_blocks`), G4 (the WiFo re-run differs from Task 11: hold and
    joint AR per sample by more than 1e-6 relative, WiFo or any test-half set value by more than 0.01 dB), G5 (link self-test, blend self-test). A failed gate cannot be skipped in FULL.
    If a commit stops, fix nothing: copy the message into the planning chat. Units that finished are kept in the run's own folder; **Run All** again in the editor continues from them,
    a new commit starts from nothing.
17. The run ends with `ALL UNITS FINISHED.` (or `NOT FINISHED: <n> units left. Run again; finished units are skipped.`). Expected counts: 89 units (7 U0 + 28 U1 + 14 U1b + 14 U1c +
    18 U3 + 8 units of borrowed weights).

## F. What to download

18. When the commit has finished: **Output** tab -> `task15b_outputs.zip`. Expected size **about 105 MB, at most about 125 MB** (the limit is 300 MB). It holds `task15/out/` (11 CSV files,
    `kaggle_task15_tables.txt`, the log, the status file, the environment file) and `task15/units/` (one file per unit with the per-sample numbers of every method, cell and step: error, power, blend
    statistics, link metrics, realised SNR, correlations). The basis of the size is the measured size of the unit files of the laptop run (about 204 bytes per sample and step uncompressed,
    119 to 145 compressed, with link metrics; 91 and 71 without them), times 756,000 sample-steps with link metrics and 180,000 without.
19. Put `task15b_outputs.zip` into the `kaggle` folder of the project, then from the project root:

```powershell
python import_task15_results.py
python task15_summary_tables.py
```

    The first copies the CSV files into `results/` as `kaggle_task15_*.csv` and refuses to overwrite or to import a TINY, unfinished or failed run. The second reads the unit files from the zip
    and writes `results/task15_summary_*.csv` (NMSE tables, the differences with the paired bootstrap and the circular block bootstrap of blocks of 50 samples, both with 2,000 resamples
    and seed 1234, and "better / worse / tied" from the wider of the two intervals; the link tables with the same intervals; the lag-1 correlations; the realised SNR).

## Packages installed by the notebook

`timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard`, `joblib` (the list of the WiFo requirements, as in Task 11c; nothing else). They are installed only if missing.
Python 3.10 or 3.11 on Kaggle: the cells were checked for syntax of those versions.

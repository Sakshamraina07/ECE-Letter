# Wireless Foundation Models Versus Vector Prony in Channel Prediction: code and results

Saksham Raina and Ayushi Raina

Repository: https://github.com/Sakshamraina07/ECE-Letter

This repository holds the code and the stored results behind the letter of this title (version 7.3 of the text).
It contains the project's own code, the per-sample results of the Kaggle run, the result files that the letter's tables, figures and text audit read, the results of three computations that were run in a cloud workspace (see below), and the audit files of the final text.
It does not contain the WiFo and WiFo-2 sources, any checkpoint, any test data, or the source of the letter.

## What the letter shows

1. The letter compares WiFo and WiFo-2 per prediction step with vector Prony (VP), a published predictor with nothing to tune, and with a noise-aware joint autoregressive predictor (AR-N), on 25 released test sets, two of them single-antenna measurements, with identical noisy inputs, a held-out test half, bootstrap intervals and no clean data in any tuning step.
2. One step ahead at 20 dB, VP beats WiFo on 16 of its 18 test sets, and WiFo-2 on 14 of those sets and on four of its own seven. The lead is mostly gone within a few steps: at the third step VP has the lower NMSE than WiFo on 3 of the 18 sets and than WiFo-2 on 5.
3. Over the full horizon the models are mostly ahead. WiFo-2 is also mostly ahead at 10 dB, and ahead in every case on the two measured sets, also when the four copies of their single antenna are averaged before prediction.
4. In multi-user rate (the five multi-antenna WiFo-2 sets and the 18 WiFo sets) AR-N, not VP, is the stronger classical reference.
5. Blending WiFo-2 with AR-N lowers the one-step error in 26 of 28 cases and the multi-user rate loss in all 20 multi-antenna cases. Control blends show that the AR part itself contributes mainly on the QuaDRiGa and DeepMIMO sets; on the measured sets a denoised hold does almost as well.
6. Every number of the text is checked against the stored results by an audit (see below).

## The two measured sets are single-antenna links

Two of the 25 test sets are the measured sets of WiFo-2: `RM_070703` (RMC8 in the letter) and `RM_070704` (RMC9). Version 6.5 of the text (commit `2ec6707c633aa1dee50815b38d45833a7236abe9` of this repository) treated them as four-antenna sets and included them in the multi-user rate. They are single-antenna links that the WiFo-2 release stores as four identical antennas.

**What was found.** In every one of the 2,000 samples of each of the two files the four antennas are bit-identical (RM_070703: 2,000 of 2,000 samples; RM_070704: 2,000 of 2,000 samples; `results/task36_antenna_copies.csv`, written by `task36_measured_copies.py`). The WiFo-2 preprint (arXiv:2511.22222v1, Methods, PKU-RM) describes the sets as measurements from a single-input single-output platform whose samples the release replicates four times along the antenna axis. That statement is the preprint's: no stored result confirms it, and the audit counts it as external.

**How it was checked.** (a) `task36_measured_copies.py` compared the four antennas of every sample of both files (cloud workspace, see the next section). (b) `task37_copies_range_check.py` repeats the check on the laptop with HTTP range requests against the pinned Hugging Face revision of the test files. It read 3 blocks of 64 samples of each measured file, with the antennas identical in 64 of 64 samples in every block, and, as a control, 3 blocks of 5 samples of the eight-antenna WiFo-2 set D17 (QC17 in the letter), with the antennas identical in 0 of 5 samples in every block. It transferred 6,357,227 bytes per measured file and 1,048,811 bytes for the control, saved nothing to disk, and wrote `results/task37_copies_range_check.csv`. (c) The notes of the planning chat for version 7.0 state that none of the other 23 test files has identical antennas. No stored result contains that check: of the other files only the control D17 was read, as described.

**Consequences for the letter (from version 7.0 on).**

1. A multi-user rate over four antennas that are one antenna is not meaningful, so RMC8 and RMC9 are left out of the multi-user rate. The rate covers the five multi-antenna WiFo-2 sets (QC17, QC18, QC19, DEC3, RTC3), 20 cases, and the 18 WiFo sets. The rate cells of RMC8 and RMC9 in Table II are "--".
2. Task 25 adds independent noise to each of the four copies, as to every antenna of every set. A method that pools the four copies therefore sees 6 dB less noise than one that treats them as four antennas. `task36_measured_copies.py` repeats the eight cells of the two sets (20 and 10 dB; history/horizon 8/8 and 12/4) with the four noisy copies replaced by their mean before any method sees them. One step ahead, WiFo-2 still leads VP in all eight cells, by 0.36 to 3.52 dB, and AR-N in all eight cells, by 0.36 to 1.69 dB (`results/task36_diffs.csv`, `results/task37_numbers.csv`). When the copies are averaged, the one-step NMSE of WiFo-2 changes by at most 0.13 dB, that of VP by up to 2.35 dB and that of AR-N by up to 1.56 dB.
3. The letter states the single-antenna finding in Section II (Task, Data and Protocol) and in its limitations paragraph.

## Computations run in a cloud workspace (Tasks 34, 36 and 38)

Three computations of version 7.0 were run by Claude (the AI assistant named in the Acknowledgment below) in the cloud workspace of the planning chat, on CPU only (2 CPU cores, no GPU; Linux, Python 3.13.18, numpy 2.5.3). The authors did not run them, and they were not run on Kaggle or on the laptop. Each started from a clone of this repository at commit `2ec6707c633aa1dee50815b38d45833a7236abe9` (version 6.5) plus the script of the task, and each read the 78 unit files of Task 25 (`kaggle/task25_outputs.zip`, unpacked: `task25/units`). Task 34 was run on 20 Dec 2026, Tasks 36 and 38 on 25 Dec 2026. Each script, its log (`results/task34_run.log`, `results/task36_run.log`, `results/task38_run.log`) and its environment note (`results/task34_environment.txt`, `results/task36_environment.txt`, `results/task38_environment.txt`) are in this repository, and so are the files that the scripts wrote (`results/task34_*`, `results/task36_*`, `results/task38_*`). The scripts read the sizes and sha256 of the test files (and, for Task 36, of the WiFo-2 code) from the tables in this README, so they run from this folder.

**Task 34, `task34_vp_rate.py`: multi-user rate loss and SGCS of vector Prony.** Task 25 computed only the NMSE of VP; this script adds its multi-user rate loss and its SGCS. For each of the 46 distinct test cells (a test set at one noise level and one history/horizon split: 28 on the WiFo-2 sets, 18 on the WiFo sets) the script reads the clean test file, rebuilds the noisy stream of Task 25 (same seed, block size, power reference and noise mode), recomputes the VP and hold predictions with the functions of Task 25, and computes the rate loss of VP (same user groups, precoder, gammas and group sizes as every other method) and its SGCS. It then compares the rate loss of VP with the stored rate loss of every other method of every unit that shares the cell (paired bootstrap over groups, 2,000 resamples, seed 1234). The cells of RMC8 and RMC9 are included in the files, although the letter leaves them out of the rate.
Built-in checks against Task 25, per cell and before anything is written (a failed check stops the script): the power reference; the per-sample VP error and power (step 1 and horizon mean) against the stored float32 arrays; the user groups; the perfect-CSI rate, the rate loss of hold and the SGCS of hold against the stored arrays. `results/task34_checks.csv`: 46 of 46 cells pass.
Inputs: the 25 test files (pinned in the tables below) and the unit files. Outputs: `results/task34_vp_rate.csv`, `task34_vp_rate_diffs.csv`, `task34_vp_rate_steps.csv`, `task34_vp_sgcs.csv`, `task34_checks.csv` and `task34_vp_groups.npz` (the per-group rate loss and the per-sample SGCS of VP, float32). Run time 5.1 min.

**Task 36, `task36_measured_copies.py`: the two measured sets with released and with averaged inputs.** For the 8 cells of RMC8 and RMC9 (20 and 10 dB; history/horizon 8/8 and 12/4), CPU only, WiFo-2 Base-Dense in float32, the script (A) checks that the four antennas are bit-identical in every sample of both files; (B) reruns the whole cell computation of Task 25 (`task25_core.run_cell25`: every classical predictor, WiFo-2 Base-Dense and every blend) on the released noisy inputs, compares it with the unit files of Task 25, and scores the output of WiFo-2 averaged over the four copies (`model_copyavg`); (C) repeats the cell computation with the four noisy copies replaced by their mean before any method sees them, scored against the clean channel as always. Verdicts follow the bootstrap rule of the letter (paired and circular block bootstrap, blocks of 50, 2,000 resamples, seed 1234, the wider 95% interval).
Built-in checks against Task 25 (part B, `results/task36_released_check.csv`): the predictors without the model must reproduce the stored float32 arrays (48 rows; largest relative difference per sample 5.94e-08, limit 2e-6); the methods that contain WiFo-2 ran in bfloat16 autocast on a GPU in Task 25 and run in float32 on the CPU here, so they are compared in dB (331 rows; largest difference 0.0050 dB, limit 0.05 dB); the 5 remaining rows belong to a diverging method that is not finite in float32 and is not reported. 384 of 384 rows pass.
Inputs: the two test files, the unit files, the WiFo-2 code at commit `f9a9368cffb05f66716404960b89b4bcf90db7e9` and the checkpoint `Base-dense/model_best.pkl` of the pinned revision (tables below). Outputs: `results/task36_antenna_copies.csv`, `task36_released_check.csv`, `task36_nmse.csv`, `task36_diffs.csv` and `task36_arrays.npz` (the per-sample errors and powers behind the tables, float32). The environment note lists torch 2.15.0+cu132 (CPU only, float32, 2 threads) and timm 1.0.32; the Kaggle run used timm 0.9.2, and the released-input check covers the difference. Run time 34.1 min (a second job ran on the machine at the same time; the first run took 27.5 min).
According to the notes of the planning chat, the first run of this script scored `model_copyavg` with a wrong scale (a sum over antennas and subcarriers where `baselines_wifo.score` takes the mean); the line was corrected and the script was run again, no other number changed, and the files here are from the second run. `model_copyavg` is not used in the letter.

**Task 38, `task38_vp_rank.py`: vector Prony with the Tufts-Kumaresan truncation.** Yin et al. (2020), the source of vector Prony, combine it for noisy samples with a denoising method whose first ingredient is the Tufts-Kumaresan method: the singular value decomposition of the sample matrix of the linear prediction equations, with the small singular values removed (their Section IV). VP of Task 25 is their Algorithm 1 without this step. For all 46 cells the script computes two variants. `vp_tk` takes the coefficients from the r largest singular values only, with one r per cell chosen on the noisy future of the selection half (the rule of `task25_core.pick_ar_order`; ties: the smaller r; no clean data). `vp_tk99` applies the rule of their Eq. (61): per sample, the smallest number of singular values whose sum is at least 0.99 of the sum of all. Both are rolled forward exactly as VP. The second ingredient of Yin et al., a noise power estimate from the long-term covariance of the samples, is not used. Rate loss and SGCS are computed for `vp_tk` only. The NMSE of both variants is compared with that of the stored methods by the bootstrap rule of the letter, the rate loss of `vp_tk` by the paired bootstrap over groups of Task 34.
Built-in checks, before anything is written (`results/task38_checks.csv`, 46 of 46 cells pass): the full rank reproduces the stored per-sample errors of VP (relative difference 5.9e-08, limit 2e-6) and the stored powers, and the rate loss and SGCS of hold equal the unit files.
Results (`results/task37_numbers.csv`): the 0.99 rule removes a singular value in 0 of 46 cells, so `vp_tk99` is VP everywhere. `vp_tk` chooses the full rank in 20 of 46 cells. One step ahead it changes the NMSE of VP by -0.10 to 0.02 dB on the QuaDRiGa and DeepMIMO sets (34 cells) and by -0.93 to -0.16 dB on RMC8, RMC9 and RTC3 (12 cells); a negative value is a lower NMSE than VP. The verdict against a model differs from that of VP in 0 of 78 units one step ahead and in 0 of 78 units over the full horizon. In multi-user rate `vp_tk` loses more than AR-N in 33 of 38 pairs of set and setting, as VP does. Run time 22.0 min. According to the notes of the planning chat, the script was run twice (the first run had `vp_tk` only, then `vp_tk99` was added); every `vp_tk` result is identical between the two runs, and the files here are from the second run.

**Rerunning the three computations.** The commands of the environment notes are below. `DATA` is a folder with `w2/<set>/X_test.pt` and `w1/<set>/X_test.mat`; `task25/units` is the folder of that name inside `kaggle/task25_outputs.zip`, unpacked; `OUT` is a new folder (never `results/`, which keeps its files); `WiFo-2` is the clone of the WiFo-2 repository at the pinned commit; `model_best.pkl` is `Base-dense/model_best.pkl` of the pinned checkpoint revision; `task34_out/task34_vp_groups.npz` is the file that Task 34 wrote (it is `results/task34_vp_groups.npz` here). `task34_vp_rate.py --download` fetches missing test files from Hugging Face at the pinned revisions (about 6 GB in all); Task 34 had fetched them with an earlier run of that option.

```
python task34_vp_rate.py --data DATA --units task25/units --out OUT
python task36_measured_copies.py --data DATA --units task25/units --w2-code WiFo-2 --ckpt model_best.pkl --out OUT
python task38_vp_rank.py --data DATA --units task25/units --vp-groups task34_out/task34_vp_groups.npz --out OUT
```

**`python task37_numbers.py`** recomputes, from the stored files, every number that is new or changed in version 7.0 (CPU, no model, no download, a few minutes) and writes `results/task37_numbers.csv` (140 rows with the columns key, value, detail). It refuses to overwrite that file, so in this folder it stops at once; to rerun it, move the stored file away first and compare the new file with the old one byte for byte. What it checks: before anything else it must reproduce, with its own bootstrap routine, every `ar_vp - model` row of `results/task27_pairs.csv` (156 rows, 78 units), and it stops if one verdict differs; it stops if the Task 36 files do not show four identical antennas and a passed comparison with Task 25; it recomputes the tables of Task 36, Task 34 and Task 38 from their array files (`task36_arrays.npz`; `task34_vp_groups.npz` with the unit files; `task38_arrays.npz`) and stops on any difference in an NMSE, a rate or a verdict; and it stops if the check file of Task 38 does not show 46 passed cells. Its section 7b holds two robustness checks that the letter does not use.

## Layout

| Folder | Content |
|---|---|
| `.` | Shared modules (`switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `wifo_setup.py`, `baselines_wifo.py`, `fair_wifo.py`, `paper_results.py`), the core modules of the Kaggle run (`task15b_core.py`, `task15b_bf16_force.py`, `task17_core.py`, `task20_core.py`, `task25_core.py`), the notebook builders (`build_kaggle_task*.py`, `task17_timing.py`, `task20_timing.py`), the import and summary scripts of the run (`import_task25_results.py`, `task25_summary_tables.py`), and the scripts of the letter: `task27_numbers.py` (statistics from the per-sample results), `task27_tables.py`, `task27_figures.py`, `task28_audit.py`, `task28_text_checks.py`, `task28_zip.py`, and the scripts of version 7.0: `task34_vp_rate.py`, `task36_measured_copies.py` and `task38_vp_rank.py` (the three computations of the cloud workspace), `task37_numbers.py` (every new number of version 7.0, recomputed from stored files) and `task37_copies_range_check.py` (laptop-side check of the identical antennas). |
| `kaggle/` | The notebook of the run (`task25_kaggle.ipynb`) with its cell sources, the run notes (`HOW_TO_RUN_task25.md`, and `HOW_TO_RUN_task20.md` and `HOW_TO_RUN_task15b.md`, which it refers to), the script that ran the notebook on a laptop in a small test mode, and `task25_outputs.zip`, the output archive of the FULL run (see below). |
| `results/` | `kaggle_task25_*.csv` (the CSV files of the run), `task25_summary_*.csv`, `task27_*.csv` (statistics, table and figure values), `task34_*`, `task36_*` and `task38_*` (results, run logs and environment notes of the three cloud computations), `task37_numbers.csv` and `task37_copies_range_check.csv`, `final_text_audit_v5_1.csv` (input of the audit), the audit of the final text (version 7.3): `final_text_audit_v7_3.csv`, `task28_statements_v7_3.csv`, `task28_text_checks_v7_3.csv`, the audit of version 7.2, the previous version of the text: `final_text_audit_v7_2.csv`, `task28_statements_v7_2.csv`, `task28_text_checks_v7_2.csv`, the audit of version 7.1, an earlier version: `final_text_audit_v7_1.csv`, `task28_statements_v7_1.csv`, `task28_text_checks_v7_1.csv`, the audit of version 7.0, an earlier version: `final_text_audit_v7_0.csv`, `task28_statements_v7_0.csv`, `task28_text_checks_v7_0.csv`, the audit of version 6.5, an older version of the text: `final_text_audit_v6_5.csv`, `task28_statements_v6_5.csv`, `task28_text_checks_v6_5.csv`. |

`kaggle/task25_outputs.zip` holds the 78 unit files (`task25/units/*.npz`: the per-sample errors of every method and the powers of the clean future, for one cell each, with a meta record), the CSV files of the run, its status and environment files and the printed tables. The console log of the run is not part of it, because it contains the name of the Kaggle account in dataset paths. It holds no channel data: only per-sample errors, powers, rates, similarity scores, fitted weights and settings.

## Rebuild both tables and both figures from the stored results (CPU, no model, no download)

Needs Python 3.13 with numpy, pandas and matplotlib (versions below). From this folder:

```
python task27_tables.py
python task27_figures.py
```

`task27_tables.py` reads `results/task27_distribution.csv`, `results/kaggle_task25_cells.csv`, `results/kaggle_task25_rate.csv` and `results/task34_vp_rate.csv` (the rate loss of VP, Task 34) and writes `paper/table_wifo_v6.tex` (Table I, 18 WiFo sets, 20 dB, step-1 NMSE) and `paper/table_wifo2_v6.tex` (Table II, 7 WiFo-2 sets; the rate cells of RMC8 and RMC9 are "--") and the two value files `results/task27_table_wifo_v6_values.csv`, `results/task27_table_wifo2_v6_values.csv`.
`task27_figures.py` reads `results/task27_pairs.csv`, `results/task27_distribution.csv`, `results/kaggle_task25_steps.csv`, `results/kaggle_task25_rate_steps.csv` and `results/task34_vp_rate_steps.csv` (the rate loss of VP per step, Task 34) and writes `paper/figs/fig_gap_vs_hold_v6.{pdf,png}`, `paper/figs/fig_per_step_v6.{pdf,png}` and the two value files `results/task27_fig_gap_vs_hold_values.csv`, `results/task27_fig_per_step_values.csv`.
`paper/` and `paper/figs/` are created when they are missing (each of the two scripts does this itself); both scripts here are byte-identical to those of the project. A file in `results/` that already exists is never overwritten: the scripts stop unless the new content is byte-identical, so a run in this folder checks the stored values.
The figures use Times New Roman when it is installed and DejaVu Serif otherwise, so the appearance of the PDF and PNG files can differ between machines. The plotted values do not.

## Recompute the statistics from the per-sample results

```
python task27_numbers.py
python task25_summary_tables.py
```

`task27_numbers.py` reads the unit files in `kaggle/task25_outputs.zip` and recomputes the pairs, the distribution, the autocorrelation and the counts (`results/task27_*.csv`) with the bootstrap rule of the letter (wider of the paired and the circular-block 95% interval, 2,000 resamples, seed 1234); `task25_summary_tables.py` aggregates the CSV files of the run (`results/task25_summary_*.csv`). Both write new files only and stop unless an existing file is byte-identical to the new content.
`import_task25_results.py` copied the CSV files of the archive into `results/` once, after the Kaggle run; the files are already here, so the script stops if it is run again.

## Audit and checks of the text

`task28_audit.py` and `task28_text_checks.py` compare every number and sentence of the final text (version 7.3) with the result files (including `results/task37_numbers.csv`) and run static checks on its LaTeX; `task28_zip.py` builds the upload bundle of the letter. They read the source of the letter (`paper/body_v6.tex`, which holds the text of version 7.3 under its old file name, the two table files and the two main files), which is not part of this repository, so they are included as code and cannot be rerun here. Their outputs are included:

- `results/final_text_audit_v7_3.csv`: 189 rows (one per claim), 164 match, 25 external (statements about the data sets, the literature or the repository that no result file can confirm), 0 mismatches. The column `change_vs_v7_2` says how each row differs from the audit of version 7.2: 188 unchanged, 1 sentence changed.
- `results/task28_statements_v7_3.csv`: the evidence for four statements of the text.
- `results/task28_text_checks_v7_3.csv`: 46 static checks, 44 pass, 0 fail, 2 information only (LaTeX was not compiled on the machine that ran the checks).

Version 7.3 changes one wording of the abstract of version 7.2 after the audit of 7.2, "helps; there, a control gives most of the one-step gain" (it read "on measured sets a control gives most of the gain"), because the share of the gain that the control reaches is a one-step figure; no number, table, figure or result file changed. The only row with a changed claim is `ABS-06`, which also gives, for comparison, the same share for the NMSE over the full horizon. In the column `change_vs_v7_2`, "sentence changed" marks every row whose sentence of the text contains the change. The audit script prints the two set names of row `LIM-01b` from a Python set, so that row can differ between two runs in the order of the names (the same characters in another order); that is not a change of content.

The three files `results/final_text_audit_v7_2.csv`, `results/task28_statements_v7_2.csv` and `results/task28_text_checks_v7_2.csv` belong to version 7.2, the previous version of the text, and stay here as the record of that version; the audit of version 7.3 reads the first of them for the column `change_vs_v7_2`: 189 rows, 164 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v7_1.csv`, `results/task28_statements_v7_1.csv` and `results/task28_text_checks_v7_1.csv` belong to version 7.1, an earlier version, and stay here as the record of that version: 189 rows, 164 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v7_0.csv`, `results/task28_statements_v7_0.csv` and `results/task28_text_checks_v7_0.csv` belong to version 7.0, an earlier version, and stay here as the record of that version: 188 rows, 163 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v6_5.csv`, `results/task28_statements_v6_5.csv` and `results/task28_text_checks_v6_5.csv` belong to version 6.5, an older version of the text, and stay here as the record of that version: 155 rows, 140 match, 15 external, 0 mismatches; 43 static checks, 41 pass, 0 fail, 2 information only. `results/final_text_audit_v5_1.csv` is the audit of version 5.1, whose unchanged claims the audit of version 7.3 reads as well.

## Rerun the experiments on Kaggle

The run was made with `task25_kaggle.ipynb` on Kaggle (one Tesla T4, Internet on), in mode FULL: 78 of 78 units finished, 3.54 GPU hours as recorded in its status file. On the laptop only a small test mode (TINY, CPU) of the notebook was run. The notebook has a switch in its first code cell, `MODE = "TINY"` or `MODE = "FULL"`. Run TINY first, then change the line to FULL. A unit that is finished is saved and skipped when the notebook runs again. The step-by-step notes, with the expected messages, are in `kaggle/HOW_TO_RUN_task25.md`.
The notebook needs an upload package (a Kaggle dataset folder) with the project code of this repository, the WiFo-Base checkpoint and a reference file that holds the pins and the laptop values of its self-tests. The packages are built by `build_kaggle_task*.py`. They are not part of this repository, because they contain third-party code and a checkpoint, and the builders also read laptop-side files that are not included (earlier per-sample results, the downloaded WiFo-2 code, timing files). The builders are included as the record of how the packages were made. To rerun the notebook, assemble its package as described in the run notes, with the third-party files from the next section. The notebook downloads WiFo-2's code, checkpoint and test files and the WiFo test sets at the pinned revisions below and checks size and sha256 (git blob id for code files) before it uses them.
After a FULL run, put the output archive into `kaggle/` and run `python import_task25_results.py`, `python task25_summary_tables.py` and `python task27_numbers.py` from this folder.

## Environment

Laptop (tables, figures, summaries, statistics): Windows 11 Home (10.0.22631), Python 3.13.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, torch 2.15.0+cpu (CPU); 8 CPU cores, no GPU. `requirements-lock.txt` lists every package of the laptop environment, and `requirements.txt` the packages that the tables, figures, summaries and statistics need.
Kaggle (from the environment file of the run): Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, timm 0.9.2, einops 0.8.2, joblib 1.6.0, h5py 3.14.0, hdf5storage 0.2.2, setproctitle 1.3.8, scikit-learn 1.6.1, tensorboard 2.21.0, psutil 5.9.5; one Tesla T4, 4 CPU cores. The notebook installs `timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard` and `joblib`.
Noise: complex Gaussian, seed 20261207, at 20 dB and at 10 dB, added to the history only.
Cloud workspace (Tasks 34, 36 and 38, CPU only): 2 CPU cores, no GPU; Linux, Python 3.13.18, numpy 2.5.3; the other packages of each run are in its environment note (`results/task34_environment.txt`, `results/task36_environment.txt`, `results/task38_environment.txt`).

## Third-party code, checkpoints and test sets (not redistributed here)

None of the files below is part of this repository. Every one is obtained from its owner at the pinned commit or revision. The notebook and the builders check the sizes and hashes listed here (copied from the reference file of the run, `task25_reference.json.gz`, which is part of its upload package and not of this repository). Check the licence terms of each source before you use it.

**WiFo (first model).**

- Code: https://github.com/liuboxun/WiFo at commit `313cc09f5576bf4c49c931cd99abb0ac5082d7e1`. The Kaggle run used the official code as committed. The laptop runs used the same commit with two files changed locally (`src/DataLoader.py`: an optional low-memory reader, no worker processes; `src/main.py`: an optional thread limit and a stop if the checkpoint lacks weights).
- Checkpoint `wifo_base.pkl`: Hugging Face model `liuboxun/WiFo`, revision `8168bb2fc595558a436f40d63f6cbae06a0d19e5`, 86,445,555 bytes, sha256 `5681e6dfbe3ebd358b01510f476b18a25a6616dcb5b88a31595b288aeba22fce`.
- Test sets D1 to D18: Hugging Face dataset `liuboxun/WiFo-dataset`, revision `59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6`.

**WiFo-2.**

- Code: https://github.com/PKU-PCNI/WiFo-2 at commit `f9a9368cffb05f66716404960b89b4bcf90db7e9`.
- Checkpoint `Base-dense/model_best.pkl` (Base-Dense): Hugging Face model `pku-pcni-lab/WiFo-2`, revision `133910df06cb1808ed3adf3c16ca8a62a92b10fd`, 65,915,784 bytes, sha256 `e097ba4a32511d78d244fceaba64d7e76f734bd09cd9d7c9e16c99d42c0d8a60`.
- Test sets: Hugging Face dataset `pku-pcni-lab/WiFo-2`, revision `d624bd7211a3c12c5599f3d0fdde16b0c452a414`. The first name is the file name in the repository, the second the name in the letter. The sets D17 and D18 of WiFo-2 are not the files D17 and D18 of WiFo.

Sizes and sha256 of the WiFo test sets (`liuboxun/WiFo-dataset`, revision `59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6`):

| Set | File | Bytes | sha256 |
|---|---|---|---|
| D1 | dataset/D1/X_test.mat | 189,683,266 | `5fcfebc2970735cbc2231ca78a73b7dec1e4789b9f429e12a2c5a7883eb1058d` |
| D2 | dataset/D2/X_test.mat | 380,007,923 | `1204d385910aed4bd13deedc2c27af8267a392189dc87ba18dfef3b8c02a23f0` |
| D3 | dataset/D3/X_test.mat | 126,666,513 | `99b28581a4eb4106fdb395f21b76c5b1283dd9bfd6e6fe6f8408de5acfb873d4` |
| D4 | dataset/D4/X_test.mat | 253,871,883 | `8d8f2b2026f2441a31820a03d7706d0517a978eb342c7c7ed7fd2ee6db56f11b` |
| D5 | dataset/D5/X_test.mat | 95,614,213 | `ea37e286f17e92c9751b36daeb1c50e7753cac8251dfd042b74745172d56fab1` |
| D6 | dataset/D6/X_test.mat | 378,953,256 | `c2eed8e61fdc7d32f19eb059b37a374f80d98c6325bad4d0e537d7c7305fdaae` |
| D7 | dataset/D7/X_test.mat | 254,386,201 | `35f74e9b1fbf3f80a41089d40356cc92768f23d19819bbab477f871b76aa965f` |
| D8 | dataset/D8/X_test.mat | 255,362,406 | `fbef458cd6b8432a20035113983b7ba299f0bd69921d1a8f87e0bd3d49bfd757` |
| D9 | dataset/D9/X_test.mat | 190,309,094 | `f2ea6a71782b8f06aaae958433deed55001d7f847868008e5a7ae481309a95bc` |
| D10 | dataset/D10/X_test.mat | 190,110,695 | `a47ebcf0bf393e0a4618732b4aca27da3bb48b6e20b755113aeee868a47bfcce` |
| D11 | dataset/D11/X_test.mat | 255,173,023 | `8c6f2f2f8a7aedbb8bb6fa5d39830fe76c8173d3ec6b61bfd8e39089e2ada909` |
| D12 | dataset/D12/X_test.mat | 253,425,253 | `709f2634d140ebca1b5e22bafb237b5bb511ff74721da37cd63cc21ca434911b` |
| D13 | dataset/D13/X_test.mat | 379,968,707 | `9daaf866d2bb34b227120e431eabc40b9d900da7b9540465a172e04a681f1ea1` |
| D14 | dataset/D14/X_test.mat | 380,403,076 | `0f3aa3d2cf08abfd93f322a798fbfea8f2443a1a5e90bd6367fa4840ded38f97` |
| D15 | dataset/D15/X_test.mat | 252,708,785 | `97493cc787c9e15c4c6e35dfc26c722c84b30eb299b8734ec75d45a64565671a` |
| D16 | dataset/D16/X_test.mat | 255,238,427 | `cf7557c147d6012c23bd65c54ff693e09b9241c9e3a1341677f25328ab06b7c9` |
| D17 | dataset/D17/X_test.mat | 251,727,155 | `ec464e45a3f4c96c4a5f2e63f9b1817d5b2181f49a4f69e9a598f2df90f9416f` |
| D18 | dataset/D18/X_test.mat | 380,464,242 | `feea3178d24a5c5f551f16bf270d580259a67f061be04ee91cab96661692da0b` |

Sizes and sha256 of the WiFo-2 test sets (`pku-pcni-lab/WiFo-2`, revision `d624bd7211a3c12c5599f3d0fdde16b0c452a414`):

| Set (name in the letter) | File | Bytes | sha256 |
|---|---|---|---|
| RM_070703 (RMC8) | RM_070703/X_test.pt | 65,537,591 | `b80414339fab094bccbde24f4f2f3389c709243af407448dd8b905559f61cae9` |
| RM_070704 (RMC9) | RM_070704/X_test.pt | 65,537,591 | `2d593bb53953f9aa733739586c22d064c83f121ab307127661bc636f09a6a0d6` |
| D17 (QC17) | D17/X_test.pt | 131,073,591 | `ed86730df6d3b349fca2db4a9f1202137a5ccc2cbb819523096cf719c3054791` |
| SionnaRT15 (RTC3) | SionnaRT15/X_test.pt | 196,609,591 | `a4dd4cd0a8ad35e669e1dbf30b3be9eaa81168b015a4f9b168d4d0f07dcaaeb8` |
| D18 (QC18) | D18/X_test.pt | 262,145,591 | `8adc002a97a7dfebeeb3772b717fb22eb266e6461ec75e74fff4a61bb5670a44` |
| D19 (QC19) | D19/X_test.pt | 262,145,591 | `061afc2291d72160087bfb17f50df6fc5d1d91bd3e2569781effed769ce407bb` |
| O1drone (DEC3) | O1drone/X_test.pt | 262,145,591 | `1c645492c6b29c336a890901688b2ccef7b0d41ba9d7f6fa832a34e9f3b36681` |

sha256 of the WiFo-2 code files at commit `f9a9368cffb05f66716404960b89b4bcf90db7e9`:

| File | Bytes | sha256 |
|---|---|---|
| DataLoader.py | 2,843 | `bad038da6839a11296f3cf97b28386c0c402b5a7cd00ba1b371ce66ffdba08b4` |
| Embed.py | 7,386 | `b91d1557a0eabd389581008f04e73eda1d212ce6b32fda91baec57a5b48c85c9` |
| inference.py | 3,310 | `2a79f5ddf915bfe06b289162e2ad77363288ac91bd384f4185d41a8d27b6c4b9` |
| main.py | 3,975 | `b3794f45028420ef800fdda051e6932aa2260c51a61e72f2299b1f4fc8687ef4` |
| mask_strategy.py | 9,527 | `74543b4c79f6b06be896d16d0bb29ce151cc9c6c68ef0160886918aee47601b4` |
| model.py | 47,044 | `753bba5c4502373e9ace6efda1925547b0550470e473b26077f651cecc637680` |

sha256 of the WiFo code files at commit `313cc09f5576bf4c49c931cd99abb0ac5082d7e1` (as committed):

| File | sha256 |
|---|---|
| src/DataLoader.py | `3dbb2ce79e4531fc6ac3a9f6713076e50d3d09913ee8f80cd5104bb36c071560` |
| src/Embed.py | `684d8ae9fa16a69183ee2e7046b73e120fc9caf8f3a19004841565700289075b` |
| src/main.py | `af1246930d895c9b56acf34d19d226a9e2e4c94f8b96bd3c61ba68245b5d0d07` |
| src/mask_strategy.py | `f92465346ccddc9635881c71cd295f3aca6fe74db05deb12695770470fd48a16` |
| src/model.py | `86e70a73b923e4116b7225bac6ae4e38e0433ef06aad04c1ae47ae3775c7ca49` |
| src/train.py | `79e994eedb8511731583ff019c57ae3a49d98b622addbcb5219b07c15a8bd68d` |
| src/utils.py | `76d55d96570da40e93e53440919e780e832970615c0877dd57d819f608ba63cc` |

## Acknowledgment

Generative AI was used extensively in this work. Anthropic's Claude, through the Claude app and Claude Code, was used to propose and plan the experiments, to write the experiment, analysis and plotting code, and to draft the text of all sections; it also ran three CPU-only computations: the rate of VP, its truncated variant and the measured sets with averaged copies. The authors ran all other experiments, reviewed the code, results and text, and take full responsibility for the content of this letter.

## How to cite

To be added when the letter has a venue and an identifier.

```
S. Raina and A. Raina, "Wireless Foundation Models Versus Vector Prony in Channel Prediction," <venue>, <year>. <DOI or URL>
```

## Licence

The code in this repository is released under the MIT licence (`LICENSE`, Copyright (c) 2026 Saksham Raina and Ayushi Raina). The licence covers this repository's own code only. It does not cover the third-party models, checkpoints, code and data sets listed above, which stay under their owners' licences and are not redistributed here. The result files and the per-sample archive hold numbers computed by this code on those test sets and contain no test data; the terms of the data sets still apply to how you use them.

## Integrity and what is left out

`MANIFEST.txt` lists the size and the sha256 of every file in this repository except itself, and the total size. `.gitattributes` switches the line-ending conversion of git off, so that a clone holds the files byte for byte as listed (the scripts compare new output with the stored files byte for byte).
Left out on purpose: the sources of WiFo and WiFo-2, checkpoints and model caches, test data, the upload packages and reference files of the Kaggle runs, the earlier development runs and the text pipeline of earlier versions of the letter, backups, caches, logs, the source of the letter and its figures, and the scripts that built and tested this folder.

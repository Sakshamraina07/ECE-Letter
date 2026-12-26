# Wireless Foundation Models Versus Prony Predictors in Channel Prediction: code and results

Saksham Raina and Ayushi Raina

Repository: https://github.com/Sakshamraina07/ECE-Letter

This repository holds the code and the stored results behind the letter of this title (version 8.0 of the text; version 7.3 is withdrawn, see "What changed in version 8.0").
It contains the project's own code, the per-sample results of the Kaggle run, the result files that the letter's tables, figures and text audit read, the results of six computations that were run in a cloud workspace (see below), and the audit files of the final text.
It does not contain the WiFo and WiFo-2 sources, any checkpoint, any test data, or the source of the letter.

## What the letter shows

1. The letter compares WiFo and WiFo-2 per prediction step with three classical predictors: vector Prony (VP), which has nothing to tune; the Prony-based angular-delay predictor with its transform, order and tap threshold chosen on noisy data, separately for each future step (PAD-N); and a noise-aware joint autoregressive predictor (AR-N). It uses 25 released test sets, two of them single-antenna measurements, with identical noisy inputs, a held-out test half, bootstrap intervals and no clean data in any tuning step.
2. One step ahead at 20 dB, VP beats WiFo on 16 of its 18 test sets and WiFo-2 on 14 of them; PAD-N on 15 and 14. WiFo-2 is ahead only on four slowly varying indoor sets, which are among the seven WiFo sets that have the configuration of a WiFo-2 pretraining set. The lead is gone within a few steps, and over the full horizon the models are mostly ahead.
3. On WiFo-2's own five multi-antenna sets, VP beats it one step ahead at 20 dB on four sets and PAD-N in nine of ten cases; at 10 dB no classical predictor beats it in six of ten cases. On the two measured sets, with the four copies of their single antenna averaged before prediction, WiFo-2 leads VP, PAD-N and AR-N in all eight cases; VP with the truncation of Yin et al. ties it once and beats it once.
4. PAD with the order of the WiFo paper (half the history length) is at least 5.64 dB behind VP on every set.
5. In multi-user rate (the five multi-antenna WiFo-2 sets and the 18 WiFo sets) AR-N is the strongest classical reference.
6. Blending WiFo-2 with AR-N lowers the one-step error in 18 of 20 cases and the multi-user rate loss in all 20. Control blends show that the AR part itself contributes mainly on the QuaDRiGa and DeepMIMO sets.
7. Every number of the text is checked against the stored results by an audit (see below).

## What changed in version 8.0

Version 7.3 of the text, which this repository held until this commit, is withdrawn. A fourth review found two errors in it. Both were checked against the sources and the data, and both are correct.

1. **PAD was left out for a wrong reason.** Version 7.3 said that a direct implementation of the Prony-based angular-delay predictor (PAD) is more than 6.5 dB behind a joint autoregressive predictor, and left PAD out. That PAD (Task 25) used only the order half the history length, for which every tap has as many equations as unknowns, so it fits the noise. With its transform, order and tap threshold chosen on noisy data it is competitive, and one step ahead it is better than VP on most sets. Version 8.0 adds it as PAD-N (Task 39) to every comparison, table and figure; with the order of the WiFo paper it is at least 5.64 dB behind VP on every set.
2. **The relation of the 18 WiFo sets to WiFo-2's pretraining data was called unknown.** Version 7.3 said that we do not know how WiFo-2's pretraining data relate to them. The WiFo-2 preprint lists its pretraining configurations (its Table 7), and seven of the 18 WiFo sets (D3, D4, D7, D8, D12, D15, D16) have exactly the configuration of one of them. The four sets on which WiFo-2 beats VP, PAD-N and AR-N (D3, D8, D12, D15) are among the seven. The text now names these sets and reports WiFo-2 split by them. The match is one of configurations (carrier frequency, subcarriers, array, scenario, speed range, sampling); it does not show that any test sample was used in pretraining.

Smaller changes: the two measured sets (RMC8, RMC9) are single-antenna links that come from the measurement platform of seven pretraining sets, so they are reported apart from the five multi-antenna WiFo-2 sets, with the four noisy copies of their single antenna averaged before every predictor (Tasks 36 and 40); a "case" is now one of the five multi-antenna sets at one noise level and one history/horizon split, which gives 20 cases instead of 28, and 38 set-setting pairs together with the 18 WiFo sets. Statements that held one step ahead only are scoped to one step ahead, the statement about a denoised hold is gone, and the rate results of RTC3 are marked as uninformative because the users of a group are nearly collinear there (Task 41). The title now says "Prony Predictors"; the claim that vector Prony is a stronger one-step reference than the classical baselines used so far is gone; the references of WiFo-INR and WiFo-R are new and the reference of Baddour et al. is no longer cited. The abstract, the Introduction, Sections II to IV, the Conclusion and the Limitations were rewritten, Table I and Table II gained a PAD-N column and a mark for the matched sets, and both figures were redrawn. The files of version 7 (`body_v6.tex`, the `*_v6` tables and figures, `task27_tables.py`, `task27_figures.py`, `task37_numbers.py` and every earlier result file) are kept for the record and are superseded for the letter by their version 8.0 counterparts.

## The two measured sets are single-antenna links

Two of the 25 test sets are the measured sets of WiFo-2: `RM_070703` (RMC8 in the letter) and `RM_070704` (RMC9). Version 6.5 of the text (commit `2ec6707c633aa1dee50815b38d45833a7236abe9` of this repository) treated them as four-antenna sets and included them in the multi-user rate. They are single-antenna links that the WiFo-2 release stores as four identical antennas.

**What was found.** In every one of the 2,000 samples of each of the two files the four antennas are bit-identical (RM_070703: 2,000 of 2,000 samples; RM_070704: 2,000 of 2,000 samples; `results/task36_antenna_copies.csv`, written by `task36_measured_copies.py`). The WiFo-2 preprint (arXiv:2511.22222v1, Methods, PKU-RM) describes the sets as measurements from a single-input single-output platform whose samples the release replicates four times along the antenna axis. That statement is the preprint's: no stored result confirms it, and the audit counts it as external.

**How it was checked.** (a) `task36_measured_copies.py` compared the four antennas of every sample of both files (cloud workspace, see the next section). (b) `task37_copies_range_check.py` repeats the check on the laptop with HTTP range requests against the pinned Hugging Face revision of the test files. It read 3 blocks of 64 samples of each measured file, with the antennas identical in 64 of 64 samples in every block, and, as a control, 3 blocks of 5 samples of the eight-antenna WiFo-2 set D17 (QC17 in the letter), with the antennas identical in 0 of 5 samples in every block. It transferred 6,357,227 bytes per measured file and 1,048,811 bytes for the control, saved nothing to disk, and wrote `results/task37_copies_range_check.csv`. (c) The notes of the planning chat for version 7.0 state that none of the other 23 test files has identical antennas. No stored result contains that check: of the other files only the control D17 was read, as described.

**Consequences for the letter (from version 7.0 on).**

1. A multi-user rate over four antennas that are one antenna is not meaningful, so RMC8 and RMC9 are left out of the multi-user rate. The rate covers the five multi-antenna WiFo-2 sets (QC17, QC18, QC19, DEC3, RTC3), 20 cases, and the 18 WiFo sets. The rate cells of RMC8 and RMC9 in Table II are "--".
2. Task 25 adds independent noise to each of the four copies, as to every antenna of every set. A method that pools the four copies therefore sees 6 dB less noise than one that treats them as four antennas. `task36_measured_copies.py` repeats the eight cells of the two sets (20 and 10 dB; history/horizon 8/8 and 12/4) with the four noisy copies replaced by their mean before any method sees them. One step ahead, WiFo-2 still leads VP in all eight cells, by 0.36 to 3.52 dB, and AR-N in all eight cells, by 0.36 to 1.69 dB (`results/task36_diffs.csv`, `results/task37_numbers.csv`). When the copies are averaged, the one-step NMSE of WiFo-2 changes by at most 0.13 dB, that of VP by up to 2.35 dB and that of AR-N by up to 1.56 dB.
3. The letter states the single-antenna finding in Section II (Task, Data and Protocol) and in its limitations paragraph.

## Computations run in a cloud workspace (Tasks 34, 36, 38, 39, 40 and 41)

Six computations were run by Claude (the AI assistant named in the Acknowledgment below) in the cloud workspace of the planning chat, on CPU only (2 CPU cores, no GPU; Linux, Python 3.13.18, numpy 2.5.3). The authors did not run them, and they were not run on Kaggle or on the laptop. Each started from a clone of this repository at commit `2ec6707c633aa1dee50815b38d45833a7236abe9` (version 6.5) plus the script of the task, and each read the 78 unit files of Task 25 (`kaggle/task25_outputs.zip`, unpacked: `task25/units`). Task 34 was run on 20 Dec 2026, Tasks 36 and 38 on 25 Dec 2026 (version 7.0), Tasks 39, 40 and 41 on 26 Dec 2026 (version 8.0; same commit, same environment type, plus `task39_pad.py` and the other scripts of the task). Each script, its log (`results/task34_run.log`, `results/task36_run.log`, `results/task38_run.log`) and its environment note (`results/task34_environment.txt`, `results/task36_environment.txt`, `results/task38_environment.txt`) are in this repository, and so are the files that the scripts wrote (`results/task34_*`, `results/task36_*`, `results/task38_*`, `results/task39_*`, `results/task40_*`, `results/task41_user_correlation.*`). The scripts read the sizes and sha256 of the test files (and, for Task 36, of the WiFo-2 code) from the tables in this README, so they run from this folder.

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

**Task 39, `task39_pad.py` (and `task39_merge.py`): the Prony-based angular-delay predictor tuned on noisy data.** Task 25 ran PAD only with the order half the history length (and three tap thresholds). For the 46 distinct test cells (28 on the WiFo-2 sets, 18 on the WiFo sets) the script runs PAD for every angular transform (the one-dimensional DFT; for planar arrays also the two-dimensional DFT in both orders of the published array size), every order (1, 2, 3, 4, and 6 for 12 history samples) and every tap threshold (0.75, 0.90, 0.99, 1.00), and builds four predictors that use no clean data: `pad_ps` (the setting chosen per future step on the noisy future of the selection half; PAD-N of the letter), `pad_n` (one setting for the whole horizon, chosen by the overall error like AR-N), `pad_4` (the order 4 of the WiFo-2 preprint) and `pad_s1` (the step-1 setting of `pad_ps` used at every step). NMSE, verdicts (the bootstrap rule of the letter), rate loss and SGCS are computed as for every other method.
Built-in checks per cell, before anything is written: with the one-dimensional transform and the order half the history length the script reproduces the stored per-sample errors of `ar_pad_g90`, `ar_pad_g99` and `ar_pad_g100` of Task 25 (relative difference below 2e-6); the powers, the user groups and the rate loss and SGCS of hold equal the unit files. `results/task39_checks.csv`: 46 of 46 cells pass. The WiFo-2 cells and the WiFo cells were run as two jobs started together, one per CPU core (31.3 and 18.5 min), and joined by `task39_merge.py` (`results/task39_merge.log`). According to its environment note, two earlier versions of the script were run first (one-dimensional transform only, then without the per-step choice); the files here are from the third version, the script in this repository. `task39_selftest.py` tests the new code on random data against a plain least-squares loop.
Inputs: the 25 test files, the unit files and `task34_vp_groups.npz`. Outputs: `results/task39_grid.csv` (every setting of every cell with its noisy selection score and its test NMSE), `task39_nmse.csv`, `task39_nmse_diffs.csv`, `task39_steps.csv`, `task39_rate.csv`, `task39_rate_diffs.csv`, `task39_sgcs.csv`, `task39_checks.csv` and `task39_arrays.npz` (the per-sample errors behind the tables, float32).

**Task 40, `task40_measured_avg_classical.py`: the predictors added in version 8.0 on the two measured sets with the copies averaged.** For the 8 cells of RMC8 and RMC9 the script averages the four noisy copies before any method sees them (the "averaged" input of Task 36) and runs VP with the Tufts-Kumaresan truncation (`vp_tk`, the rank chosen on the selection half as in Task 38) and the four PAD predictors (one-dimensional transform only, because one antenna has no angular axis). Built-in check: hold and full-rank VP reproduce the averaged arrays of Task 36 (relative difference below 2e-6). `results/task40_checks.csv`: 8 of 8 cells pass. Inputs: the two test files, the unit files and `results/task36_arrays.npz`. Outputs: `results/task40_nmse.csv`, `task40_diffs.csv`, `task40_checks.csv` and `task40_arrays.npz`. Run time about 1 min.

**Task 41, `task41_user_correlation.py`: how collinear are the users of a group?** For the five multi-antenna WiFo-2 sets (at 20 dB, history/horizon 8/8) the script takes the clean channel of the first future step of every test sample and, for every pair of users of every group stored in the unit file, the correlation |h_i^H h_j| / (|h_i| |h_j|) over the antennas, averaged over the subcarriers. It writes `results/task41_user_correlation.csv`: the median correlation per set is D17 0.3653; D18 0.3788; D19 0.2013; O1drone 0.2260; SionnaRT15 0.9616 (the log is `results/task41_user_correlation.log`). The same task ran `task41_numbers.py`, `task41_tables.py` and `task41_figures.py` (see "Rebuild both tables and both figures of version 8.0") and produced the files of version 8.0 that the audit reads; their environment note is `results/task41_environment.txt`.

**Rerunning the six computations.** The commands of the environment notes are below. `DATA` is a folder with `w2/<set>/X_test.pt` and `w1/<set>/X_test.mat`; `task25/units` is the folder of that name inside `kaggle/task25_outputs.zip`, unpacked; `OUT` is a new folder (never `results/`, which keeps its files); `WiFo-2` is the clone of the WiFo-2 repository at the pinned commit; `model_best.pkl` is `Base-dense/model_best.pkl` of the pinned checkpoint revision; `task34_out/task34_vp_groups.npz` is the file that Task 34 wrote (it is `results/task34_vp_groups.npz` here). `task34_vp_rate.py --download` fetches missing test files from Hugging Face at the pinned revisions (about 6 GB in all); Task 34 had fetched them with an earlier run of that option.

```
python task34_vp_rate.py --data DATA --units task25/units --out OUT
python task36_measured_copies.py --data DATA --units task25/units --w2-code WiFo-2 --ckpt model_best.pkl --out OUT
python task38_vp_rank.py --data DATA --units task25/units --vp-groups task34_out/task34_vp_groups.npz --out OUT
python task39_pad.py --data DATA --units task25/units --vp-groups task34_out/task34_vp_groups.npz --out OUT_W2 --family WiFo-2
python task39_pad.py --data DATA --units task25/units --vp-groups task34_out/task34_vp_groups.npz --out OUT_W1 --family WiFo
python task39_merge.py --first OUT_W2 --second OUT_W1 --out OUT
python task40_measured_avg_classical.py --data DATA --units task25/units --task36 task36_out/task36_arrays.npz --out OUT
python task41_user_correlation.py --data DATA --units task25/units --out OUT
```

`task36_out/task36_arrays.npz` is `results/task36_arrays.npz` here. **`python task37_numbers.py`** (version 7.0, superseded by `task41_numbers.py` for the letter of version 8.0) recomputes, from the stored files, every number that is new or changed in version 7.0 (CPU, no model, no download, a few minutes) and writes `results/task37_numbers.csv` (140 rows with the columns key, value, detail). It refuses to overwrite that file, so in this folder it stops at once; to rerun it, move the stored file away first and compare the new file with the old one byte for byte. What it checks: before anything else it must reproduce, with its own bootstrap routine, every `ar_vp - model` row of `results/task27_pairs.csv` (156 rows, 78 units), and it stops if one verdict differs; it stops if the Task 36 files do not show four identical antennas and a passed comparison with Task 25; it recomputes the tables of Task 36, Task 34 and Task 38 from their array files (`task36_arrays.npz`; `task34_vp_groups.npz` with the unit files; `task38_arrays.npz`) and stops on any difference in an NMSE, a rate or a verdict; and it stops if the check file of Task 38 does not show 46 passed cells. Its section 7b holds two robustness checks that the letter does not use.

## Layout

| Folder | Content |
|---|---|
| `.` | Shared modules (`switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `wifo_setup.py`, `baselines_wifo.py`, `fair_wifo.py`, `paper_results.py`), the core modules of the Kaggle run (`task15b_core.py`, `task15b_bf16_force.py`, `task17_core.py`, `task20_core.py`, `task25_core.py`), the notebook builders (`build_kaggle_task*.py`, `task17_timing.py`, `task20_timing.py`), the import and summary scripts of the run (`import_task25_results.py`, `task25_summary_tables.py`), and the scripts of the letter: `task27_numbers.py` (statistics from the per-sample results), `task27_tables.py`, `task27_figures.py`, `task28_audit.py`, `task28_text_checks.py`, `task28_zip.py`, and the scripts of version 7.0: `task34_vp_rate.py`, `task36_measured_copies.py` and `task38_vp_rank.py` (the three computations of the cloud workspace), `task37_numbers.py` (every new number of version 7.0, recomputed from stored files) and `task37_copies_range_check.py` (laptop-side check of the identical antennas), and the scripts of version 8.0: `task39_pad.py`, `task39_merge.py`, `task40_measured_avg_classical.py` and `task41_user_correlation.py` (the three further cloud computations), `task39_selftest.py` (self-test of the new code of `task39_pad.py` on random data), `task41_numbers.py` (every new number of version 8.0 and the pooled NMSE of the tables and figures, recomputed from stored files), `task41_tables.py` and `task41_figures.py` (Table I, Table II, Fig. 1 and Fig. 2 of version 8.0) and `task41_claims_check.py` (a mechanical check of a list of statement-source pairs against the text; it needs files that are not part of this repository). `task27_tables.py`, `task27_figures.py` and `task37_numbers.py` belong to version 7 and are superseded. |
| `kaggle/` | The notebook of the run (`task25_kaggle.ipynb`) with its cell sources, the run notes (`HOW_TO_RUN_task25.md`, and `HOW_TO_RUN_task20.md` and `HOW_TO_RUN_task15b.md`, which it refers to), the script that ran the notebook on a laptop in a small test mode, and `task25_outputs.zip`, the output archive of the FULL run (see below). |
| `results/` | `kaggle_task25_*.csv` (the CSV files of the run), `task25_summary_*.csv`, `task27_*.csv` (statistics, table and figure values), `task34_*`, `task36_*`, `task38_*`, `task39_*` and `task40_*` (results, run logs and environment notes of the cloud computations), `task41_user_correlation.csv` and its log, `task41_environment.txt`, `task41_numbers.csv`, `task41_pooled.csv`, the four value files of the tables and figures of version 8.0 (`task41_table_wifo_v8_values.csv`, `task41_table_wifo2_v8_values.csv`, `task41_fig_gap_vs_hold_values.csv`, `task41_fig_per_step_values.csv`), `task37_numbers.csv` and `task37_copies_range_check.csv`, `final_text_audit_v5_1.csv` (input of the audit), the audit of the final text (version 8.0): `final_text_audit_v8_0.csv`, `task28_statements_v8_0.csv`, `task28_text_checks_v8_0.csv`, the audit of version 7.3, the version that was withdrawn after the fourth review: `final_text_audit_v7_3.csv`, `task28_statements_v7_3.csv`, `task28_text_checks_v7_3.csv`, the audit of version 7.2, an earlier version: `final_text_audit_v7_2.csv`, `task28_statements_v7_2.csv`, `task28_text_checks_v7_2.csv`, the audit of version 7.1, an earlier version: `final_text_audit_v7_1.csv`, `task28_statements_v7_1.csv`, `task28_text_checks_v7_1.csv`, the audit of version 7.0, an earlier version: `final_text_audit_v7_0.csv`, `task28_statements_v7_0.csv`, `task28_text_checks_v7_0.csv`, the audit of version 6.5, an older version of the text: `final_text_audit_v6_5.csv`, `task28_statements_v6_5.csv`, `task28_text_checks_v6_5.csv`. |

`kaggle/task25_outputs.zip` holds the 78 unit files (`task25/units/*.npz`: the per-sample errors of every method and the powers of the clean future, for one cell each, with a meta record), the CSV files of the run, its status and environment files and the printed tables. The console log of the run is not part of it, because it contains the name of the Kaggle account in dataset paths. It holds no channel data: only per-sample errors, powers, rates, similarity scores, fitted weights and settings.

## Rebuild both tables and both figures of version 8.0 from the stored results (CPU, no model, no download)

Needs Python 3.13 with numpy, pandas and matplotlib (versions below). From this folder:

```
python task41_numbers.py
python task41_tables.py
python task41_figures.py
```

`task41_numbers.py` comes first. It recomputes every new or changed number of version 8.0 from the stored files (the unit files of `kaggle/task25_outputs.zip` and the array files of Tasks 36, 38, 39 and 40) and writes `results/task41_numbers.csv` (187 rows: key, value, detail) and `results/task41_pooled.csv` (972 rows: the pooled NMSE of PAD-N, of the other PAD variants and of VP with truncation in every unit, and of every method of the two measured sets with the four noisy copies averaged), which the tables and figures read. Before anything else it must reproduce, with its own bootstrap routine, every `ar_vp - model` row of `results/task27_pairs.csv` (156 rows, 78 units), and it stops if one verdict differs; it also stops if the check files of Tasks 38, 39 or 40 show a failed cell.
`task41_tables.py` reads `results/task27_distribution.csv`, `results/task41_pooled.csv`, `results/kaggle_task25_rate.csv`, `results/task34_vp_rate.csv` and `results/task39_rate.csv` and writes `paper/table_wifo_v8.tex` (Table I: 18 WiFo sets, 20 dB, step-1 NMSE, with a PAD-N column and a mark for the seven matched sets) and `paper/table_wifo2_v8.tex` (Table II: the five multi-antenna WiFo-2 sets, then RMC8 and RMC9 with the four copies averaged and without a rate) and the two value files `results/task41_table_wifo_v8_values.csv`, `results/task41_table_wifo2_v8_values.csv`.
`task41_figures.py` reads `results/task27_pairs.csv`, `results/task27_distribution.csv`, `results/task36_diffs.csv`, `results/task41_pooled.csv`, `results/kaggle_task25_steps.csv`, `results/task39_steps.csv`, `results/kaggle_task25_rate_steps.csv` and `results/task34_vp_rate_steps.csv` and writes `paper/figs/fig_gap_vs_hold_v8.{pdf,png}`, `paper/figs/fig_per_step_v8.{pdf,png}` and the two value files `results/task41_fig_gap_vs_hold_values.csv`, `results/task41_fig_per_step_values.csv`.
`paper/` and `paper/figs/` are created when they are missing; the scripts here are byte-identical to those of the project. A file in `results/` that already exists is never overwritten: the scripts stop unless the new content is byte-identical, so a run in this folder checks the stored values.
The figures use Times New Roman when it is installed, TeX Gyre Termes or DejaVu Serif otherwise, so the appearance of the PDF and PNG files can differ between machines. The plotted values do not.
The scripts of version 7 (`task27_tables.py`, `task27_figures.py`, with the file names ending in `_v6`) are kept for the record and are superseded by these three; they still run.

## Recompute the statistics from the per-sample results

```
python task27_numbers.py
python task25_summary_tables.py
```

`task27_numbers.py` reads the unit files in `kaggle/task25_outputs.zip` and recomputes the pairs, the distribution, the autocorrelation and the counts (`results/task27_*.csv`) with the bootstrap rule of the letter (wider of the paired and the circular-block 95% interval, 2,000 resamples, seed 1234); `task25_summary_tables.py` aggregates the CSV files of the run (`results/task25_summary_*.csv`). Both write new files only and stop unless an existing file is byte-identical to the new content.
`import_task25_results.py` copied the CSV files of the archive into `results/` once, after the Kaggle run; the files are already here, so the script stops if it is run again.

## Audit and checks of the text

`task28_audit.py` and `task28_text_checks.py` compare every number and sentence of the final text (version 8.0) with the result files (including `results/task41_numbers.csv` and, for statements kept from version 7.3, `results/task37_numbers.csv`) and run static checks on its LaTeX; `task28_zip.py` builds the upload bundle of the letter. They read the source of the letter (`paper/body_v8.tex`, the two table files, the two main files and `paper/refs.bib`), which is not part of this repository, so they are included as code and cannot be rerun here. Their outputs are included:

- `results/final_text_audit_v8_0.csv`: 159 rows (one per claim), 124 match, 34 external (statements about other papers, the data sets or the repository that no result file can confirm), 1 mismatch: `F11a` (Without the averaging WiFo-2 leads VP by 0.98 to 5.10~dB). The column `change_vs_v7_3` says how each row differs from the audit of version 7.3: 97 new row, 45 sentence changed, 13 unchanged, 4 values changed.
- `results/task28_statements_v8_0.csv`: the evidence for four statements of the text.
- `results/task28_text_checks_v8_0.csv`: 46 static checks, 44 pass, 0 fail, 2 information only (LaTeX was not compiled on the machine that ran the checks).

How the audit of version 8.0 works. The verdicts that the text uses (better, tied, worse) are computed a second time inside the audit, from the per-sample errors of the unit files and of the array files of Tasks 36, 38, 39 and 40, with the audit's own implementation of the bootstrap rule of the letter; that routine must first reproduce all 624 stored verdicts it is checked against, and a row is a match only if the audit's value, the stored file and the first computation (`results/task41_numbers.csv`) print identically. A range in the text is checked at both ends; a number that is on a rounding boundary is rounded half up. Statements about other papers are `external` and never `match`. Rows whose claim is unchanged from version 7.3 are carried from the audit of 7.3 after the claim string is found in the text. The audit also checks that every number token, number word, formula with a digit and set name of the text lies inside a claim, that no two rows claim the same text, and that the values of Table I, Table II, Fig. 1 and Fig. 2 equal the values recomputed from the per-sample errors and the rate files.
The one mismatch, `F11a`, is a difference between two runs and is reported, not repaired: Section IV-B says that without the averaging WiFo-2 leads VP by 0.98 to 5.10 dB on the two measured sets. In the Kaggle run of Task 25 the smallest of the eight differences is 0.9754 dB (it prints 0.98) and in the CPU rerun of Task 36 it is 0.9736 dB (it prints 0.97); the largest prints 5.10 in both. WiFo-2 ran on a GPU in one and on a CPU in the other. Neither the text nor the rule of the audit was changed.

The three files `results/final_text_audit_v7_3.csv`, `results/task28_statements_v7_3.csv` and `results/task28_text_checks_v7_3.csv` belong to version 7.3, the version that was withdrawn after the fourth review, and stay here as the record of that version; the audit of version 8.0 reads the first of them for the column `change_vs_v7_3`: 189 rows, 164 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v7_2.csv`, `results/task28_statements_v7_2.csv` and `results/task28_text_checks_v7_2.csv` belong to version 7.2, an earlier version, and stay here as the record of that version: 189 rows, 164 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v7_1.csv`, `results/task28_statements_v7_1.csv` and `results/task28_text_checks_v7_1.csv` belong to version 7.1, an earlier version, and stay here as the record of that version: 189 rows, 164 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v7_0.csv`, `results/task28_statements_v7_0.csv` and `results/task28_text_checks_v7_0.csv` belong to version 7.0, an earlier version, and stay here as the record of that version: 188 rows, 163 match, 25 external, 0 mismatches; 46 static checks, 44 pass, 0 fail, 2 information only. The three files `results/final_text_audit_v6_5.csv`, `results/task28_statements_v6_5.csv` and `results/task28_text_checks_v6_5.csv` belong to version 6.5, an older version of the text, and stay here as the record of that version: 155 rows, 140 match, 15 external, 0 mismatches; 43 static checks, 41 pass, 0 fail, 2 information only. `results/final_text_audit_v5_1.csv` is the audit of version 5.1, whose unchanged claims earlier audits read as well.

## Rerun the experiments on Kaggle

The run was made with `task25_kaggle.ipynb` on Kaggle (one Tesla T4, Internet on), in mode FULL: 78 of 78 units finished, 3.54 GPU hours as recorded in its status file. On the laptop only a small test mode (TINY, CPU) of the notebook was run. The notebook has a switch in its first code cell, `MODE = "TINY"` or `MODE = "FULL"`. Run TINY first, then change the line to FULL. A unit that is finished is saved and skipped when the notebook runs again. The step-by-step notes, with the expected messages, are in `kaggle/HOW_TO_RUN_task25.md`.
The notebook needs an upload package (a Kaggle dataset folder) with the project code of this repository, the WiFo-Base checkpoint and a reference file that holds the pins and the laptop values of its self-tests. The packages are built by `build_kaggle_task*.py`. They are not part of this repository, because they contain third-party code and a checkpoint, and the builders also read laptop-side files that are not included (earlier per-sample results, the downloaded WiFo-2 code, timing files). The builders are included as the record of how the packages were made. To rerun the notebook, assemble its package as described in the run notes, with the third-party files from the next section. The notebook downloads WiFo-2's code, checkpoint and test files and the WiFo test sets at the pinned revisions below and checks size and sha256 (git blob id for code files) before it uses them.
After a FULL run, put the output archive into `kaggle/` and run `python import_task25_results.py`, `python task25_summary_tables.py` and `python task27_numbers.py` from this folder.

## Environment

Laptop (tables, figures, summaries, statistics): Windows 11 Home (10.0.22631), Python 3.13.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, torch 2.15.0+cpu (CPU); 8 CPU cores, no GPU. `requirements-lock.txt` lists every package of the laptop environment, and `requirements.txt` the packages that the tables, figures, summaries and statistics need.
Kaggle (from the environment file of the run): Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, timm 0.9.2, einops 0.8.2, joblib 1.6.0, h5py 3.14.0, hdf5storage 0.2.2, setproctitle 1.3.8, scikit-learn 1.6.1, tensorboard 2.21.0, psutil 5.9.5; one Tesla T4, 4 CPU cores. The notebook installs `timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard` and `joblib`.
Noise: complex Gaussian, seed 20261207, at 20 dB and at 10 dB, added to the history only.
Cloud workspace (Tasks 34, 36, 38, 39, 40 and 41, CPU only): 2 CPU cores, no GPU; Linux, Python 3.13.18, numpy 2.5.3; the other packages of each run are in its environment note (`results/task34_environment.txt`, `results/task36_environment.txt`, `results/task38_environment.txt`, `results/task39_environment.txt`, `results/task40_environment.txt`, `results/task41_environment.txt`).
The tables, figures, numbers and audit of version 8.0 were also rerun on the laptop; the laptop outputs agree with those of the cloud workspace in every value file (the PDF files of the figures can differ in appearance).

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

Generative AI was used extensively in this work. Anthropic's Claude, through the Claude app and Claude Code, was used to propose and plan the experiments, to write the experiment, analysis and plotting code, and to draft the text of all sections; it also ran the CPU-only computations added after review (the rate of VP, its truncation, PAD-N, the averaged copies and the user correlation). The authors ran all other experiments, reviewed the code, results and text, and take full responsibility for the content of this letter.

## How to cite

To be added when the letter has a venue and an identifier.

```
S. Raina and A. Raina, "Wireless Foundation Models Versus Prony Predictors in Channel Prediction," <venue>, <year>. <DOI or URL>
```

## Licence

The code in this repository is released under the MIT licence (`LICENSE`, Copyright (c) 2026 Saksham Raina and Ayushi Raina). The licence covers this repository's own code only. It does not cover the third-party models, checkpoints, code and data sets listed above, which stay under their owners' licences and are not redistributed here. The result files and the per-sample archive hold numbers computed by this code on those test sets and contain no test data; the terms of the data sets still apply to how you use them.

## Integrity and what is left out

`MANIFEST.txt` lists the size and the sha256 of every file in this repository except itself, and the total size. `.gitattributes` switches the line-ending conversion of git off, so that a clone holds the files byte for byte as listed (the scripts compare new output with the stored files byte for byte).
Left out on purpose: the sources of WiFo and WiFo-2, checkpoints and model caches, test data, the upload packages and reference files of the Kaggle runs, the earlier development runs and the text pipeline of earlier versions of the letter, backups, caches, logs, the source of the letter and its figures, and the scripts that built and tested this folder.

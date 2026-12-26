# Wireless Foundation Models Versus Prony Predictors in Channel Prediction

Saksham Raina and Ayushi Raina

The letter compares the wireless foundation models WiFo and WiFo-2 with classical predictors on channel prediction, step by step, on 25 test sets. The classical predictors are tuning-free vector Prony (VP), a Prony angular-delay predictor (PAD, tuned on noisy data as PAD-N) and a noise-aware autoregression (AR-N). This repository holds the code and per-sample results of the Kaggle run, the code and logs of the CPU computations added after review, and the scripts that rebuild every table, figure and statistic of the letter from the stored results. It holds no model, test set or source of the letter.

This repository matches the submitted text of the letter (December 2026).

## Main results

- One step ahead at 20 dB, VP beats WiFo on 16 of its 18 test sets and WiFo-2 on 14 of them, and in 8 of the 10 multi-antenna cases of WiFo-2; PAD tuned per step on noisy data, on 15, 14 and 9.
- On the 18 sets WiFo-2 leads only on the four that change most slowly (D3, D8, D12, D15), and VP leads it by 11.24 to 11.77 dB on the two fastest (D10, D13). At step 4 a classical predictor has the lower error on only 5 of 18 sets against WiFo and 7 against WiFo-2.
- At 10 dB WiFo-2 is beaten only on the two fastest-changing of its five multi-antenna sets (4 of 10 cases). On the two measured sets, with the four copies averaged, VP, PAD-N and AR-N are better than WiFo-2 in 0 of 8 cases.
- Blending WiFo-2 with AR-N lowers the one-step error in 18 of 20 cases and the rate loss in 20 of 20.

## Repository layout

| Path | What it is |
|---|---|
| **Kaggle run** | |
| `kaggle/task25_kaggle.ipynb`, `kaggle/task25_cells*.py`, `kaggle/task25_ref_cell.py` | The notebook and the sources of its cells |
| `kaggle/HOW_TO_RUN_task25.md`, `kaggle/HOW_TO_RUN_task15b.md`, `kaggle/run_task25_locally.py` | Run notes (the second describes the base package); a small test mode on a laptop |
| `kaggle/task25_outputs.zip` | Archive of the full run: 78 units of per-sample errors, CSV files, status and environment files (no console log) |
| `build_kaggle_task25.py`, `build_kaggle_task07.py`, `build_kaggle_task17.py`, `task17_timing.py` | Build the upload package |
| `build_kaggle_task15b.py` | Builds the base package (the project code and the WiFo-Base checkpoint) |
| `switching.py`, `finetune_pilot.py`, `wifo_setup.py`, `wifo_eval.py`, `baselines_wifo.py`, `fair_wifo.py`, `paper_results.py`, `task15b_core.py`, `task15b_bf16_force.py`, `task17_core.py`, `task20_core.py`, `task25_core.py` | Modules that the notebook and the other scripts import |
| `import_task25_results.py` | Copies the CSV files of the archive to `results/` |
| **Statistics** | |
| `task27_numbers.py`, `task25_summary_tables.py`, `task37_numbers.py`, `task37_copies_range_check.py`, `task41_numbers.py` | Pairs, distributions, counts, summaries and every number quoted in the text |
| **CPU computations** | |
| `task34_vp_rate.py`, `task36_measured_copies.py`, `task38_vp_rank.py`, `task39_pad.py`, `task39_merge.py`, `task39_selftest.py`, `task40_measured_avg_classical.py`, `task41_user_correlation.py` | Computations on the stored results and the test files |
| **Tables and figures** | |
| `task41_tables.py`, `task41_figures.py` | Table I, Table II and the two figures |
| **Audit** | |
| `task28_audit.py`, `task28_text_checks.py` | The code that produced the audit files |
| **Results** | |
| `results/` | CSV files and summaries of the run, statistics, outputs, run logs and environment notes of the CPU computations, value files of the tables and figures, audit files |
| Root | `LICENSE`, `MANIFEST.txt` (size and sha256 of every file), `requirements.txt` (what the tables, figures and statistics need), `requirements-lock.txt` (every package of the laptop environment) |

## Reproduce

Run every command from the root of this repository. A script never overwrites a file in `results/`; it stops unless the new content is byte-identical, so a run checks the stored values.

**(a) Tables and figures from the stored results** (CPU, no model, no download).

```
python task41_tables.py
python task41_figures.py
```

They write `paper/table_wifo_v8.tex` (Table I), `paper/table_wifo2_v8.tex` (Table II), `paper/figs/fig_gap_vs_hold_v8.pdf` and `.png`, and `paper/figs/fig_per_step_v8.pdf` and `.png`. Time on the test laptop: under a minute for both. The PDF files can differ in appearance with the installed fonts; the plotted values do not.

**(b) Statistics from the per-sample results.**

```
python task27_numbers.py
python task25_summary_tables.py
python task37_numbers.py
python task41_numbers.py
```

They read the unit files in `kaggle/task25_outputs.zip` and the files of the CPU computations, and recompute `results/task27_*.csv`, `results/task25_summary_*.csv`, `results/task37_numbers.csv` and `results/task41_numbers.csv` (221 rows) with `results/task41_pooled.csv`. Time on the test laptop: about 4 min in total.

**(c) The experiments on Kaggle.** The run was made with `kaggle/task25_kaggle.ipynb` on one Tesla T4 (78 units, 3.54 GPU hours). The notebook needs an upload package with the code of this repository, the WiFo-Base checkpoint and a reference file. The packages are not included, because they contain third-party code and a checkpoint, and the builders (`build_kaggle_task*.py`) also read files of the authors' laptop that are not included; the builders are kept as the record of how the packages were made. `kaggle/HOW_TO_RUN_task15b.md` and `kaggle/HOW_TO_RUN_task25.md` are the authors' run notes. To rerun, assemble the package as they describe, run the notebook with `MODE = "TINY"` and then `"FULL"`, and import the archive with `import_task25_results.py`.

**What cannot be rerun here.** The source of the letter is not included, so `task28_audit.py` and `task28_text_checks.py` cannot be rerun. The models need a GPU. The test sets and checkpoints are not redistributed; the CPU computations of `task34_vp_rate.py` to `task41_user_correlation.py` need the test files at the revisions below. The Kaggle upload packages cannot be rebuilt from this repository alone.

## Data, models and third-party code

Nothing below is redistributed here. Get each item from its owner at the pinned revision. The licences were read from the repositories and model cards on 26 December 2026.

| Item | Source | Pinned revision | Licence |
|---|---|---|---|
| WiFo code | https://github.com/liuboxun/WiFo | `313cc09f5576bf4c49c931cd99abb0ac5082d7e1` | none declared in the repository |
| WiFo checkpoint | Hugging Face `liuboxun/WiFo` | `8168bb2fc595558a436f40d63f6cbae06a0d19e5` | Apache-2.0 (model card) |
| WiFo test sets D1 to D18 | Hugging Face dataset `liuboxun/WiFo-dataset` | `59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6` | Apache-2.0 (dataset card) |
| WiFo-2 code | https://github.com/PKU-PCNI/WiFo-2 | `f9a9368cffb05f66716404960b89b4bcf90db7e9` | none declared in the repository |
| WiFo-2 checkpoint (Base-Dense, `Base-dense/model_best.pkl`) | Hugging Face `pku-pcni-lab/WiFo-2` | `133910df06cb1808ed3adf3c16ca8a62a92b10fd` | MIT (model card) |
| WiFo-2 test sets | Hugging Face dataset `pku-pcni-lab/WiFo-2` | `d624bd7211a3c12c5599f3d0fdde16b0c452a414` | MIT (dataset card) |
| Python packages | PyPI | `requirements-lock.txt` | their own licences |

`task34_vp_rate.py`, `task36_measured_copies.py` and the scripts that import them read the sizes and sha256 values below to check the files.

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
| RM_070703 (RMC8) | RM_070703/X_test.pt | 65,537,591 | `b80414339fab094bccbde24f4f2f3389c709243af407448dd8b905559f61cae9` |
| RM_070704 (RMC9) | RM_070704/X_test.pt | 65,537,591 | `2d593bb53953f9aa733739586c22d064c83f121ab307127661bc636f09a6a0d6` |
| D17 (QC17) | D17/X_test.pt | 131,073,591 | `ed86730df6d3b349fca2db4a9f1202137a5ccc2cbb819523096cf719c3054791` |
| SionnaRT15 (RTC3) | SionnaRT15/X_test.pt | 196,609,591 | `a4dd4cd0a8ad35e669e1dbf30b3be9eaa81168b015a4f9b168d4d0f07dcaaeb8` |
| D18 (QC18) | D18/X_test.pt | 262,145,591 | `8adc002a97a7dfebeeb3772b717fb22eb266e6461ec75e74fff4a61bb5670a44` |
| D19 (QC19) | D19/X_test.pt | 262,145,591 | `061afc2291d72160087bfb17f50df6fc5d1d91bd3e2569781effed769ce407bb` |
| O1drone (DEC3) | O1drone/X_test.pt | 262,145,591 | `1c645492c6b29c336a890901688b2ccef7b0d41ba9d7f6fa832a34e9f3b36681` |

| WiFo-2 code file | Bytes | sha256 |
|---|---|---|
| DataLoader.py | 2,843 | `bad038da6839a11296f3cf97b28386c0c402b5a7cd00ba1b371ce66ffdba08b4` |
| Embed.py | 7,386 | `b91d1557a0eabd389581008f04e73eda1d212ce6b32fda91baec57a5b48c85c9` |
| inference.py | 3,310 | `2a79f5ddf915bfe06b289162e2ad77363288ac91bd384f4185d41a8d27b6c4b9` |
| main.py | 3,975 | `b3794f45028420ef800fdda051e6932aa2260c51a61e72f2299b1f4fc8687ef4` |
| mask_strategy.py | 9,527 | `74543b4c79f6b06be896d16d0bb29ce151cc9c6c68ef0160886918aee47601b4` |
| model.py | 47,044 | `753bba5c4502373e9ace6efda1925547b0550470e473b26077f651cecc637680` |

## Notes

- The measured sets RM_070703 (RMC8) and RM_070704 (RMC9) are single-antenna links that the WiFo-2 release stores as four identical antennas: in 2000 of 2000 samples of each file the four antennas are bit-identical (`results/task36_antenna_copies.csv`).
- The multi-user rate leaves them out; the tables show them with the four noisy copies averaged.
- A method is better, tied or worse than another on a set when the wider of the paired-bootstrap and circular-block-bootstrap 95% intervals of the NMSE difference (2,000 resamples, seed 1234) lies below zero, contains zero or lies above zero.
- The noise is complex Gaussian with seed 20261207, at 20 dB and at 10 dB, added to the history only.

## How the text was checked

The audit compares every number and sentence of the submitted text with the result files. Its file `results/final_text_audit_v8_4.csv` has 164 rows (one per claim): 130 match, 34 are external (statements about other papers, the data sets or this repository that no result file can confirm) and 0 are mismatches. `results/task28_text_checks_v8_4.csv` holds 46 static checks of the LaTeX (44 pass, 0 fail, 2 information only), and `results/task28_statements_v8_4.csv` the evidence for four statements.

## Use of AI

The AI assistant Claude was used to plan the experiments, to write the code, to draft the text and to run the CPU-only computations added after review. The authors reviewed all content and take full responsibility for it.

The CPU-only computations (`task34_vp_rate.py`, `task36_measured_copies.py`, `task38_vp_rank.py`, `task39_pad.py`, `task40_measured_avg_classical.py`, `task41_user_correlation.py`) were run by the AI assistant in a cloud workspace. Their environment notes (`results/task34_environment.txt`, `results/task36_environment.txt`, `results/task38_environment.txt`, `results/task39_environment.txt`, `results/task40_environment.txt`, `results/task41_environment.txt`) and run logs (`results/task34_run.log`, `results/task36_run.log`, `results/task38_run.log`, `results/task39_run.log`, `results/task40_run.log`, `results/task41_user_correlation.log`) are included.

## Environment

- Laptop (tables, figures, statistics): Windows 11 Home (10.0.22631), Python 3.13.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, torch 2.15.0+cpu (CPU); 8 CPU cores, no GPU.
- Kaggle run: Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, timm 0.9.2; one Tesla T4.
- Cloud workspace (CPU computations): 2 CPU cores, no GPU; Linux, Python 3.13.18, numpy 2.5.3; the other packages are in each environment note.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`, Copyright (c) 2026 Saksham Raina and Ayushi Raina). It covers this repository's own code only, not the third-party items above. The result files hold numbers computed on the test sets and no test data; the terms of the data sets apply to their use.

## How to cite

Saksham Raina and Ayushi Raina, "Wireless Foundation Models Versus Prony Predictors in Channel Prediction," letter, December 2026. Code and results: https://github.com/Sakshamraina07/ECE-Letter.

## Contact

Open an issue at https://github.com/Sakshamraina07/ECE-Letter/issues.

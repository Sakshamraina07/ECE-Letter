# Wireless Foundation Models Versus Vector Prony in Channel Prediction: code and results

Saksham Raina and Ayushi Raina

Repository: https://github.com/Sakshamraina07/ECE-Letter

This repository holds the code and the stored results behind the letter of this title (version 6.5 of the text).
It contains the project's own code, the per-sample results of the Kaggle run, the result files that the letter's tables, figures and text audit read, and the two audit files of the final text.
It does not contain the WiFo and WiFo-2 sources, any checkpoint, any test data, or the source of the letter.

## What the letter shows

1. The letter compares WiFo and WiFo-2 per prediction step with vector Prony (VP), a published predictor with nothing to tune, and with a noise-aware joint autoregressive predictor (AR-N), on 25 released test sets, two of them measured, with identical noisy inputs, a held-out test half, bootstrap intervals and no clean data in any tuning step.
2. One step ahead at 20 dB, VP beats WiFo on 16 of its 18 test sets, and WiFo-2 on 14 of those sets and on four of its own seven.
3. Over the full horizon the models mostly win, and WiFo-2 also at 10 dB and on both measured sets.
4. Blending WiFo-2 with AR-N lowers the one-step error in 26 of 28 cases and the multi-user rate loss in 24. Control blends show that the AR part itself contributes only on the simulated and DeepMIMO sets; on the measured sets a denoised hold does almost as well.
5. Every number of the text is checked against the stored results by an audit (see below).

## Layout

| Folder | Content |
|---|---|
| `.` | Shared modules (`switching.py`, `finetune_pilot.py`, `wifo_eval.py`, `wifo_setup.py`, `baselines_wifo.py`, `fair_wifo.py`, `paper_results.py`), the core modules of the Kaggle run (`task15b_core.py`, `task15b_bf16_force.py`, `task17_core.py`, `task20_core.py`, `task25_core.py`), the notebook builders (`build_kaggle_task*.py`, `task17_timing.py`, `task20_timing.py`), the import and summary scripts of the run (`import_task25_results.py`, `task25_summary_tables.py`), and the scripts of the letter: `task27_numbers.py` (statistics from the per-sample results), `task27_tables.py`, `task27_figures.py`, `task28_audit.py`, `task28_text_checks.py`, `task28_zip.py`. |
| `kaggle/` | The notebook of the run (`task25_kaggle.ipynb`) with its cell sources, the run notes (`HOW_TO_RUN_task25.md`, and `HOW_TO_RUN_task20.md` and `HOW_TO_RUN_task15b.md`, which it refers to), the script that ran the notebook on a laptop in a small test mode, and `task25_outputs.zip`, the output archive of the FULL run (see below). |
| `results/` | `kaggle_task25_*.csv` (the CSV files of the run), `task25_summary_*.csv`, `task27_*.csv` (statistics, table and figure values), `final_text_audit_v5_1.csv` (input of the audit), and the audit of the final text: `final_text_audit_v6_5.csv`, `task28_statements_v6_5.csv`, `task28_text_checks_v6_5.csv`. |

`kaggle/task25_outputs.zip` holds the 78 unit files (`task25/units/*.npz`: the per-sample errors of every method and the powers of the clean future, for one cell each, with a meta record), the CSV files of the run, its status and environment files and the printed tables. The console log of the run is not part of it, because it contains the name of the Kaggle account in dataset paths. It holds no channel data: only per-sample errors, powers, rates, similarity scores, fitted weights and settings.

## Rebuild both tables and both figures from the stored results (CPU, no model, no download)

Needs Python 3.13 with numpy, pandas and matplotlib (versions below). From this folder:

```
python task27_tables.py
python task27_figures.py
```

`task27_tables.py` reads `results/task27_distribution.csv`, `results/kaggle_task25_cells.csv` and `results/kaggle_task25_rate.csv` and writes `paper/table_wifo_v6.tex` (Table I, 18 WiFo sets, 20 dB, step-1 NMSE) and `paper/table_wifo2_v6.tex` (Table II, 7 WiFo-2 sets) and the two value files `results/task27_table_wifo_v6_values.csv`, `results/task27_table_wifo2_v6_values.csv`.
`task27_figures.py` reads `results/task27_pairs.csv`, `results/task27_distribution.csv`, `results/kaggle_task25_steps.csv` and `results/kaggle_task25_rate_steps.csv` and writes `paper/figs/fig_gap_vs_hold_v6.{pdf,png}`, `paper/figs/fig_per_step_v6.{pdf,png}` and the two value files `results/task27_fig_gap_vs_hold_values.csv`, `results/task27_fig_per_step_values.csv`.
`paper/` and `paper/figs/` are created when they are missing; this is the only difference between `task27_tables.py` here and in the project (one `os.makedirs` line). A file in `results/` that already exists is never overwritten: the scripts stop unless the new content is byte-identical, so a run in this folder checks the stored values.
The figures use Times New Roman when it is installed and DejaVu Serif otherwise, so the appearance of the PDF and PNG files can differ between machines. The plotted values do not.

## Recompute the statistics from the per-sample results

```
python task27_numbers.py
python task25_summary_tables.py
```

`task27_numbers.py` reads the unit files in `kaggle/task25_outputs.zip` and recomputes the pairs, the distribution, the autocorrelation and the counts (`results/task27_*.csv`) with the bootstrap rule of the letter (wider of the paired and the circular-block 95% interval, 2,000 resamples, seed 1234); `task25_summary_tables.py` aggregates the CSV files of the run (`results/task25_summary_*.csv`). Both write new files only and stop unless an existing file is byte-identical to the new content.
`import_task25_results.py` copied the CSV files of the archive into `results/` once, after the Kaggle run; the files are already here, so the script stops if it is run again.

## Audit and checks of the text

`task28_audit.py` and `task28_text_checks.py` compare every number and sentence of the final text (version 6.5) with the result files and run static checks on its LaTeX; `task28_zip.py` builds the upload bundle of the letter. They read the source of the letter (`paper/body_v6.tex`, the two table files and the two main files), which is not part of this repository, so they are included as code and cannot be rerun here. Their outputs are included:

- `results/final_text_audit_v6_5.csv`: 155 rows (one per claim), 140 match, 15 external (statements about the data sets, the literature or the repository that no result file can confirm), 0 mismatches.
- `results/task28_statements_v6_5.csv`: the evidence for four statements of the text.
- `results/task28_text_checks_v6_5.csv`: 43 static checks, 41 pass, 0 fail, 2 information only (LaTeX was not compiled on the machine that ran the checks).

## Rerun the experiments on Kaggle

The run was made with `task25_kaggle.ipynb` on Kaggle (one Tesla T4, Internet on), in mode FULL: 78 of 78 units finished, 3.54 GPU hours as recorded in its status file. On the laptop only a small test mode (TINY, CPU) of the notebook was run. The notebook has a switch in its first code cell, `MODE = "TINY"` or `MODE = "FULL"`. Run TINY first, then change the line to FULL. A unit that is finished is saved and skipped when the notebook runs again. The step-by-step notes, with the expected messages, are in `kaggle/HOW_TO_RUN_task25.md`.
The notebook needs an upload package (a Kaggle dataset folder) with the project code of this repository, the WiFo-Base checkpoint and a reference file that holds the pins and the laptop values of its self-tests. The packages are built by `build_kaggle_task*.py`. They are not part of this repository, because they contain third-party code and a checkpoint, and the builders also read laptop-side files that are not included (earlier per-sample results, the downloaded WiFo-2 code, timing files). The builders are included as the record of how the packages were made. To rerun the notebook, assemble its package as described in the run notes, with the third-party files from the next section. The notebook downloads WiFo-2's code, checkpoint and test files and the WiFo test sets at the pinned revisions below and checks size and sha256 (git blob id for code files) before it uses them.
After a FULL run, put the output archive into `kaggle/` and run `python import_task25_results.py`, `python task25_summary_tables.py` and `python task27_numbers.py` from this folder.

## Environment

Laptop (tables, figures, summaries, statistics): Windows 11 Home (10.0.22631), Python 3.13.1, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, torch 2.15.0+cpu (CPU); 8 CPU cores, no GPU. `requirements-lock.txt` lists every package of the laptop environment, and `requirements.txt` the packages that the tables, figures, summaries and statistics need.
Kaggle (from the environment file of the run): Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3, timm 0.9.2, einops 0.8.2, joblib 1.6.0, h5py 3.14.0, hdf5storage 0.2.2, setproctitle 1.3.8, scikit-learn 1.6.1, tensorboard 2.21.0, psutil 5.9.5; one Tesla T4, 4 CPU cores. The notebook installs `timm==0.9.2`, `hdf5storage`, `setproctitle`, `einops`, `scikit-learn`, `tensorboard` and `joblib`.
Noise: complex Gaussian, seed 20261207, at 20 dB and at 10 dB, added to the history only.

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

## AI-use statement

Generative AI was used extensively in this work. Anthropic's Claude, through the Claude app and Claude Code, was used to propose and plan the experiments, to write the experiment, analysis and plotting code, and to draft the text of all sections. The authors ran the experiments, reviewed the code, results and text, and take full responsibility for the content of this letter.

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

"""Task 07: build the Kaggle package. No model is run here.

    python build_kaggle_task07.py             (re)builds kaggle/wireless_tsfm_code.zip and kaggle/task07_kaggle.ipynb
    python build_kaggle_task07.py --refresh   also recomputes the reference numbers (file hashes, noise statistics)

Inputs (read-only): the five code files; results/wifo_dataset_info.csv, wifo_eval_runs.csv,
wifo_eval_per_sample_<D>.csv, wifo_fair_overall.csv, wifo_fair_per_step.csv, wifo_fair_bootstrap.csv,
wifo_baselines_per_sample_<D>.csv; the six test sets in data/wifo/dataset and the Chronos-2 snapshot in
models/hf_cache (both only hashed and, for the test sets, read to rebuild the first 16 noisy samples).

Outputs, all in kaggle/:
    wireless_tsfm_code.zip      the code the notebook imports (no data, no models, no results)
    task07_kaggle.ipynb         built from task07_cells.py plus the reference numbers
    task07_reference.json       the reference numbers embedded in the notebook (cache; --refresh rebuilds)
Random numbers: the recorded noise stream of wifo_eval.py (seed 20261207), and the positions of the 64
entries per sample used by the notebook's noise check (seed 20261208, set index, sample index).
"""
import argparse
import ast
import base64
import csv
import glob
import hashlib
import io
import json
import os
import sys
import tokenize
import zipfile
import zlib

import numpy as np

import baselines_wifo as bw
import paper_results as pr
import wifo_eval as we
import wifo_setup as ws

ROOT = os.path.dirname(os.path.abspath(__file__))
KAGGLE = os.path.join(ROOT, "kaggle")
RES = os.path.join(ROOT, "results")
CODE_FILES = ["switching.py", "finetune_pilot.py", "wifo_eval.py", "baselines_wifo.py", "fair_wifo.py"]
ORDER = ["D1", "D2", "D3", "D5", "D17", "D18"]
N_SELECT, CHECK_SAMPLES = 500, 16
N_ENTRIES, ENTRY_SIGMA, ENTRY_SEED = 64, 3.0, 20261208     # fixed entries of the noise check and their seed
CELLS, NOTEBOOK = os.path.join(KAGGLE, "task07_cells.py"), os.path.join(KAGGLE, "task07_kaggle.ipynb")
CODE_ZIP, REF_JSON = os.path.join(KAGGLE, "wireless_tsfm_code.zip"), os.path.join(KAGGLE, "task07_reference.json")
CHRONOS_SNAPSHOTS = bw.CHRONOS_SNAPSHOTS


def sha256_file(path, piece=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(piece)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rows_of(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **want):
    hit = [r for r in rows if all(r[k] == str(v) for k, v in want.items())]
    if len(hit) != 1:
        raise RuntimeError(f"STOP: {len(hit)} rows match {want}, expected 1")
    return hit[0]


# ----------------------------------------------------------------------------- reference numbers
def notebook_stats_function():
    """noisy_stats as written in the notebook cells, so that laptop and Kaggle run the same text."""
    import math
    text = open(CELLS, encoding="utf-8").read()
    begin, end = text.index("# --- noisy_stats begin"), text.index("# --- noisy_stats end")
    ns = dict(np=np, math=math, hashlib=hashlib)
    exec(compile(text[begin:end], "<noisy_stats from task07_cells.py>", "exec"), ns)
    return ns["noisy_stats"]


def build_reference():
    stats_fn = notebook_stats_function()
    info, runs = rows_of("wifo_dataset_info.csv"), rows_of("wifo_eval_runs.csv")
    fo, fs, fb = rows_of("wifo_fair_overall.csv"), rows_of("wifo_fair_per_step.csv"), rows_of("wifo_fair_bootstrap.csv")
    snaps = sorted(glob.glob(os.path.join(CHRONOS_SNAPSHOTS, "*")))
    if len(snaps) != 1:
        raise RuntimeError(f"STOP: expected one Chronos-2 snapshot, found {len(snaps)}")
    ref = dict(data_repo=ws.DATA_REPO, data_rev=ws.DATA_REV, chronos_repo="amazon/chronos-2",
               chronos_rev=os.path.basename(snaps[0]), noise_seed=we.NOISE_SEED, snr_db=we.SNR_DB,
               dataset_order=ORDER, datasets={},
               chronos_files={n: dict(bytes=os.path.getsize(os.path.join(snaps[0], n)),
                                      sha256=sha256_file(os.path.join(snaps[0], n)))
                              for n in ("config.json", "model.safetensors")})
    wifo_b64 = {}
    for d in ORDER:
        print(f"{d}: reference numbers ...", flush=True)
        i, r = one(info, dataset=d), one(runs, dataset=d)
        path = we.mat_path(d)
        shape = [int(v) for v in i["array_shape"].split("x")]
        ms = float(r["mean_square"])
        t1 = pr.PAPER_TABLE1[d]
        e = dict(shape=shape, bytes=os.path.getsize(path), file_size_mb_csv=i["file_size_mb"], sha256=sha256_file(path),
                 mean_square=r["mean_square"], history_len=int(r["history_len"]), future_len=int(r["future_len"]),
                 fc_ghz=t1["fc_ghz"], dt_ms=t1["dt_ms"], speed_min_kmh=t1["v_min"], speed_max_kmh=t1["v_max"],
                 fd_ts_min=pr.fd_ts(t1["v_min"], t1["fc_ghz"], t1["dt_ms"]),
                 fd_ts_max=pr.fd_ts(t1["v_max"], t1["fc_ghz"], t1["dt_ms"]))
        if f"{e['bytes'] / 1e6:.2f}" != e["file_size_mb_csv"]:
            raise RuntimeError(f"STOP: {d}: local file size differs from results/wifo_dataset_info.csv")
        fut = e["future_len"]

        # first 16 noisy samples, exactly as wifo_eval / baselines_wifo build them: per-sample statistics for
        # the notebook's tolerance check (the statistics function is the notebook's own text)
        src = bw.CleanSource(d, limit=CHECK_SAMPLES)
        clean16 = np.ascontiguousarray(src[0:CHECK_SAMPLES])
        _, _, noisy = next(we.noisy_blocks(clean16, ms, we.NOISE_SEED, CHECK_SAMPLES))
        src.close()
        noisy = np.ascontiguousarray(noisy)
        assert noisy.dtype == np.float32 and noisy.shape == (CHECK_SAMPLES, 2, shape[1], shape[2], shape[3])
        std, L = np.float32(we.noise_std(ms)), e["history_len"]
        e["noisy16"] = []
        for k in range(CHECK_SAMPLES):
            st = stats_fn(noisy[k], clean16[k], std)
            # 64 entries of the history whose noise is within ENTRY_SIGMA standard deviations, drawn with a
            # recorded seed; flat positions in the sample array [2, T, A, K]
            ok = np.zeros(noisy[k].shape, dtype=bool)
            ok[:, :L] = np.abs(noisy[k][:, :L] - clean16[k][:, :L]) <= np.float32(ENTRY_SIGMA) * std
            cand = np.flatnonzero(ok.ravel())
            idx = np.sort(np.random.default_rng([ENTRY_SEED, ORDER.index(d), k]).choice(cand, N_ENTRIES, replace=False))
            st["idx"] = [int(v) for v in idx]
            st["val"] = [float(v) for v in noisy[k].ravel()[idx]]
            e["noisy16"].append(st)
        e["noisy16_entry_seed"], e["noisy16_entry_sigma"] = ENTRY_SEED, ENTRY_SIGMA

        # Task 04 numbers on the test half (clean target, linear NMSE)
        w = dict(dataset=d, split="test", target="clean")
        ar = one(fo, method="ar_joint", p_rule="selected_first_half", **w)
        e["selected_p"] = int(ar["p"])
        t4 = {"wifo": dict(overall=one(fo, method="wifo", **w)["nmse"],
                           step1=one(fs, method="wifo", future_step=1, **w)["nmse"],
                           last_step=one(fs, method="wifo", future_step=fut, **w)["nmse"]),
              "ar_joint": dict(overall=ar["nmse"],
                               step1=one(fs, method="ar_joint", p_rule="selected_first_half", future_step=1, **w)["nmse"],
                               last_step=one(fs, method="ar_joint", p_rule="selected_first_half", future_step=fut,
                                             **w)["nmse"])}
        base = rows_of(f"wifo_baselines_per_sample_{d}.csv")
        hold = sorted((r2 for r2 in base if r2["method"] == "hold"), key=lambda r2: int(r2["sample"]))[N_SELECT:]
        assert len(hold) == N_SELECT and int(hold[0]["sample"]) == N_SELECT
        t4["hold"] = dict(overall=repr(float(np.mean([float(r2["nmse_clean"]) for r2 in hold]))),
                          step1=repr(float(np.mean([float(r2["nmse_clean_step1"]) for r2 in hold]))),
                          last_step=repr(float(np.mean([float(r2[f"nmse_clean_step{fut}"]) for r2 in hold]))))
        e["task04"] = t4
        e["task04_boot"] = {}
        for stat in ("step1", "last_step", "overall"):
            b = one(fb, dataset=d, method="ar_joint", p_rule="selected_first_half", statistic=stat, split="test",
                    target="clean")
            e["task04_boot"][stat] = [b["diff_db"], b["ci95_low_db"], b["ci95_high_db"]]

        # Task 03: Chronos-2 zero-shot on the laptop, samples 1 and 2
        c2 = {r2["sample"]: r2 for r2 in base if r2["method"] == "chronos2_zero_shot" and r2["sample"] in ("0", "1")}
        e["task03_c2"] = {k: dict(nmse_clean=float(v["nmse_clean"]), nmse_clean_step1=float(v["nmse_clean_step1"]))
                          for k, v in c2.items()}
        assert sorted(e["task03_c2"]) == ["0", "1"]

        # Task 02: WiFo's squared error per test sample and step (clean target)
        wrows = sorted(rows_of(f"wifo_eval_per_sample_{d}.csv"), key=lambda r2: int(r2["sample"]))[N_SELECT:]
        assert len(wrows) == N_SELECT and int(wrows[0]["sample"]) == N_SELECT
        err = np.array([[float(r2[f"err_clean_step{s + 1}"]) for s in range(fut)] for r2 in wrows], dtype="<f8")
        pw = np.array([[float(r2[f"pow_clean_step{s + 1}"]) for s in range(fut)] for r2 in wrows], dtype="<f8")
        got = float((err.mean(axis=1) / pw.mean(axis=1)).mean())
        if abs(got / float(t4["wifo"]["overall"]) - 1.0) > 1e-12:
            raise RuntimeError(f"STOP: {d}: embedded WiFo errors do not reproduce the Task 04 overall NMSE")
        wifo_b64[d] = base64.b64encode(zlib.compress(err.tobytes(), 9)).decode("ascii")
        ref["datasets"][d] = e
    return dict(ref=ref, wifo_err_b64=wifo_b64)


# ----------------------------------------------------------------------------- code zip
def build_zip():
    sha = {}
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE_FILES:
            data = open(os.path.join(ROOT, name), "rb").read()
            sha[name] = hashlib.sha256(data).hexdigest()
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 8, 0, 0, 0))     # fixed stamp: the zip is reproducible
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, data)
    return sha


# ----------------------------------------------------------------------------- Python 3.10/3.11 check
def old_python_problems(source, label):
    """Kaggle may run Python 3.10 or 3.11. Parse with the 3.10 grammar and look for f-string features that
    only Python 3.12+ accepts (same quote reused, backslash or comment inside a replacement field)."""
    problems = []
    try:
        ast.parse(source, feature_version=(3, 10))
    except SyntaxError as e:
        problems.append(f"{label}: line {e.lineno}: {e.msg}")
    stack = []                                   # [quote, depth of braces] per open f-string
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            quote = tok.string.lstrip("rRbBfFuU")
            if stack and stack[-1][1] > 0 and quote[0] == stack[-1][0][0]:
                problems.append(f"{label}: line {tok.start[0]}: nested f-string reuses the quote {quote[0]}")
            stack.append([quote, 0])
        elif tok.type == tokenize.FSTRING_END:
            stack.pop()
        elif stack:
            if tok.type == tokenize.OP and tok.string == "{":
                stack[-1][1] += 1
            elif tok.type == tokenize.OP and tok.string == "}":
                stack[-1][1] -= 1
            elif stack[-1][1] > 0:
                if tok.type == tokenize.STRING and tok.string.lstrip("rRbBuU")[0] == stack[-1][0][0]:
                    problems.append(f"{label}: line {tok.start[0]}: string inside an f-string reuses the quote")
                if tok.type == tokenize.COMMENT or "\\" in tok.string and tok.type != tokenize.FSTRING_MIDDLE:
                    problems.append(f"{label}: line {tok.start[0]}: backslash or comment inside an f-string field")
                if tok.type in (tokenize.NL, tokenize.NEWLINE) and len(stack[-1][0]) == 1:
                    problems.append(f"{label}: line {tok.start[0]}: line break inside a single-quoted f-string field")
    return problems


# ----------------------------------------------------------------------------- notebook
def split_cells(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            tag = line[4:].strip()
            kind, buf = {"[markdown]": "markdown", "[ref]": "ref"}.get(tag, "code"), []
        else:
            buf.append(line)
    cells.append((kind, buf))
    return cells


def build_notebook(reference, code_sha):
    ref = dict(reference["ref"], code_sha256=code_sha)
    ref_src = ("# ---------------------------------------------------------------- reference numbers from the laptop\n"
               "# Written by build_kaggle_task07.py from the project's result files. Do not edit.\n"
               "REF = json.loads(r'''" + json.dumps(ref, indent=0) + "''')\n"
               "# WiFo's squared error per test sample (501-1000) and step, clean target, Task 02 run:\n"
               "# float64, zlib-compressed, base64.\n"
               "WIFO_ERR_B64 = {\n"
               + "".join(f'    "{d}": "{b}",\n' for d, b in reference["wifo_err_b64"].items()) + "}\n"
               "print('reference numbers:', len(REF['datasets']), 'test sets; Chronos-2 revision', REF['chronos_rev'])")
    cells, problems, n_code = [], [], 0
    for kind, buf in split_cells(open(CELLS, encoding="utf-8").read()):
        while buf and not buf[-1].strip():
            buf.pop()
        if kind == "markdown":
            src = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in buf)
            cells.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
            continue
        src = ref_src if kind == "ref" else "\n".join(buf)
        n_code += 1
        problems += old_python_problems(src, f"notebook code cell {n_code}")
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                          source=src.splitlines(keepends=True)))
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python"),
                            kaggle=dict(accelerator="nvidiaTeslaT4", dataSources=[], isInternetEnabled=True,
                                        isGpuEnabled=True, language="python", sourceType="notebook")))
    for k, c in enumerate(cells):
        c["id"] = f"task07-{k:02d}"
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    return n_code, len(cells), problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    os.makedirs(KAGGLE, exist_ok=True)
    if args.refresh or not os.path.exists(REF_JSON):
        reference = build_reference()
        with open(REF_JSON, "w", encoding="utf-8") as f:
            json.dump(reference, f)
        print("wrote", REF_JSON)
    else:
        reference = json.load(open(REF_JSON, encoding="utf-8"))
        print("reference numbers read from", REF_JSON)
    code_sha = build_zip()
    problems = []
    for name in CODE_FILES:
        problems += old_python_problems(open(os.path.join(ROOT, name), encoding="utf-8").read(), name)
    n_code, n_cells, nb_problems = build_notebook(reference, code_sha)
    problems += nb_problems
    with zipfile.ZipFile(CODE_ZIP) as z:
        names = z.namelist()
    print(f"\n{CODE_ZIP}: {os.path.getsize(CODE_ZIP)} bytes, sha256 {sha256_file(CODE_ZIP)}")
    for n in names:
        print(f"    {n}  sha256 {code_sha[n][:16]}...")
    print(f"{NOTEBOOK}: {os.path.getsize(NOTEBOOK)} bytes, {n_cells} cells ({n_code} code), "
          f"sha256 {sha256_file(NOTEBOOK)}")
    r = reference["ref"]
    print(f"\nembedded: data {r['data_repo']} @ {r['data_rev']}; Chronos-2 {r['chronos_repo']} @ {r['chronos_rev']}")
    print(f"{'set':<4} {'bytes':>11} {'MB (csv)':>9} {'sha256':<18} {'mean square':<22} {'p':>2} {'first noisy sample: sha256':<27} {'sum':>22} {'sum of squares':>22}")
    for d in ORDER:
        e = r["datasets"][d]
        print(f"{d:<4} {e['bytes']:>11} {e['file_size_mb_csv']:>9} {e['sha256'][:16]:<18} {e['mean_square']:<22} "
              f"{e['selected_p']:>2} {e['noisy16'][0]['sha256'][:16]:<27} {e['noisy16'][0]['sum']!r:>22} "
              f"{e['noisy16'][0]['sumsq']!r:>22}")
    for n, v in r["chronos_files"].items():
        print(f"Chronos-2 {n}: {v['bytes']} bytes, sha256 {v['sha256'][:16]}...")
    print("\nPython 3.10/3.11 check of the zip's code and the notebook cells:",
          "no problem found" if not problems else f"{len(problems)} PROBLEMS")
    for p in problems:
        print("   ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

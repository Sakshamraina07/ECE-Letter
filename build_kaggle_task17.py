"""Task 17: build the Kaggle add-on package for the noise-aware AR and multi-user rate notebook. No model is run here.

    python build_kaggle_task17.py

Inputs (read only): kaggle/task17_cells.py + task17_cells_units.py + task17_cells_tail.py (the notebook), task17_ref_cell.py,
kaggle/task15b_reference.json.gz (the pins and hashes of WiFo-2 and WiFo, copied as they are; the laptop's per-sample values and the Task 11 set
levels of that file are dropped: gate G4 is not part of Task 17), the code files of Tasks 07 to 15b (their sha256 must equal the ones in the Task 15b
reference: no Task 15b file has changed), task17_core.py, results/kaggle_task15_cells.csv and results/kaggle_task15_link.csv (the Task 15b values
that gates G10 and G11 compare with), kaggle/task17_timing.json (laptop timing of the new code against Task 15b's, if present, for the estimates).
No network access.

Outputs in kaggle/: task17_kaggle.ipynb, task17_reference.json.gz, wireless_tsfm_code_task17.zip (the add-on: task17_core.py and the reference file;
the Task 15b folder that is already in the dataset provides the rest).
"""
import csv
import gzip
import hashlib
import json
import os
import sys
import zipfile

import build_kaggle_task07 as b7

ROOT, KAGGLE, RES = b7.ROOT, b7.KAGGLE, b7.RES
CELLS = [os.path.join(KAGGLE, f) for f in ("task17_cells.py", "task17_cells_units.py", "task17_cells_tail.py")]
REF_CELL = os.path.join(KAGGLE, "task17_ref_cell.py")
NOTEBOOK = os.path.join(KAGGLE, "task17_kaggle.ipynb")
REF_GZ = os.path.join(KAGGLE, "task17_reference.json.gz")
CODE_ZIP = os.path.join(KAGGLE, "wireless_tsfm_code_task17.zip")
REF15B = os.path.join(KAGGLE, "task15b_reference.json.gz")
CELLS15 = os.path.join(RES, "kaggle_task15_cells.csv")
LINK15 = os.path.join(RES, "kaggle_task15_link.csv")
TIMING = os.path.join(KAGGLE, "task17_timing.json")
CODE15B = ["switching.py", "finetune_pilot.py", "wifo_eval.py", "baselines_wifo.py", "fair_wifo.py", "task15b_core.py", "task15b_bf16_force.py"]
CODE17 = ["task17_core.py"]
G10_METHODS = ["hold", "ar_sel", "model", "blend_fit", "blend_w16"]
G11_METHODS = ["hold", "ar_sel", "model", "blend_fit"]
W2_SETS = ["RM_070703", "RM_070704", "D17", "SionnaRT15", "D18", "D19", "O1drone"]
# What the Task 15b FULL run measured on the Kaggle T4 (seconds, summed over the units of each kind; read from the unit files of kaggle/task15b_outputs.zip:
# meta seconds_total, model_seconds, classical_seconds of 28 U1, 14 U1c and 18 U3 cells). seconds_total contains reading the data (U3: the download of the .mat file).
T15B = {"U1": dict(n=60000, cells=28, total=463.0, model=146.0, classical=136.0), "U1c": dict(n=30000, cells=14, total=206.0, model=69.0, classical=69.0),
        "U3": dict(n=18000, cells=18, total=366.0, model=62.0, classical=59.0)}
T15B_SETUP_S = 85.0                                          # start of the run to the first saved unit (installs, checkpoint, first set), Task 15b log


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def task15b_values():
    """Per cell of Task 15b (U1, U1c, U3): selected order and (step-1, overall) NMSE in dB of the five G10 methods; per cell the rate loss at 10 dB
    (mean over samples and steps, step 1) of the four G11 methods (U1 and U3 cells only: Task 15b computed no link metrics for U1c)."""
    cells, link = {}, {}
    for r in read_csv(CELLS15):
        u = r["unit"]
        if not (u.startswith("u1_") or u.startswith("u1c_") or u.startswith("u3_")) or r["method"] not in G10_METHODS:
            continue
        c = cells.setdefault(u, dict(selected_p=int(r["selected_p"]), methods={}))
        assert c["selected_p"] == int(r["selected_p"])
        c["methods"][r["method"]] = [float(r["step1_db"]), float(r["overall_db"])]
    for r in read_csv(LINK15):
        u = r["unit"]
        if not (u.startswith("u1_") or u.startswith("u1c_") or u.startswith("u3_")) or r["method"] not in G11_METHODS:
            continue
        link.setdefault(u, {})[r["method"]] = dict(rate_loss_g10=float(r["rate_loss_g10"]), rate_loss_step1_g10=float(r["rate_loss_step1_g10"]))
    assert len(cells) == 60 and len(link) == 46, (len(cells), len(link))             # Task 15b computed no link metrics for U1c (14 cells)
    assert all(set(c["methods"]) == set(G10_METHODS) for c in cells.values())
    assert all(set(v) == set(G11_METHODS) for v in link.values())
    names = {f"u1_{d}_s{s}_r{r}" for d in W2_SETS for s in (20, 10) for r in (50, 25)} | {f"u1c_{d}_s20_r{r}" for d in W2_SETS for r in (50, 25)} \
        | {f"u3_D{k}" for k in range(1, 19)}
    assert set(cells) == names and set(link) == {n for n in names if not n.startswith("u1c_")}, "the Task 15b cells are not the 60 cells of Task 17"
    return cells, link


def timing():
    if os.path.exists(TIMING):
        return json.load(open(TIMING))
    return dict(measured=False, extra_nonmu_ms_per_sample=6.0, multi_user_ms_per_test_sample=3.0, statistics_s_per_cell=3.0)


def estimates():
    """GPU hours per unit: what Task 15b measured on the T4, with the classical part multiplied by the factor measured on the laptop (new code against
    Task 15b's run_cell on the same data), plus the multi-user rate per test sample and the bootstrap per cell. Wall-clock hours of the session."""
    t = timing()
    out = []
    what = {"U1": "28 cells (7 WiFo-2 sets x SNR 20, 10 dB x ratio 50, 25%), 60,000 samples", "U1c": "WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples",
            "U3": "WiFo on its 18 sets, 18,000 samples"}
    for u, m in T15B.items():
        ex_ms = t.get("u3_extra_nonmu_ms_per_sample", t["extra_nonmu_ms_per_sample"]) if u == "U3" else t["extra_nonmu_ms_per_sample"]       # U3: measured on the shapes of its 18 sets
        mu_ms = t.get("u3_multi_user_ms_per_test_sample", t["multi_user_ms_per_test_sample"]) if u == "U3" else t["multi_user_ms_per_test_sample"]
        mu = m["n"] / 2 * mu_ms / 1000.0
        stats = m["cells"] * t["statistics_s_per_cell"]
        extra = m["n"] * ex_ms / 1000.0
        base = m["total"] + extra + mu + stats
        out.append(dict(unit=u, what=what[u], hours=base / 3600.0, low=0.75 * base / 3600.0, high=2.5 * base / 3600.0,
                        basis=f"Task 15b measured {m['total']:.0f} s on the T4; + noise-aware AR, its statistics and scoring {extra:.0f} s, multi-user rate {mu:.0f} s, "
                              f"bootstrap {stats:.0f} s ({'laptop timing scaled to the Kaggle CPU' if t.get('measured') else 'DEFAULT, not measured'})"))
    out.append(dict(unit="setup", what="installs, checkpoint, pre-flight, model loading (the data downloads are inside the units)", hours=T15B_SETUP_S / 3600.0 * 1.5,
                    low=T15B_SETUP_S / 3600.0, high=0.40, basis=f"Task 15b: {T15B_SETUP_S:.0f} s to the first saved unit; range up to the 0.40 h of Task 11c"))
    out.append(dict(unit="tables", what="tables, zip", hours=0.01, low=0.005, high=0.05, basis="Task 15b log"))
    return out


def tiny_estimate():
    parts = [("installs (most are already on the image)", 1.5, 0.5, 4.0, "Task 11c experience"),
             ("downloads: checkpoint 66 MB, 2 WiFo-2 files 197 MB, 2 WiFo files 222 MB, code", 2.0, 1.0, 5.0, "485 MB at 2-10 MB/s"),
             ("pre-flight (one range request per file of the plan)", 0.3, 0.1, 1.0, "26 requests"),
             ("U1, U1c: 2 sets x 12 cells of 64 samples, G8 bf16 test, model loading", 3.0, 1.5, 8.0, "Task 15b TINY experience, plus the noise-aware AR and the replay of Task 15b"),
             ("U3: 2 WiFo sets of 64 samples", 0.5, 0.2, 1.5, "WiFo-Base loading"),
             ("statistics, tables, zip", 0.3, 0.1, 1.0, "")]
    return dict(old_sets=["RM_070703", "D17"], new_sets=["D3", "D5"],
                estimate=[dict(part=p, likely=a, low=b, high=c, basis=d) for p, a, b, c, d in parts])


def build_reference():
    base = json.loads(gzip.decompress(open(REF15B, "rb").read()).decode("utf-8"))
    code = {}
    for n in CODE15B:
        now = sha256_file(os.path.join(ROOT, n))
        assert base["code_sha256"][n] == now, f"{n} differs from the file of Task 15b: Task 15b files must not change"
        code[n] = now
    for n in CODE17:
        code[n] = sha256_file(os.path.join(ROOT, n))
    w1 = {k: v for k, v in base["wifo1"].items() if k not in ("laptop", "task11_setlevel")}
    cells, link = task15b_values()
    return dict(version="task17", code_sha256=code, noise=base["noise"], wifo1=w1, wifo2=base["wifo2"], estimates=estimates(), tiny=tiny_estimate(),
                task15b=dict(cells=cells, link=link, source="results/kaggle_task15_cells.csv and kaggle_task15_link.csv (Task 15b FULL run)"))


def write_package(ref):
    payload = json.dumps(ref, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(payload, 9, mtime=0)
    open(REF_GZ, "wb").write(gz)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, data):
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 17, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, data)
        for name in CODE17:
            put(name, open(os.path.join(ROOT, name), "rb").read())
        put("task17_reference.json.gz", gz)
    return hashlib.sha256(gz).hexdigest(), hashlib.sha256(payload).hexdigest()


def build_notebook(ref_sha, json_sha):
    text = "\n".join(open(p, encoding="utf-8").read().rstrip("\n") + "\n" for p in CELLS)
    ref_src = (open(REF_CELL, encoding="utf-8").read().replace("__REF_SHA256__", ref_sha).replace("__REF_JSON_SHA256__", json_sha).rstrip())
    cells, problems, n_code = [], [], 0
    for kind, buf in b7.split_cells(text):
        while buf and not buf[-1].strip():
            buf.pop()
        if kind == "markdown":
            src = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in buf)
            cells.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
            continue
        src = ref_src if kind == "ref" else "\n".join(buf)
        n_code += 1
        problems += b7.old_python_problems(src, f"notebook code cell {n_code}")
        try:
            compile(src, f"notebook code cell {n_code}", "exec")             # a syntax error must stop the build, not the Kaggle run
        except SyntaxError as e:
            problems.append(f"notebook code cell {n_code}: SyntaxError line {e.lineno}: {e.msg}")
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True)))
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"),
                            kaggle=dict(accelerator="nvidiaTeslaT4", dataSources=[], isInternetEnabled=True, isGpuEnabled=True, language="python",
                                        sourceType="notebook")))
    for k, c in enumerate(cells):
        c["id"] = f"task17-{k:02d}"
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    return n_code, len(cells), problems


def main():
    ref = build_reference()
    ref_sha, json_sha = write_package(ref)
    n_code, n_cells, problems = build_notebook(ref_sha, json_sha)
    src_bytes = sum(len("".join(c["source"]).encode("utf-8")) for c in json.load(open(NOTEBOOK, encoding="utf-8"))["cells"])
    print(f"{NOTEBOOK}: {os.path.getsize(NOTEBOOK)} bytes, {n_cells} cells ({n_code} code), sha256 {sha256_file(NOTEBOOK)}")
    print(f"notebook cell sources together: {src_bytes} bytes (Kaggle limit 1,000,000)")
    print(f"{REF_GZ}: {os.path.getsize(REF_GZ)} bytes, sha256 {ref_sha}; decompressed sha256 {json_sha}")
    print(f"{CODE_ZIP}: {os.path.getsize(CODE_ZIP)} bytes, sha256 {sha256_file(CODE_ZIP)}")
    with zipfile.ZipFile(CODE_ZIP) as z:
        for i in z.infolist():
            print(f"    {i.filename} ({i.file_size} bytes)")
    print("code files whose sha256 the notebook checks (all but task17_core.py are found in the Task 15b folder of the dataset):")
    for n, h in ref["code_sha256"].items():
        print(f"    {n}  {h}")
    print(f"Task 15b values packed: {len(ref['task15b']['cells'])} cells (G10), {len(ref['task15b']['link'])} cells (G11)")
    print("GPU-hour estimates (likely, low-high):")
    for e in ref["estimates"]:
        print(f"    {e['unit']:<7} {e['hours']:5.2f}  {e['low']:5.2f}-{e['high']:5.2f}  {e['what']}  [{e['basis']}]")
    print(f"    total   {sum(e['hours'] for e in ref['estimates']):5.2f}  {sum(e['low'] for e in ref['estimates']):5.2f}-{sum(e['high'] for e in ref['estimates']):5.2f}")
    print("Python 3.10/3.11 check of the notebook cells:", "no problem found" if not problems else f"{len(problems)} PROBLEMS")
    for p in problems:
        print("   ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

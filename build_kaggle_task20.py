"""Task 20: build the Kaggle add-on package for the stabilised noise-aware AR notebook. No model is run here.

    python build_kaggle_task20.py

Inputs (read only): kaggle/task20_cells.py + task20_cells_units.py + task20_cells_tail.py (the notebook), task20_ref_cell.py, kaggle/task15b_reference.json.gz (the pins and
hashes of WiFo-2 and WiFo, copied as they are), the code files of Tasks 07 to 15b (their sha256 must equal the ones in the Task 15b reference), task17_core.py and task20_core.py,
results/kaggle_task15_cells.csv and results/kaggle_task15_link.csv (the Task 15b values of gates G10 and G11), results/kaggle_task17_cells.csv and results/kaggle_task17_rate.csv
(the imported Task 17 values of gate G13), results/kaggle_task17_timing.csv (what Task 17 measured on the Kaggle T4), kaggle/task20_timing.json (laptop timing of the new code
against Task 17's, for the estimates). No network access. No Task 15b or Task 17 file is changed.

Outputs in kaggle/: task20_kaggle.ipynb, task20_reference.json.gz, wireless_tsfm_code_task20.zip (the add-on: task20_core.py, task17_core.py and the reference file; the
Task 15b folder that is already in the dataset provides the rest).
"""
import csv
import gzip
import hashlib
import json
import os
import sys
import zipfile

import build_kaggle_task07 as b7
import build_kaggle_task17 as b17

ROOT, KAGGLE, RES = b7.ROOT, b7.KAGGLE, b7.RES
CELLS = [os.path.join(KAGGLE, f) for f in ("task20_cells.py", "task20_cells_units.py", "task20_cells_tail.py")]
REF_CELL = os.path.join(KAGGLE, "task20_ref_cell.py")
NOTEBOOK = os.path.join(KAGGLE, "task20_kaggle.ipynb")
REF_GZ = os.path.join(KAGGLE, "task20_reference.json.gz")
CODE_ZIP = os.path.join(KAGGLE, "wireless_tsfm_code_task20.zip")
REF15B = b17.REF15B
CELLS17 = os.path.join(RES, "kaggle_task17_cells.csv")
RATE17 = os.path.join(RES, "kaggle_task17_rate.csv")
TIMING17 = os.path.join(RES, "kaggle_task17_timing.csv")
TIMING = os.path.join(KAGGLE, "task20_timing.json")
CODE15B = b17.CODE15B
CODE_ADDON = ["task17_core.py", "task20_core.py"]
W2_SETS = b17.W2_SETS
sha256_file = b17.sha256_file
read_csv = b17.read_csv
# What the Task 17 FULL run measured on the Kaggle T4 (kaggle_task17_status.json of kaggle/task17_outputs.zip, read when this was written)
T17_HOURS_USED = 1.1113289325767093
T17_STATISTICS_S = 24.284644842147827


def task17_values():
    """Per cell of Task 17 (60 cells): step-1 and overall NMSE in dB of the 16 methods (csv, 4 decimals) and the choices; per cell, user count and gamma: rate loss of the 8 methods
    (step 1, horizon average; csv, 6 decimals) and the rate with perfect CSI (the same for every method)."""
    import task17_core as t17
    cells, rate = {}, {}
    for r in read_csv(CELLS17):
        u = r["unit"]
        if r["method"] not in t17.NMSE_METHODS:
            raise SystemExit(f"STOP: method {r['method']} of {CELLS17} is not a Task 17 method")
        c = cells.setdefault(u, dict(methods={}, choice=dict(selected_p_ar_sel=int(r["selected_p_ar_sel"]), selected_p_ar_dd=int(r["selected_p_ar_dd"]),
                                                              selected_q_ar_dd=round(float(r["selected_q_ar_dd"]), 2), selected_p_ar_ddk=int(r["selected_p_ar_ddk"]),
                                                              ar_auto_choice=r["ar_auto_choice"])))
        assert c["choice"]["selected_p_ar_sel"] == int(r["selected_p_ar_sel"]) and c["choice"]["ar_auto_choice"] == r["ar_auto_choice"]
        c["methods"][r["method"]] = [float(r["step1_db"]), float(r["overall_db"])]
    assert len(cells) == 60 and all(set(c["methods"]) == set(t17.NMSE_METHODS) for c in cells.values()), "the Task 17 csv does not hold 16 methods in 60 cells"
    n_perfect = 0
    for r in read_csv(RATE17):
        u = r["unit"]
        d = rate.setdefault(u, {})
        key = "%d|%d|%s" % (int(r["users"]), int(r["gamma_db"]), r["method"])
        assert r["method"] in t17.MU_METHODS and key not in d
        d[key] = [float(r["rate_loss_step1"]), float(r["rate_loss_horizon_average"])]
        pkey = "%d|%d|perfect" % (int(r["users"]), int(r["gamma_db"]))
        pv = [float(r["rate_perfect_step1"]), float(r["rate_perfect_horizon_average"])]
        if pkey in d:
            assert d[pkey] == pv, (u, pkey)
        else:
            d[pkey] = pv
            n_perfect += 1
    assert set(rate) == set(cells), "the Task 17 rate csv and cell csv hold different cells"
    for u, d in rate.items():
        n_methods = sum(1 for k in d if not k.endswith("|perfect"))
        n_p = sum(1 for k in d if k.endswith("|perfect"))
        assert n_methods == n_p * len(t17.MU_METHODS), (u, n_methods, n_p)
    return {u: dict(methods=cells[u]["methods"], choice=cells[u]["choice"], rate=rate[u]) for u in sorted(cells)}


def t17_kaggle_seconds():
    """Seconds that the Task 17 FULL run measured on the Kaggle T4, per kind of unit (sum over the units of results/kaggle_task17_timing.csv)."""
    fam = {"U1": dict(n=0, cells=0), "U1c": dict(n=0, cells=0), "U3": dict(n=0, cells=0)}
    for r in read_csv(TIMING17):
        k = "U1c" if r["unit"].startswith("u1c_") else ("U1" if r["unit"].startswith("u1_") else "U3")
        f = fam[k]
        f["cells"] += 1
        f["n"] += int(r["n"])
        for c in ("model_s", "classical_s", "noise_aware_s", "multi_user_s", "total_s"):
            f[c] = f.get(c, 0.0) + float(r[c])
    assert [fam[k]["cells"] for k in ("U1", "U1c", "U3")] == [28, 14, 18]
    return fam


def timing():
    if os.path.exists(TIMING):
        return json.load(open(TIMING))
    return None


def estimates():
    """GPU hours per unit kind (wall-clock hours of the session). Base: what Task 17 measured on the Kaggle T4 (the same 60 cells, the same code for every Task 17 method).
    Extra: the laptop difference between run_cell20 and run_cell17 per sample (the stabilised AR with its root steps, the three extra multi-user methods), taken to
    Kaggle speed with the ratio of Kaggle to laptop seconds that Task 17 shows for the noise-aware part (non-multi-user extra) and for the multi-user part."""
    k = t17_kaggle_seconds()
    t = timing()
    out = []
    what = {"U1": "28 cells (7 WiFo-2 sets x SNR 20, 10 dB x ratio 50, 25%), 60,000 samples", "U1c": "WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples",
            "U3": "WiFo on its 18 sets, 18,000 samples"}
    boot_ratio = 1.5
    if t is not None:
        boot_ratio = t["bootstrap_s_per_cell_task20"] / t["bootstrap_s_per_cell_task17"]
    for u in ("U1", "U1c", "U3"):
        f = k[u]
        if t is not None:
            lap = t["families"][u]["laptop_s_per_sample"]
            speed_na = lap["noise_aware17"] / (f["noise_aware_s"] / f["n"])                  # laptop seconds per Kaggle second, noise-aware part of Task 17
            speed_mu = lap["multi_user17"] / (f["multi_user_s"] / f["n"])
            extra_nonmu = (lap["run_cell20"] - lap["multi_user20"] - (lap["run_cell17"] - lap["multi_user17"])) * f["n"] / speed_na
            extra_mu = (lap["multi_user20"] - lap["multi_user17"]) * f["n"] / speed_mu
            basis = (f"Task 17 measured {f['total_s']:.0f} s on the T4; + stabilised AR and the other new work {extra_nonmu:.0f} s (laptop difference run_cell20 - run_cell17 without the multi-user "
                     f"part, divided by laptop / Kaggle = {speed_na:.2f} of the noise-aware part of Task 17), + three more multi-user methods {extra_mu:.0f} s (divided by {speed_mu:.2f}), "
                     f"+ bootstrap of the new pairs {f['cells'] * T17_STATISTICS_S / 60 * (boot_ratio - 1):.0f} s")
        else:
            extra_nonmu, extra_mu = 0.5 * f["noise_aware_s"], 0.375 * f["multi_user_s"]
            basis = "DEFAULT, not measured: half of the noise-aware part and three eighths of the multi-user part of Task 17 added"
        stats_extra = f["cells"] * T17_STATISTICS_S / 60.0 * (boot_ratio - 1.0)
        extra = extra_nonmu + extra_mu + stats_extra
        base = f["total_s"] + extra
        out.append(dict(unit=u, what=what[u], hours=base / 3600.0, low=(f["total_s"] + 0.5 * extra) / 3600.0, high=(f["total_s"] + 2.5 * extra) / 3600.0, basis=basis,
                        task17_seconds=f["total_s"], extra_seconds=extra))
    unit_sum = sum(v["total_s"] for v in k.values())
    setup = T17_HOURS_USED * 3600.0 - unit_sum - T17_STATISTICS_S
    out.append(dict(unit="setup", what="installs, checkpoint, pre-flight, model loading, tables, zip", hours=setup / 3600.0, low=0.8 * setup / 3600.0, high=1.6 * setup / 3600.0,
                    basis=f"Task 17: hours_used {T17_HOURS_USED:.3f} h = {T17_HOURS_USED * 3600:.0f} s minus {unit_sum:.0f} s of units minus {T17_STATISTICS_S:.0f} s of statistics"))
    out.append(dict(unit="tables", what="statistics (bootstrap of every cell) and tables", hours=T17_STATISTICS_S * boot_ratio / 3600.0, low=T17_STATISTICS_S / 3600.0,
                    high=T17_STATISTICS_S * 3.0 / 3600.0, basis=f"Task 17: {T17_STATISTICS_S:.0f} s for 60 cells; times the laptop ratio {boot_ratio:.2f} of the new bootstrap to the old"))
    return out


def tiny_estimate():
    parts = [("installs (most are already on the image)", 1.5, 0.5, 4.0, "Task 17 experience"),
             ("downloads: checkpoint 66 MB, 2 WiFo-2 files 197 MB, 2 WiFo files 222 MB, code", 2.0, 1.0, 5.0, "485 MB at 2-10 MB/s"),
             ("pre-flight (one range request per file of the plan)", 0.3, 0.1, 1.0, "26 requests"),
             ("U1, U1c: 2 sets x 12 cells of 64 samples, G8 bf16 test, model loading", 3.5, 1.5, 9.0, "Task 17 TINY experience, plus the stabilised AR and the replay of Task 17"),
             ("U3: 2 WiFo sets of 64 samples", 0.5, 0.2, 1.5, "WiFo-Base loading"),
             ("statistics, tables, zip", 0.3, 0.1, 1.0, "")]
    return dict(old_sets=["RM_070703", "D17"], new_sets=["D3", "D5"], estimate=[dict(part=p, likely=a, low=b, high=c, basis=d) for p, a, b, c, d in parts])


def build_reference():
    base = json.loads(gzip.decompress(open(REF15B, "rb").read()).decode("utf-8"))
    code = {}
    for n in CODE15B:
        now = sha256_file(os.path.join(ROOT, n))
        assert base["code_sha256"][n] == now, f"{n} differs from the file of Task 15b: Task 15b files must not change"
        code[n] = now
    ref17 = json.loads(gzip.decompress(open(os.path.join(KAGGLE, "task17_reference.json.gz"), "rb").read()).decode("utf-8"))
    assert ref17["code_sha256"]["task17_core.py"] == sha256_file(os.path.join(ROOT, "task17_core.py")), "task17_core.py differs from the file that the Task 17 run used"
    for n in CODE_ADDON:
        code[n] = sha256_file(os.path.join(ROOT, n))
    w1 = {k: v for k, v in base["wifo1"].items() if k not in ("laptop", "task11_setlevel")}
    cells, link = b17.task15b_values()
    return dict(version="task20", code_sha256=code, noise=base["noise"], wifo1=w1, wifo2=base["wifo2"], estimates=estimates(), tiny=tiny_estimate(),
                task15b=dict(cells=cells, link=link, source="results/kaggle_task15_cells.csv and kaggle_task15_link.csv (Task 15b FULL run)"),
                task17=dict(cells=task17_values(), source="results/kaggle_task17_cells.csv and kaggle_task17_rate.csv (Task 17 FULL run, imported in Task 18)"))


def write_package(ref):
    payload = json.dumps(ref, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(payload, 9, mtime=0)
    open(REF_GZ, "wb").write(gz)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, data):
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 18, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, data)
        for name in CODE_ADDON:
            put(name, open(os.path.join(ROOT, name), "rb").read())
        put("task20_reference.json.gz", gz)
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
    if cells[-1]["cell_type"] != "code" or "FULL RUN OK" not in "".join(cells[-1]["source"]) or "TINY RUN OK" not in "".join(cells[-1]["source"]):
        problems.append("the last cell of the notebook is not the cell that prints the verdict")
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"),
                            kaggle=dict(accelerator="nvidiaTeslaT4", dataSources=[], isInternetEnabled=True, isGpuEnabled=True, language="python",
                                        sourceType="notebook")))
    for k, c in enumerate(cells):
        c["id"] = f"task20-{k:02d}"
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    return n_code, len(cells), problems


def main():
    ref = build_reference()
    ref_sha, json_sha = write_package(ref)
    n_code, n_cells, problems = build_notebook(ref_sha, json_sha)
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))["cells"]
    src_bytes = sum(len("".join(c["source"]).encode("utf-8")) for c in nb)
    print(f"{NOTEBOOK}: {os.path.getsize(NOTEBOOK)} bytes, {n_cells} cells ({n_code} code), sha256 {sha256_file(NOTEBOOK)}")
    print(f"cell types in order: " + " ".join("M" if c["cell_type"] == "markdown" else "C" for c in nb) + "  (the last cell is code: " + str(nb[-1]["cell_type"] == "code") + ")")
    print(f"notebook cell sources together: {src_bytes} bytes (Kaggle limit 1,000,000)")
    print(f"{REF_GZ}: {os.path.getsize(REF_GZ)} bytes, sha256 {ref_sha}; decompressed sha256 {json_sha}")
    print(f"{CODE_ZIP}: {os.path.getsize(CODE_ZIP)} bytes, sha256 {sha256_file(CODE_ZIP)}")
    with zipfile.ZipFile(CODE_ZIP) as z:
        for i in z.infolist():
            print(f"    {i.filename} ({i.file_size} bytes)")
    print("code files whose sha256 the notebook checks (all but task17_core.py and task20_core.py are found in the Task 15b folder of the dataset):")
    for n, h in ref["code_sha256"].items():
        print(f"    {n}  {h}")
    print(f"Task 15b values packed: {len(ref['task15b']['cells'])} cells (G10), {len(ref['task15b']['link'])} cells (G11)")
    n_rate = sum(len(c["rate"]) for c in ref["task17"]["cells"].values())
    print(f"Task 17 values packed: {len(ref['task17']['cells'])} cells (G13), {sum(len(c['methods']) for c in ref['task17']['cells'].values())} NMSE entries, {n_rate} rate entries")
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

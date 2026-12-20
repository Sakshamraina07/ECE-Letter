"""Task 25, revision 25b: build the Kaggle add-on package for the control-run notebook (hold blends, a gain on the model, longer AR orders, vector Prony, selection without clean data,
PAD, SGCS, on top of Task 20). No model is run here.

    python build_kaggle_task25.py

Inputs (read only): kaggle/task25_cells.py + task25_cells_units.py + task25_cells_tail.py (the notebook), task25_ref_cell.py, kaggle/task20_reference.json.gz (the pins and hashes
of WiFo-2 and WiFo, the Task 15b and Task 17 values, copied as they are), the code files of Tasks 07 to 15b (their sha256 must equal the ones in the Task 20 reference),
task17_core.py, task20_core.py and task25_core.py, results/kaggle_task20_cells.csv and results/kaggle_task20_rate.csv (the imported Task 20 values of gate G14),
results/kaggle_task20_timing.csv (what Task 20 measured on the Kaggle T4), kaggle/task20_timing.json and kaggle/task25_timing.json (laptop timing, for the estimates), kaggle/task20_outputs.zip
(the size of the Task 20 outputs). No network access. No earlier file is changed.

Outputs in kaggle/: task25_kaggle.ipynb, task25_reference.json.gz, wireless_tsfm_code_task25.zip (the add-on: task17_core.py, task20_core.py, task25_core.py and the reference file;
the Task 15b folder that is already in the dataset provides the rest).
"""
import gzip
import hashlib
import io
import json
import os
import sys
import zipfile

import build_kaggle_task07 as b7
import build_kaggle_task17 as b17

ROOT, KAGGLE, RES = b7.ROOT, b7.KAGGLE, b7.RES
CELLS = [os.path.join(KAGGLE, f) for f in ("task25_cells.py", "task25_cells_units.py", "task25_cells_tail.py")]
REF_CELL = os.path.join(KAGGLE, "task25_ref_cell.py")
NOTEBOOK = os.path.join(KAGGLE, "task25_kaggle.ipynb")
REF_GZ = os.path.join(KAGGLE, "task25_reference.json.gz")
CODE_ZIP = os.path.join(KAGGLE, "wireless_tsfm_code_task25.zip")
REF20_GZ = os.path.join(KAGGLE, "task20_reference.json.gz")
CELLS20 = os.path.join(RES, "kaggle_task20_cells.csv")
RATE20 = os.path.join(RES, "kaggle_task20_rate.csv")
TIMING20 = os.path.join(RES, "kaggle_task20_timing.csv")
OUT20 = os.path.join(KAGGLE, "task20_outputs.zip")
T20_LAPTOP = os.path.join(KAGGLE, "task20_timing.json")
T25_LAPTOP = os.path.join(KAGGLE, "task25_timing.json")
CODE_ADDON = ["task17_core.py", "task20_core.py", "task25_core.py"]
W2_SETS = b17.W2_SETS
sha256_file = b17.sha256_file
read_csv = b17.read_csv
# What the Task 20 FULL run measured on the Kaggle T4 (kaggle_task20_status.json of kaggle/task20_outputs.zip, read when this was written)
T20_HOURS_USED = 1.6189503194226158
T20_STATISTICS_S = 29.883766412734985
# Size of the tables and logs of the FULL zip per cell (bytes, deflated): measured on the CSV and text files of the TINY dry run of this revision (299,421 bytes for the 16 cells =
# 18,714 per cell), times 1.25 as a margin (the row counts of the tables do not depend on the number of samples).
TABLES_BYTES_PER_CELL_25B = 23400


def task20_values():
    """Per cell of Task 20 (60 cells): step-1 and overall NMSE in dB of the 21 methods (csv, 4 decimals) and the choices; per cell, user count and gamma: rate loss of the 11 methods
    (step 1, horizon average; csv, 6 decimals) and the rate with perfect CSI (the same for every method)."""
    import task20_core as t20
    cells, rate = {}, {}
    for r in read_csv(CELLS20):
        u = r["unit"]
        if r["method"] not in t20.NMSE_METHODS20:
            raise SystemExit(f"STOP: method {r['method']} of {CELLS20} is not a Task 20 method")
        c = cells.setdefault(u, dict(methods={}, choice=dict(selected_p_ar_sel=int(r["selected_p_ar_sel"]), selected_p_ar_dd=int(r["selected_p_ar_dd"]),
                                                              selected_q_ar_dd=round(float(r["selected_q_ar_dd"]), 2), selected_p_ar_ddk=int(r["selected_p_ar_ddk"]),
                                                              ar_auto_choice=r["ar_auto_choice"], selected_p_ar_dds=int(r["selected_p_ar_dds"]),
                                                              selected_q_ar_dds=round(float(r["selected_q_ar_dds"]), 2), selected_p_ar_dds_refl=int(r["selected_p_ar_dds_refl"]),
                                                              selected_q_ar_dds_refl=round(float(r["selected_q_ar_dds_refl"]), 2))))
        assert c["choice"]["selected_p_ar_sel"] == int(r["selected_p_ar_sel"]) and c["choice"]["ar_auto_choice"] == r["ar_auto_choice"]
        c["methods"][r["method"]] = [float(r["step1_db"]), float(r["overall_db"])]
    assert len(cells) == 60 and all(set(c["methods"]) == set(t20.NMSE_METHODS20) for c in cells.values()), "the Task 20 csv does not hold 21 methods in 60 cells"
    for r in read_csv(RATE20):
        u = r["unit"]
        d = rate.setdefault(u, {})
        key = "%d|%d|%s" % (int(r["users"]), int(r["gamma_db"]), r["method"])
        assert r["method"] in t20.MU_METHODS20 and key not in d
        d[key] = [float(r["rate_loss_step1"]), float(r["rate_loss_horizon_average"])]
        pkey = "%d|%d|perfect" % (int(r["users"]), int(r["gamma_db"]))
        pv = [float(r["rate_perfect_step1"]), float(r["rate_perfect_horizon_average"])]
        if pkey in d:
            assert d[pkey] == pv, (u, pkey)
        else:
            d[pkey] = pv
    assert set(rate) == set(cells), "the Task 20 rate csv and cell csv hold different cells"
    for u, d in rate.items():
        n_methods = sum(1 for k in d if not k.endswith("|perfect"))
        n_p = sum(1 for k in d if k.endswith("|perfect"))
        assert n_methods == n_p * len(t20.MU_METHODS20), (u, n_methods, n_p)
    return {u: dict(methods=cells[u]["methods"], choice=cells[u]["choice"], rate=rate[u]) for u in sorted(cells)}


def t20_kaggle_seconds():
    """Seconds that the Task 20 FULL run measured on the Kaggle T4, per kind of unit (sum over the units of results/kaggle_task20_timing.csv)."""
    fam = {"U1": dict(n=0, cells=0), "U1c": dict(n=0, cells=0), "U3": dict(n=0, cells=0)}
    for r in read_csv(TIMING20):
        k = "U1c" if r["unit"].startswith("u1c_") else ("U1" if r["unit"].startswith("u1_") else "U3")
        f = fam[k]
        f["cells"] += 1
        f["n"] += int(r["n"])
        for c in ("model_s", "classical_s", "noise_aware_s", "stabilised_s", "multi_user_s", "total_s"):
            f[c] = f.get(c, 0.0) + float(r[c])
    assert [fam[k]["cells"] for k in ("U1", "U1c", "U3")] == [28, 14, 18]
    return fam


def tokens(T, A, K):
    return (T // 4) * (A // 4) * (K // 4)


def estimates():
    """GPU hours per unit kind (wall-clock hours of the session). Base: what Task 20 measured on the Kaggle T4 (the same 60 cells, the same code for every Task 20 method).
    Extra: the second pass of run_cell25 (laptop seconds per sample, measured by task25_timing.py), taken to Kaggle speed with the ratio of laptop to Kaggle seconds that Task 20
    shows for the non-model work (laptop run_cell20 with a free model against (total - model) seconds per sample on the T4). U3b: the non-model work of U3 (same shapes, same
    pipeline) plus the second pass plus WiFo-2 Base on those shapes (the model seconds per sample of U1 scaled by the token count)."""
    k = t20_kaggle_seconds()
    t = json.load(open(T25_LAPTOP))
    t20l = json.load(open(T20_LAPTOP))
    out = []
    what = {"U1": "28 cells (7 WiFo-2 sets x SNR 20, 10 dB x ratio 50, 25%), 60,000 samples", "U1c": "WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples",
            "U3": "WiFo on its 18 sets, 18,000 samples", "U3b": "WiFo-2 Base-Dense on the 18 WiFo sets, 18,000 samples (new cells)"}
    boot_ratio = t["bootstrap_s_per_cell_task25"] / t["bootstrap_s_per_cell_task20"]
    speed, extra = {}, {}
    for u in ("U1", "U1c", "U3"):
        f = k[u]
        kag_nonmodel = (f["total_s"] - f["model_s"]) / f["n"]
        speed[u] = t20l["families"][u]["laptop_s_per_sample"]["run_cell20"] / kag_nonmodel
        extra[u] = t["families"][u]["laptop_s_per_sample"]["second_pass"] * f["n"] / speed[u]
    import task17_timing as tt
    tok_u1 = sum(tokens(16, A, K) * 4 for _, _, A, K in tt.SETS) / (4 * len(tt.SETS))                  # mean token count of the seven WiFo-2 sets
    shapes = tt.u3_shapes()
    tok_u3 = sum(tokens(T, A, K) for _, _, T, A, K in shapes) / len(shapes)
    model_u3b = k["U1"]["model_s"] / k["U1"]["n"] * (tok_u3 / tok_u1) * k["U3"]["n"]
    for u in ("U1", "U1c", "U3"):
        f = k[u]
        e = extra[u] + f["cells"] * T20_STATISTICS_S / 60.0 * (boot_ratio - 1.0)
        basis = (f"Task 20 measured {f['total_s']:.0f} s on the T4; + the second pass {extra[u]:.0f} s (laptop {t['families'][u]['laptop_s_per_sample']['second_pass'] * 1000:.2f} ms per "
                 f"sample x {f['n']} samples / laptop-to-T4 speed ratio {speed[u]:.2f} of the non-model work of Task 20), + bootstrap of the new pairs {e - extra[u]:.0f} s")
        out.append(dict(unit=u, what=what[u], hours=(f["total_s"] + e) / 3600.0, low=(f["total_s"] + 0.5 * e) / 3600.0, high=(f["total_s"] + 2.5 * e) / 3600.0, basis=basis,
                        task20_seconds=f["total_s"], extra_seconds=e))
    f = k["U3"]
    base = f["total_s"] - f["model_s"] + model_u3b
    e = extra["U3"] + f["cells"] * T20_STATISTICS_S / 60.0 * (boot_ratio - 1.0)
    out.append(dict(unit="U3b", what=what["U3b"], hours=(base + e) / 3600.0, low=(0.7 * base + 0.5 * e) / 3600.0, high=(1.6 * base + 2.5 * e) / 3600.0,
                    basis=(f"the non-model work of Task 20's U3 ({f['total_s'] - f['model_s']:.0f} s on the T4, the same shapes and pipeline) + WiFo-2 Base on those shapes {model_u3b:.0f} s (model seconds "
                           f"per sample of U1 x mean tokens {tok_u3:.0f} / {tok_u1:.0f}) + the second pass and the bootstrap {e:.0f} s"),
                    task20_seconds=0.0, extra_seconds=base + e))
    unit_sum = sum(v["total_s"] for v in k.values())
    setup = T20_HOURS_USED * 3600.0 - unit_sum - T20_STATISTICS_S
    out.append(dict(unit="setup", what="installs, checkpoint, pre-flight, model loading, tables, zip", hours=setup / 3600.0, low=0.8 * setup / 3600.0, high=1.6 * setup / 3600.0,
                    basis=f"Task 20: hours_used {T20_HOURS_USED:.3f} h = {T20_HOURS_USED * 3600:.0f} s minus {unit_sum:.0f} s of units minus {T20_STATISTICS_S:.0f} s of statistics"))
    stats = T20_STATISTICS_S * boot_ratio * 78 / 60
    out.append(dict(unit="tables", what="statistics (bootstrap of every cell) and tables", hours=stats / 3600.0, low=T20_STATISTICS_S / 3600.0, high=stats * 3.0 / 3600.0,
                    basis=f"Task 20: {T20_STATISTICS_S:.0f} s for 60 cells; times {boot_ratio:.2f} (laptop ratio of the new bootstrap to the old) and 78 / 60 cells"))
    return out


def zip_size_estimate():
    """Estimated size of task25_outputs.zip (FULL, 78 units): the Task 20 zip as measured (units by family and tables) scaled by the growth of a unit file and of the tables
    that task25_timing.py measured on synthetic cells of the real shapes, plus the new csv files."""
    t = json.load(open(T25_LAPTOP))
    z = zipfile.ZipFile(OUT20)
    fam = {"U1": 0, "U1c": 0, "U3": 0}
    out_bytes = 0
    for i in z.infolist():
        if "/units/" in i.filename:
            nm = i.filename.split("/")[-1]
            fam["U1c" if nm.startswith("u1c_") else ("U1" if nm.startswith("u1_") else "U3")] += i.compress_size
        elif "/out/" in i.filename:
            out_bytes += i.compress_size
    import lzma
    zl = [i for i in z.infolist() if "/units/" in i.filename]
    deflated = sum(len(__import__("zlib").compress(z.read(i.filename), 6)) for i in zl)
    lz = sum(len(lzma.compress(z.read(i.filename), preset=6)) for i in zl)
    lzma_factor = lz / deflated                                                             # LZMA against deflate on the 60 unit files of Task 20
    est = t["zip_bytes_units_estimate"]
    ref = t["zip_bytes_units_task20_same_method"]
    growth = {u: est[u] / ref[u] for u in ("U1", "U1c", "U3")}
    units = {u: fam[u] * growth[u] * lzma_factor for u in fam}
    units["U3b"] = units["U3"]
    meta_extra = 78 * 8000 * lzma_factor                                                    # the G14 lists in the unit meta (zipped), about 8 KB per unit
    if TABLES_BYTES_PER_CELL_25B is None:
        tables = out_bytes * 1.45 * 2.2                                                    # no dry run yet: 67 instead of 29 NMSE pairs, 19 instead of 11 rate methods, 48 instead of 21 methods, 78 instead of 60 cells
    else:
        tables = TABLES_BYTES_PER_CELL_25B * 78
    total = sum(units.values()) + meta_extra + tables
    return dict(task20_total=os.path.getsize(OUT20), units_task20=fam, growth=growth, units=units, tables=tables, meta_extra=meta_extra, total=total, lzma_factor=lzma_factor,
                total_deflate=(sum(units.values()) + meta_extra) / lzma_factor + tables)


def tiny_estimate():
    parts = [("installs (most are already on the image)", 1.5, 0.5, 4.0, "Task 20 experience"),
             ("downloads: checkpoint 66 MB, 2 WiFo-2 files 197 MB, 2 WiFo files 222 MB, code", 2.0, 1.0, 5.0, "485 MB at 2-10 MB/s"),
             ("pre-flight (one range request per file of the plan)", 0.3, 0.1, 1.0, "26 requests"),
             ("U1, U1c: 2 sets x 12 cells of 64 samples, G8 bf16 test, model loading, second pass and replays", 5.6, 2.2, 13.5, "Task 20 TINY estimate (3.5 min) plus the second pass and the replay of Task 20; revision 25b adds about 0.6 min (laptop dry run 283 s against 177 s for the first build, taken at the Kaggle speed ratio 2.2)"),
             ("U3, U3b: 2 WiFo sets of 64 samples with WiFo (first model) and with WiFo-2", 1.4, 0.6, 3.4, "WiFo-Base loading, WiFo-2 on the WiFo shapes"),
             ("statistics, tables, zip", 0.6, 0.15, 1.8, "twice the bootstrap work of the first build (67 NMSE pairs, 34 rate pairs)")]
    return dict(old_sets=["RM_070703", "D17"], new_sets=["D3", "D5"], estimate=[dict(part=p, likely=a, low=b, high=c, basis=d) for p, a, b, c, d in parts])


def build_reference():
    base = json.loads(gzip.decompress(open(REF20_GZ, "rb").read()).decode("utf-8"))
    assert base["version"] == "task20"
    code = {}
    for n, h in base["code_sha256"].items():
        now = sha256_file(os.path.join(ROOT, n))
        assert h == now, f"{n} differs from the file of the Task 20 reference: no earlier file may change"
        code[n] = now
    code["task25_core.py"] = sha256_file(os.path.join(ROOT, "task25_core.py"))
    for n in CODE_ADDON:
        assert n in code, n
    return dict(version="task25", revision="25b", code_sha256=code, noise=base["noise"], wifo1=base["wifo1"], wifo2=base["wifo2"], estimates=estimates(), tiny=tiny_estimate(),
                task15b=base["task15b"], task17=base["task17"],
                task20=dict(cells=task20_values(), source="results/kaggle_task20_cells.csv and kaggle_task20_rate.csv (Task 20 FULL run, imported)"))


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
        put("task25_reference.json.gz", gz)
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
        c["id"] = f"task25-{k:02d}"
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
    print("code files whose sha256 the notebook checks (all but task17_core.py, task20_core.py and task25_core.py are found in the Task 15b folder of the dataset):")
    for n, h in ref["code_sha256"].items():
        print(f"    {n}  {h}")
    n_rate = sum(len(c["rate"]) for c in ref["task20"]["cells"].values())
    print(f"Task 20 values packed: {len(ref['task20']['cells'])} cells (G14), {sum(len(c['methods']) for c in ref['task20']['cells'].values())} NMSE entries, {n_rate} rate entries")
    print("GPU-hour estimates (likely, low-high):")
    for e in ref["estimates"]:
        print(f"    {e['unit']:<7} {e['hours']:5.2f}  {e['low']:5.2f}-{e['high']:5.2f}  {e['what']}  [{e['basis']}]")
    print(f"    total   {sum(e['hours'] for e in ref['estimates']):5.2f}  {sum(e['low'] for e in ref['estimates']):5.2f}-{sum(e['high'] for e in ref['estimates']):5.2f}")
    z = zip_size_estimate()
    print(f"estimated size of task25_outputs.zip (FULL, 78 units): units {sum(z['units'].values()) / 1e6:.2f} MB (U1 {z['units']['U1'] / 1e6:.2f}, U1c {z['units']['U1c'] / 1e6:.2f}, "
          f"U3 {z['units']['U3'] / 1e6:.2f}, U3b {z['units']['U3b'] / 1e6:.2f}) + G14 lists in the unit meta {z['meta_extra'] / 1e6:.2f} MB + tables and logs {z['tables'] / 1e6:.2f} MB = "
          f"{z['total'] / 1e6:.2f} MB (unit files with LZMA, factor {z['lzma_factor']:.3f} against deflate on the 60 unit files of Task 20; with deflate it would be "
          f"{z['total_deflate'] / 1e6:.2f} MB; Task 20: {z['task20_total'] / 1e6:.2f} MB; limit 45 MB)")
    print("Python 3.10/3.11 check of the notebook cells:", "no problem found" if not problems else f"{len(problems)} PROBLEMS")
    for p in problems:
        print("   ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Task 15b: build the Kaggle package for the WiFo-2 notebook (rebuild of Task 15 after the bfloat16 failure on the T4). No model is run here.

    python build_kaggle_task15b.py

Inputs (read only): kaggle/task15b_cells.py + task15b_cells_units.py + task15b_cells_tail.py (the notebook), task15b_ref_cell.py,
kaggle/task11c_reference.json.gz and kaggle/wireless_tsfm_code_task11c.zip (the WiFo (first model) pins, test-set sizes and sha256,
the laptop's per-sample values of D3 and D5, the official WiFo code and wifo_base.pkl, copied byte for byte),
results/task14_wifo2_file_manifest.csv and results/task14_wifo2_dataset_headers.csv (WiFo-2 pins, sizes, sha256, shapes),
results/kaggle_task11_overall.csv and kaggle_task11_p_selection.csv (set-level values of the 18 WiFo sets for gate G4),
the six WiFo-2 code files in kaggle/task15_dryrun/downloads/wifo2_code (downloaded at the pinned commit, git blob ids checked),
kaggle/task15_dryrun/timing.json (measured times of the laptop dry run, if present, for the estimates).
No network access. Nothing of WiFo-2 (code, checkpoint, test files) is put into the package.

Outputs in kaggle/: task15b_kaggle.ipynb, task15b_reference.json.gz, wireless_tsfm_code_task15b.zip.
"""
import base64
import csv
import gzip
import hashlib
import json
import os
import sys
import zipfile

import build_kaggle_task07 as b7

ROOT, KAGGLE, RES = b7.ROOT, b7.KAGGLE, b7.RES
CELLS = [os.path.join(KAGGLE, f) for f in ("task15b_cells.py", "task15b_cells_units.py", "task15b_cells_tail.py")]
REF_CELL = os.path.join(KAGGLE, "task15b_ref_cell.py")
NOTEBOOK = os.path.join(KAGGLE, "task15b_kaggle.ipynb")
REF_GZ = os.path.join(KAGGLE, "task15b_reference.json.gz")
CODE_ZIP = os.path.join(KAGGLE, "wireless_tsfm_code_task15b.zip")
REF11C = os.path.join(KAGGLE, "task11c_reference.json.gz")
ZIP11C = os.path.join(KAGGLE, "wireless_tsfm_code_task11c.zip")
MANIFEST = os.path.join(RES, "task14_wifo2_file_manifest.csv")
HEADERS = os.path.join(RES, "task14_wifo2_dataset_headers.csv")
T11_OVERALL = os.path.join(RES, "kaggle_task11_overall.csv")
T11_PSEL = os.path.join(RES, "kaggle_task11_p_selection.csv")
W2_CODE_DIR = os.path.join(KAGGLE, "task15_dryrun", "downloads", "wifo2_code")
TIMING = os.path.join(KAGGLE, "task15_dryrun", "timing.json")
CODE_FILES = list(b7.CODE_FILES) + ["task15b_core.py", "task15b_bf16_force.py", "task15b_official_bf16.py", "task15b_bf16_test.py"]
W2_SETS = ["RM_070703", "RM_070704", "D17", "SionnaRT15", "D18", "D19", "O1drone"]
W1_ORDER = [f"D{k}" for k in range(1, 19)]
W2_FILES = ["DataLoader.py", "Embed.py", "inference.py", "main.py", "mask_strategy.py", "model.py"]
W2_PARAMS = {"tiny": 323584, "little": 1129984, "small": 4241920, "base": 16462336}      # instantiated with --MoE False (results/task14_wifo2_cpu_checks.csv)
W2_MODEL_DIR = {"base": "Base-dense", "small": "Small-dense", "little": "Little-dense", "tiny": "Tiny-dense"}
PUBLISHED_V1 = dict(table1_large={"D17": -13.559, "D18": -15.130, "D19": -10.586, "RM_070703": -20.944, "RM_070704": -15.919,
                                  "O1drone": -9.951, "SionnaRT15": -21.660},
                    table1_large_average=-13.626, table15_base_average=-12.271)
# time basis: Task 11, WiFo-Base + hold + joint AR on a T4: 95.7 s for 14,000 samples
RATE_MS = dict(likely=13.6, low=6.8, high=34.0)               # per sample: 2x, 1x and 5x the Task 11 rate (the cells here add blend sums, link metrics and lag-1 statistics)
COUNTS = dict(U0=3 * 15000, U1=60000, U1b=30000, U1c=30000, U3=18000)    # samples per unit (U0: the official run, our wrapper with bf16 autocast, our wrapper in fp32)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wifo2_reference():
    man = read_csv(MANIFEST)
    gh = {r["path"]: r for r in man if r["source"] == "github"}
    commit = [r["revision"] for r in man if r["source"] == "github"][0]
    model_rev = {r["revision"] for r in man if r["source"] == "hf-model"}
    data_rev = {r["revision"] for r in man if r["source"] == "hf-dataset"}
    assert len(model_rev) == 1 and len(data_rev) == 1
    code = {}
    for name in W2_FILES:
        data = open(os.path.join(W2_CODE_DIR, name), "rb").read()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        assert blob == gh[name]["hash"] and len(data) == int(gh[name]["bytes"]), name
        code[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), blob=blob)
    sizes = {}
    for size, folder in W2_MODEL_DIR.items():
        r = [x for x in man if x["source"] == "hf-model" and x["path"] == f"{folder}/model_best.pkl"][0]
        sizes[size] = dict(path=r["path"], bytes=int(r["bytes"]), sha256=r["hash"], params=W2_PARAMS[size])
    hdr = {r["dataset"]: r for r in read_csv(HEADERS)}
    sets = {}
    for d in W2_SETS:
        r = [x for x in man if x["source"] == "hf-dataset" and x["path"] == f"{d}/X_test.pt"][0]
        shape = [int(v) for v in hdr[d]["shape"].split("x")]
        assert int(hdr[d]["file_bytes"]) == int(r["bytes"]) and shape[2] == 16 and shape[1] == 2
        sets[d] = dict(bytes=int(r["bytes"]), sha256=r["hash"], shape=shape)
    return dict(github_repo="PKU-PCNI/WiFo-2", commit=commit, model_repo="pku-pcni-lab/WiFo-2", model_rev=model_rev.pop(),
                data_repo="pku-pcni-lab/WiFo-2", data_rev=data_rev.pop(), code=code, sizes=sizes, sets=sets, order=list(W2_SETS),
                published_v1=PUBLISHED_V1)


def task11_setlevel():
    """Test-half set values (clean target) of WiFo, hold and joint AR (selected order) of the 18 WiFo sets, from the Task 11 result files."""
    rows = read_csv(T11_OVERALL)
    out = {}
    for r in rows:
        if r["scope"] != "test" or r["target"] != "clean" or r["dataset"] not in W1_ORDER:
            continue
        if r["method"] == "wifo":
            key = "wifo"
        elif r["method"] == "hold":
            key = "hold"
        elif r["method"] == "ar_joint" and r["p_rule"] == "selected_first_half":
            key = "ar"
        else:
            continue
        v = float(r["nmse"])
        d = out.setdefault(r["dataset"], {})
        if key in d:
            assert abs(d[key] / v - 1) < 1e-9, (r["dataset"], key, d[key], v)       # the same number in two units
        d[key] = v
        if key == "ar":
            d["p"] = int(r["p"])
    for d in W1_ORDER:
        assert set(out[d]) == {"wifo", "hold", "ar", "p"}, (d, out.get(d))
    return out


def wifo1_reference():
    obj = json.load(gzip.open(REF11C))
    ref, ref11 = obj["ref"], obj["ref11"]
    sets = {}
    for d in W1_ORDER:
        if d in ref["datasets"]:
            r = ref["datasets"][d]
            sets[d] = dict(bytes=r["bytes"], sha256=r["sha256"], mean_square=r["mean_square"], shape=r["shape"], n=r["shape"][0])
        else:
            r = ref11["new_sets"][d]
            assert r["bytes"] and r["sha256"], d
            sets[d] = dict(bytes=r["bytes"], sha256=r["sha256"], n=1000)
    laptop = {d: {m: {k: v for k, v in fields.items() if k in ("err_clean", "pow_clean")} for m, fields in ref11["laptop"][d].items()}
              for d in ("D3", "D5")}
    return dict(commit=ref11["wifo_commit"], code_sha256=ref11["wifo_code_sha256"], ckpt=ref11["wifo_ckpt"], data_repo=ref["data_repo"],
                data_rev=ref["data_rev"], sets=sets, order=list(W1_ORDER), laptop=laptop, task11_setlevel=task11_setlevel(),
                noise=dict(seed=ref["noise_seed"], snr_db=ref["snr_db"]))


def estimates():
    """GPU hours per unit from the Task 11 rate (6.8 ms per sample for WiFo-Base + hold + joint AR on a T4) times 2 (likely), 1 (low) and 5 (high),
    plus the installs and downloads of Task 11c (0.40 h, range 0.20-0.80). Estimates, not measurements for WiFo-2."""
    what = {"U0": "released command, our wrapper (bf16) and our wrapper (fp32), 7 sets, 15,000 samples each", "U1": "28 cells (7 sets x SNR 20, 10 dB x ratio 50, 25%), 60,000 samples",
            "U1b": "14 cells, per-sample noise power, 30,000 samples", "U1c": "WiFo on the 7 WiFo-2 sets, 14 cells, 30,000 samples",
            "U3": "WiFo on its 18 sets, 18,000 samples, with link metrics"}
    out = []
    for u, n in COUNTS.items():
        s = lambda ms: n * ms / 1000.0 / 3600.0
        out.append(dict(unit=u, what=what[u], hours=s(RATE_MS["likely"]), low=s(RATE_MS["low"]), high=s(RATE_MS["high"]),
                        basis=f"{n:,} samples x {RATE_MS['likely']:g} ms ({RATE_MS['low']:g}-{RATE_MS['high']:g}; Task 11: 6.8 ms)"))
    out.append(dict(unit="setup", what="installs, downloads (1.25 GB WiFo-2 sets, 66 MB checkpoint, 4.72 GB WiFo sets), loading", hours=0.40, low=0.20,
                    high=0.80, basis="Task 11c value kept"))
    return out


def tiny_estimate():
    t = json.load(open(TIMING)) if os.path.exists(TIMING) else {}
    parts = [("installs (most are already on the image)", 1.5, 0.5, 4.0, "Task 11c experience"),
             ("downloads: checkpoint 66 MB, 2 WiFo-2 files 197 MB, 2 WiFo files 222 MB, code", 2.0, 1.0, 5.0, "485 MB at 2-10 MB/s"),
             ("pre-flight (one range request per file of the plan)", 0.3, 0.1, 1.0, "26 requests"),
             ("U0: released command + wrapper (bf16) + wrapper (fp32) on 2 sets of 64 samples, and the bf16 self-test G8", 0.9, 0.4, 2.5, "model loading dominates"),
             ("U1, U1b, U1c: 2 sets x 8 cells of 64 samples", 3.0, 1.5, 8.0, f"{16 * 64} samples at {RATE_MS['likely']:g} ms plus per-cell overhead"),
             ("U3: 2 WiFo sets of 64 samples", 0.5, 0.2, 1.5, "WiFo-Base loading"),
             ("tables, zip", 0.3, 0.1, 1.0, "")]
    return dict(old_sets=["RM_070703", "D17"], new_sets=["D3", "D5"],
                estimate=[dict(part=p, likely=a, low=b, high=c, basis=d) for p, a, b, c, d in parts], measured=t)


def build_reference():
    code = {n: sha256_file(os.path.join(ROOT, n)) for n in CODE_FILES}
    w1 = wifo1_reference()
    return dict(version="task15b", code_sha256=code, noise=w1.pop("noise"), wifo1=w1, wifo2=wifo2_reference(), estimates=estimates(), tiny=tiny_estimate())


def write_package(ref):
    payload = json.dumps(ref, separators=(",", ":")).encode("utf-8")
    gz = gzip.compress(payload, 9, mtime=0)
    open(REF_GZ, "wb").write(gz)
    with zipfile.ZipFile(CODE_ZIP, "w", zipfile.ZIP_DEFLATED) as z, zipfile.ZipFile(ZIP11C) as old:
        def put(name, data):
            zi = zipfile.ZipInfo(name, date_time=(2026, 12, 16, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, data)
        for name in CODE_FILES:
            put(name, open(os.path.join(ROOT, name), "rb").read())
        put("task15b_reference.json.gz", gz)
        for info in old.infolist():                           # WiFo/: the official code (as committed), README, requirements, SOURCE.txt, wifo_base.pkl
            if info.filename.startswith("WiFo/"):
                put(info.filename, old.read(info.filename))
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
        c["id"] = f"task15b-{k:02d}"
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
    w2 = ref["wifo2"]
    print(f"WiFo-2: GitHub commit {w2['commit']}; HF model revision {w2['model_rev']}; HF dataset revision {w2['data_rev']}")
    for s, r in w2["sizes"].items():
        print(f"    {s}: {r['path']} {r['bytes']} bytes sha256 {r['sha256']} params {r['params']}")
    for n, r in w2["code"].items():
        print(f"    {n}: {r['bytes']} bytes sha256 {r['sha256']} blob {r['blob']}")
    print("GPU-hour estimates (likely, low-high):")
    for e in ref["estimates"]:
        print(f"    {e['unit']:<6} {e['hours']:5.2f}  {e['low']:5.2f}-{e['high']:5.2f}  {e['what']}  [{e['basis']}]")
    print(f"    total  {sum(e['hours'] for e in ref['estimates']):5.2f}  {sum(e['low'] for e in ref['estimates']):5.2f}-{sum(e['high'] for e in ref['estimates']):5.2f}")
    print("Python 3.10/3.11 check of the notebook cells:", "no problem found" if not problems else f"{len(problems)} PROBLEMS")
    for p in problems:
        print("   ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

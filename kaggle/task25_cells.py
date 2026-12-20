# %% [markdown]
# # Task 25, revision 25b: a control run on top of Task 20 (hold blends, a gain on the model, longer AR orders, vector Prony, selection without clean data, PAD, SGCS; Kaggle GPU)
#
# Project "Do wireless channels need a wireless foundation model?". This notebook was built on the project laptop by
# `build_kaggle_task25.py`; edit `kaggle/task25_cells*.py` there, not this file. Read `HOW_TO_RUN_task25.md` first.
#
# **The switch is the first line of the first code cell: `MODE = "TINY"` or `MODE = "FULL"`.** TINY runs every unit on 2 WiFo-2 sets
# (RM_070703, D17) with 64 samples each, plus 2 WiFo sets (D3, D5) for U3 and U3b, with the real installs and downloads, and ends with
# `TINY RUN OK` or `TINY RUN FAILED`. Run TINY first, in the editor. Change the line to FULL only after `TINY RUN OK`, then
# Save & Run All (Commit). A FULL run ends with `FULL RUN OK (78 of 78 units, zip written)` or `FULL RUN NOT FINISHED`; the tables, the zip and that
# last line are all printed by the LAST cell (there is no separate zip cell).
#
# This notebook is an add-on to Task 15b and repeats Task 20 completely (the 60 cells of Task 20, with all of its methods, statistics, per-step tables and gates
# unchanged), and adds the control methods of Task 25. It uses the folder `wireless_tsfm_code_task15b` that is already in the dataset
# `wireless-tsfm-code` (project code, official WiFo code, WiFo-Base checkpoint) and adds four small files (`task25_core.py`, `task20_core.py`,
# `task17_core.py`, `task25_reference.json.gz`). WiFo-2 code, checkpoint and test files are downloaded from GitHub (commit f9a9368cff) and Hugging Face
# (pinned revisions) and checked by sha256 / git blob id, as in Task 15b. Model: Base-Dense (`W2_SIZE = "base"`).
#
# Units (every cell of every unit is saved and skipped when the notebook is run again; same noise, seeds, splits, power reference, order
# grid and selection criterion as Task 20):
#
# * **U1** 7 WiFo-2 sets x SNR {20, 10} dB x ratio {50%, 25%} = 28 cells.
# * **U1c** WiFo (first model) on the 7 WiFo-2 sets, 20 dB, both ratios = 14 cells.
# * **U3** WiFo (first model) on its 18 test sets, 50%, 20 dB = 18 cells.
# * **U3b** (new) WiFo-2 Base-Dense on the 18 WiFo test sets, 20 dB, history = horizon (50%) = 18 cells. The released WiFo-2 code is used unchanged; a shape check on two
#   samples of each set runs first.
#
# Every cell holds all methods of Task 20 (21 NMSE methods, the multi-user rate of 11 methods) and, new in Task 25: `blend_hold_fit`, `blend_hold_w16` (the blend with
# hold in place of the joint AR), `blend_holddd_fit` (the same with hold_dd at the q that ar_dds chose), `model_gain_fit`, `model_gain_w16` (the model times one real
# gain per future step, least squares on the selection half against the noisy future, no clipping), and the NMSE-only diagnostics `ar_ext` (joint AR with the order grid
# extended) and `ar_vp` (the vector Prony predictor), the NMSE pairs of the task text, and the multi-user rate of `blend_hold_fit` and `blend_holddd_fit` with their pairs
# against `model` and `blend_dds_fit`. The cell is computed in two passes over the same noisy stream: Task 20's own `run_cell20`, then the new methods with the model
# predictions replayed. Gates: G1, G5, G8, G9, G10, G11, G12, G13 and G-noise as in Task 20; new: G14 (every Task 20 method reproduces the imported Task 20 values in
# each of the 60 Task 20 cells), G15 (the second pass reproduces the first), G16 (blend weight 0 = model, weight 1 = predictor, gain 1 = model, the gain solves its
# normal equation), G17 (`ar_vp` is exact on noise-free exponentials).
#
# **Revision 25b** (same files, rebuilt in place; the first pass and every Task 25 value are unchanged) adds to the second pass of all 78 units: the order of `ar_sel` and the
# (q, order) of `ar_dds` selected on the NOISY future of the selection half, which a receiver has (`ar_sel_nz`, `ar_dds_nz`), and on its first 16 samples only (`ar_sel_nz16`,
# `ar_dds_nz16`), their blends with the model (`blend_nz_fit`, `blend_dds_nz_fit`, `blend_nz16`, `blend_dds_nz16`) and the matching `hold_dd` controls (`blend_holddd_nz_fit`,
# `blend_holddd_nz16`); the fixed settings `ar_fix` (order history / 2) and `ar_dds_fq10`, `ar_dds_fq25`, `ar_dds_fq50`; the blends without the model (`blend_ar_hold_fit`,
# `blend_dds_holddd_fit`) and `blend_ext_fit`; the PAD predictor of Yin et al. 2020, Algorithm 2 (`ar_pad_g90`, `ar_pad_g99`, `ar_pad_g100`); SGCS against the clean channel; the
# multi-user rate of six more methods; the pairs of the task text; the diagonal of the Gram matrix of the AR fit. New gates: G19 (a method selected on noisy data or a fixed
# setting that coincides with a Task 20 method has exactly its per-sample errors), G20 (`ar_pad_g100` is exact on noise-free taps of at most N exponentials), G21 (SGCS of the
# clean channel with itself is 1 and is invariant to a complex scalar per subcarrier). The output zip may be at most 45 MB.

# %%
MODE = "TINY"   # <<<<< THE SWITCH. "TINY": 2 WiFo-2 sets x 64 samples + 2 WiFo sets, every unit, real installs and downloads, ends with TINY RUN OK or a list of what failed. "FULL": the real run.
W2_SIZE = "base"   # WiFo-2 model: "base" (Base-Dense, the run) | "small" | "little" | "tiny" (switch, not used in the plan)
# ---------------------------------------------------------------- 1. settings (nothing heavy is imported here)
import base64, csv, datetime, gc, glob, gzip, hashlib, json, math, os, platform, re, shutil, subprocess, sys, time
import traceback, zipfile, zlib

T_START = time.time()
MODE = os.environ.get("TASK25_MODE", MODE)                   # (the laptop dry run sets it through the environment)
W2_SIZE = os.environ.get("TASK25_W2_SIZE", W2_SIZE)
if MODE not in ("TINY", "FULL"):
    raise RuntimeError(f'MODE must be "TINY" or "FULL", not {MODE!r}: change the first line of this cell.')
if W2_SIZE not in ("base", "small", "little", "tiny"):
    raise RuntimeError(f'W2_SIZE must be "base", "small", "little" or "tiny", not {W2_SIZE!r}.')
LAPTOP = os.environ.get("TASK25_LAPTOP", "0") == "1"         # dry run on the laptop (kaggle/run_task25_locally.py): CPU, range reads, local WiFo data
if LAPTOP:
    MODE = "TINY"
TINY = MODE == "TINY"
ON_KAGGLE = os.path.isdir("/kaggle/working")
RANGE_READ = os.environ.get("TASK25_RANGE", "0") == "1"      # dry run: first samples of the WiFo-2 test files by HTTP range requests, no full download
RANGE_BUDGET = int(float(os.environ.get("TASK25_RANGE_BUDGET_MB", 40)) * 2 ** 20)

_tag = f"task25_{MODE.lower()}_{W2_SIZE}"
WORK = os.environ.get("TASK25_WORK", f"/kaggle/working/{_tag}" if ON_KAGGLE else os.path.abspath(_tag))
TEMP = os.environ.get("TASK25_TEMP", "/kaggle/temp/task25" if ON_KAGGLE else os.path.join(WORK, "temp"))
INPUT_ROOT = os.environ.get("TASK25_INPUT_ROOT", "/kaggle/input")
SKIP_INSTALL = os.environ.get("TASK25_SKIP_INSTALL", "0") == "1"
CODE_DIR, UNITS, OUT = os.path.join(TEMP, "code"), os.path.join(WORK, "units"), os.path.join(WORK, "out")
W2_CODE_DIR = os.path.join(TEMP, "wifo2_code")                # the six files of the WiFo-2 repository (downloaded, checked)
W2_DATA = os.path.join(TEMP, "wifo2_data")                    # <set>/X_test.pt as in the Hugging Face repository
W2_CKPT_DIR = os.path.join(TEMP, "wifo2_ckpt")
W1_DATA = os.environ.get("TASK25_W1_DATA_DIR", os.path.join(TEMP, "wifo1_data"))   # WiFo test sets <set>/X_test.mat
ZIP_PATH = os.path.join(os.path.dirname(WORK), f"task25_{MODE.lower()}_outputs.zip" if MODE == "TINY" else "task25_outputs.zip")
try:
    os.makedirs(TEMP, exist_ok=True)
except OSError:                                               # no /kaggle/temp on this image
    TEMP = "/tmp/task25"
    CODE_DIR, W2_CODE_DIR, W2_DATA = os.path.join(TEMP, "code"), os.path.join(TEMP, "wifo2_code"), os.path.join(TEMP, "wifo2_data")
    W2_CKPT_DIR = os.path.join(TEMP, "wifo2_ckpt")
    W1_DATA = os.environ.get("TASK25_W1_DATA_DIR", os.path.join(TEMP, "wifo1_data"))
for _d in (WORK, TEMP, CODE_DIR, UNITS, OUT, W2_CODE_DIR, W2_DATA, W2_CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

# ---- fixed settings of the task
W2_SETS = ["RM_070703", "RM_070704", "D17", "SionnaRT15", "D18", "D19", "O1drone"]      # order: small files first (as in Task 15b)
W1_SETS = [f"D{k}" for k in range(1, 19)]                     # the 18 test sets of WiFo (first model)
SNRS_U1 = (20.0, 10.0)                                        # U1: noise SNR on the history, dB
RATIOS = (0.5, 0.25)                                          # prediction ratio: 50% (8 observed, 8 predicted), 25% (12 observed, 4 predicted)
SELFTEST_REL = 1e-8                                           # G5: blend with forced weights 0 and 1 must reproduce the model and the joint AR
G9_EQUAL_REL = 1e-9                                           # G9: with the gain forced to 1, ar_dd equals ar_sel (relative difference)
G9_ROUNDTRIP = 1e-10                                          # G9: DFT round trip (relative)
G10_DB = 0.01                                                 # G10: step-1 and overall NMSE of five methods equal the imported Task 15b values (dB)
G11_SAME_RUN = 1e-9                                           # G11: multi-user code with U = 1 against task15b_core.link_metrics on the same arrays (bit/s/Hz)
NOISE_BLOCK = 100                                             # samples per block of the noise stream (the noise does not depend on it)
TIME_BUDGET_H = float(os.environ.get("TASK25_TIME_BUDGET_H", 10.5))    # stop starting cells, write outputs, end cleanly
UNIT_ORDER = ["U1", "U1c", "U3", "U3b"]
ONLY = [u for u in os.environ.get("TASK25_UNITS", "").split(",") if u] or UNIT_ORDER
TINY_W2_SETS = ["RM_070703", "D17"]
TINY_W1_SETS = ["D3", "D5"]
TINY_N = int(os.environ.get("TASK25_TINY_N", 64))             # samples per set in TINY (the laptop dry run uses 32)
MODEL_BATCH = int(os.environ.get("TASK25_MODEL_BATCH", 16 if LAPTOP else 32))
if TINY:
    W2_SETS = [d for d in TINY_W2_SETS]
    W1_SETS = list(os.environ.get("TASK25_TINY_W1SETS", ",".join(TINY_W1_SETS)).split(","))
if os.environ.get("TASK25_W2SETS"):
    W2_SETS = os.environ["TASK25_W2SETS"].split(",")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

LOG_FILE = os.path.join(OUT, "kaggle_task25_log.txt")
STATE = {"out_of_time": False, "failed": [], "skipped": [], "notes": [], "gates": {}, "no_gpu_skipped": []}


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def note(msg):
    """Something the report must say (a deviation or a decision taken at run time)."""
    STATE["notes"].append(msg)
    log("NOTE: " + msg)


def stop(msg):
    log("STOP: " + msg)
    raise RuntimeError("STOP: " + msg)


def hours_used():
    return (time.time() - T_START) / 3600.0


def seconds_left():
    return TIME_BUDGET_H * 3600.0 - (time.time() - T_START)


def sha256_file(path, piece=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(piece)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


INPUT = {"files": None, "n_files": 0, "n_dirs": 0}
PACKAGE_DIR = ""                                              # folder of the Task 25 add-on: where the reference file is found
PACKAGE_HINT = ("Two folders of the dataset wireless-tsfm-code are needed: wireless_tsfm_code_task15b (uploaded for Task 15b, must still be "
                "there) and wireless_tsfm_code_task25 (the small add-on: upload wireless_tsfm_code_task25.zip as a NEW VERSION of the dataset, "
                "HOW_TO_RUN_task25.md part A, wait until Kaggle has unpacked it, and attach the newest version of the dataset to this notebook "
                "(Input panel: the version must be the newest)).")
GATE_ROWS = []                                                # (gate, status, detail) for kaggle_task25_gates.csv


def gate(name, ok, detail):
    """Record a gate. FULL: a failed gate stops the notebook. TINY: it is listed and the run goes on."""
    GATE_ROWS.append([name, "passed" if ok else "FAILED", detail])
    STATE["gates"][name] = bool(ok)
    log(f"gate {name}: {'passed' if ok else 'FAILED'}: {detail}")
    if not ok:
        if TINY:
            STATE["failed"].append(f"gate {name}")
        else:
            stop(f"gate {name} FAILED: {detail}")


def fail(name, msg):
    """A check failed. FULL: the notebook stops. TINY: the failure is recorded and the run goes on, so that the list at the end is complete."""
    if TINY:
        STATE["failed"].append(name)
        log(f"FAILED ({name}); MODE TINY goes on: {msg}")
    else:
        stop(msg)


def guard(name, fn):
    """TINY: a unit function that raises is recorded as failed and the run goes on. FULL: the exception ends the cell as before."""
    if not TINY:
        return fn()
    try:
        return fn()
    except Exception:
        STATE["failed"].append(name + " (the cell raised an exception)")
        log(f"{name}: FAILED in TINY, the run goes on\n{traceback.format_exc()}")


def input_index():
    """{file name: [paths]} of every file under INPUT_ROOT (symbolic links followed), built once."""
    if INPUT["files"] is None:
        idx, n_files, n_dirs = {}, 0, 0
        for dp, _dns, fns in os.walk(INPUT_ROOT, followlinks=True):
            n_dirs += 1
            for fn in fns:
                idx.setdefault(fn, []).append(os.path.join(dp, fn))
                n_files += 1
        INPUT.update(files=idx, n_files=n_files, n_dirs=n_dirs)
        log(f"searched {INPUT_ROOT}: {n_files} files in {n_dirs} folders")
    return INPUT["files"]


def in_package(p):
    return bool(PACKAGE_DIR) and os.path.abspath(p).startswith(os.path.abspath(PACKAGE_DIR) + os.sep)


def candidates(name):
    """Every file called `name` under INPUT_ROOT: first those in the Task 25 add-on folder, then those with 'task15b' in the path, then 'task25'."""
    return sorted(input_index().get(name, []), key=lambda p: (0 if in_package(p) else 1, 0 if "task15b" in p.lower() else 1, 0 if "task25" in p.lower() else 1, p))


def input_listing(limit=40):
    folders = {}
    for fn, paths in input_index().items():
        for p in paths:
            folders.setdefault(os.path.dirname(p), []).append(fn)
    lines = [f"everything under {INPUT_ROOT} ({INPUT['n_files']} files, {len(folders)} folders with files):"]
    for d in sorted(folders)[:limit]:
        names = sorted(folders[d])
        lines.append(f"  {d}: {len(names)} files: " + ", ".join(names[:8]) + (", ..." if len(names) > 8 else ""))
    if len(folders) > limit:
        lines.append(f"  ... and {len(folders) - limit} more folders")
    return "\n".join(lines)


def find_verified(what, name, want_sha, want_bytes=None):
    """The first file called `name` under INPUT_ROOT with the expected sha256 (and size); the add-on folder is searched first, then the Task 15b folder.
    Otherwise STOP with "not found" or "content differs", the place searched, and the size and sha256 of every file found."""
    cands = candidates(name)
    if not cands:
        stop(f"not found: {what} ({name}). Searched {INPUT_ROOT}: {INPUT['n_files']} files in {INPUT['n_dirs']} folders, none is "
             f"called {name}.\n" + input_listing() + "\n" + PACKAGE_HINT)
    seen = []
    for p in cands:
        size, got = os.path.getsize(p), sha256_file(p)
        if got == want_sha and (want_bytes is None or size == want_bytes):
            return p
        seen.append(f"  {p}: {size:,} bytes, sha256 {got}")
    stop(f"content differs: {what} ({name}) was found {len(cands)} time(s) under {INPUT_ROOT}, but no copy is the expected file "
         f"(sha256 {want_sha}" + (f", {want_bytes:,} bytes" if want_bytes else "") + "):\n" + "\n".join(seen) + "\n" + PACKAGE_HINT)


def find_wifo_src():
    """The folder that holds all seven files of the official WiFo code (WiFo/src) with the expected sha256 (it is in the Task 15b folder)."""
    want = REF["wifo1"]["code_sha256"]
    by_dir = {}
    for n in want:
        for p in input_index().get(n, []):
            by_dir.setdefault(os.path.dirname(p), {})[n] = p
    if not by_dir:
        stop(f"not found: the official WiFo code (commit {REF['wifo1']['commit'][:10]}; files {', '.join(want)}). Searched {INPUT_ROOT}: "
             f"{INPUT['n_files']} files in {INPUT['n_dirs']} folders, none of these files is there.\n" + input_listing() + "\n" + PACKAGE_HINT)
    seen, differs = [], False
    for d in sorted(by_dir, key=lambda x: (0 if "task15b" in x.lower() else 1, 0 if "task25" in x.lower() else 1, x)):
        bad = []
        for n, h in want.items():
            p = by_dir[d].get(n)
            if p is None:
                bad.append(f"{n}: not in this folder")
                continue
            got = sha256_file(p)
            if got != h:
                differs = True
                bad.append(f"{n}: {os.path.getsize(p):,} bytes, sha256 {got} (expected {h})")
        if not bad:
            return d
        seen.append(f"  {d}: " + "; ".join(bad))
    stop(("content differs" if differs else "not found") + f": the official WiFo code (commit {REF['wifo1']['commit'][:10]}): "
         f"{len(by_dir)} folder(s) under {INPUT_ROOT} hold some of its files, none holds all {len(want)} unchanged:\n" + "\n".join(seen)
         + "\n" + PACKAGE_HINT)


log(f"Task 25 start; MODE={MODE}, W2_SIZE={W2_SIZE}, dry run on the laptop={LAPTOP}, range reads={RANGE_READ}, on Kaggle={ON_KAGGLE}, "
    f"work folder {WORK}, time budget {TIME_BUDGET_H} h, units {ONLY}")
print("=" * 118)
if TINY:
    print(f"MODE = TINY: every unit ({', '.join(ONLY)}) on {TINY_N} samples per set; WiFo-2 sets: {', '.join(W2_SETS)}; WiFo sets: "
          f"{', '.join(W1_SETS)}.")
    print(f"This tests the notebook, it does not produce results. Its units and outputs go to {WORK} and {ZIP_PATH}, apart from the "
          "FULL run. It ends with TINY RUN OK or with the list of what failed.")
else:
    print(f"MODE = FULL: the real run, WiFo-2 {W2_SIZE}, units {', '.join(ONLY)}. Units and outputs go to {WORK}.")
print("=" * 118)
# %% [ref]

# %%
# ---------------------------------------------------------------- 2. environment and packages
import importlib
import importlib.metadata as _md


def run_py(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def torch_info():
    r = run_py("import json, torch\n"
               "n = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
               "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda,\n"
               "    available=torch.cuda.is_available(), names=[torch.cuda.get_device_name(i) for i in range(n)],\n"
               "    capability=[list(torch.cuda.get_device_capability(i)) for i in range(n)])))")
    if r.returncode != 0:
        stop("torch cannot be imported in this session:\n" + r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def pkg(name):
    try:
        return _md.version(name)
    except _md.PackageNotFoundError:
        return None


def pip(args):
    r = subprocess.run([sys.executable, "-m", "pip"] + args, capture_output=True, text=True)
    if r.returncode != 0 and "No module named pip" in (r.stderr or ""):
        r = subprocess.run(["uv", "pip"] + args + ["--python", sys.executable], capture_output=True, text=True)
    return r


print("Python", sys.version.replace("\n", " "))
print("Platform", platform.platform())
try:
    _smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
                          capture_output=True, text=True)
    print("nvidia-smi:\n" + (_smi.stdout or _smi.stderr).strip())
except Exception as e:                                        # no NVIDIA driver (laptop dry run)
    print("nvidia-smi not available:", e)
TORCH_BEFORE = torch_info()
print("torch", TORCH_BEFORE["torch"], "| CUDA build", TORCH_BEFORE["cuda"], "| CUDA available", TORCH_BEFORE["available"],
      "| GPU used by this notebook:", TORCH_BEFORE["names"], "capability", TORCH_BEFORE["capability"])
NO_GPU = not TORCH_BEFORE["available"]
if NO_GPU and not TINY:
    stop("no GPU is visible to torch. In the notebook's right-hand panel choose Session options -> Accelerator -> "
         "GPU T4 x2, then run all cells again.")
if NO_GPU and not LAPTOP:
    print("\n!!!! NO GPU IS VISIBLE. MODE = TINY goes on on the CPU. The GPU path (bf16 autocast of the released code) is NOT tested by "
          "this run. For the full test choose Session options -> Accelerator -> GPU T4 x2 and run all cells again.\n")
    STATE["no_gpu_skipped"].append("the GPU path: bf16 autocast of the released code, the speed of the model on the GPU")

CONS = os.path.join(TEMP, "constraints.txt")
HOLD = ("torch", "torchvision", "torchaudio", "numpy", "scipy", "pandas", "transformers", "accelerate", "huggingface_hub",
        "safetensors", "tokenizers")
BAD_PREFIX = ("torch-", "torchvision-", "torchaudio-", "nvidia-", "triton-")
LOADED_BEFORE = {m: getattr(sys.modules[m], "__version__", "?") for m in ("numpy", "pandas", "transformers", "scipy")
                 if m in sys.modules}


def write_constraints():
    """Packages that must not change any more, as installed now (rewritten before every install step)."""
    with open(CONS, "w") as f:
        for name in HOLD:
            if pkg(name):
                f.write(f"{name}=={pkg(name)}\n")


def try_install(steps):
    """steps: pip argument lists. Dry run of every step first (pip install --dry-run ... -c constraints); nothing is
    installed unless every dry run resolves and none would replace torch, torchvision, torchaudio, a CUDA library
    (nvidia-*) or triton. Returns (ok, reason, packages that were installed or would be)."""
    write_constraints()
    plan = []
    for args in steps:
        dry = pip(["install", "--dry-run"] + args + ["-c", CONS])
        if dry.returncode != 0:
            return False, (f"pip cannot resolve `pip install {' '.join(args)}` with the held packages at their installed "
                           f"versions. pip said:\n" + (dry.stdout + dry.stderr)[-1200:]), []
        would = [ln for ln in dry.stdout.splitlines() if ln.startswith("Would install")]
        names = would[0].split()[2:] if would else []
        print(f"  dry run `pip install {' '.join(args)}`: would install {' '.join(names) if names else '(nothing)'}")
        bad = [n for n in names if n.lower().startswith(BAD_PREFIX)]
        if bad:
            return False, "installing it would replace torch or its CUDA libraries: " + ", ".join(bad), []
        plan.append((args, names))
    for args, names in plan:
        if not names:
            continue
        real = pip(["install"] + args + ["-c", CONS])
        if real.returncode != 0:
            return False, f"pip install {' '.join(args)} failed:\n" + (real.stdout + real.stderr)[-1200:], []
    importlib.invalidate_caches()
    return True, "", [n for _, ns in plan for n in ns]


# WiFo (first model) and WiFo-2 need the same packages: timm 0.9.2 (the pin of the WiFo requirements, also used in Task 11c and 15b), einops, joblib and
# scipy (imported by the WiFo-2 model file), hdf5storage/h5py (WiFo .mat files).
WIFO_PACKAGES = ["timm==0.9.2", "hdf5storage", "setproctitle", "einops", "scikit-learn", "tensorboard", "joblib"]
WIFO_EXTRA = ("hdf5storage", "setproctitle", "einops", "scikit-learn", "tensorboard", "joblib")
COMP_STATE = {}
st = dict(label="WiFo and WiFo-2 code (timm 0.9.2, hdf5storage, setproctitle, einops, scikit-learn, tensorboard, joblib)", available=False,
          reason="", route="", installed=[])
COMP_STATE["wifo"] = st
print(f"\n{st['label']}")
ok, why, names = True, "", []
have = pkg("timm") == "0.9.2" and all(pkg(x) for x in WIFO_EXTRA)
if SKIP_INSTALL or have:
    st["route"] = "already installed"
else:
    ok, why, names = try_install([WIFO_PACKAGES])
    st["route"] = "pip install " + " ".join(WIFO_PACKAGES) if ok else ""
st["installed"] = names
if ok:
    try:
        importlib.import_module("timm")
        importlib.import_module("einops")
        importlib.import_module("joblib")
        if not SKIP_INSTALL and pkg("timm") != "0.9.2":
            ok, why = False, f"timm is {pkg('timm')} after the install, expected 0.9.2"
    except Exception:
        ok, why = False, "the packages were installed but cannot be imported:\n" + traceback.format_exc()[-1500:]
st["available"], st["reason"] = ok, why
print(f"{'READY, route: ' + st['route'] if ok else 'NOT AVAILABLE. ' + why.splitlines()[0]}")
if not ok:
    stop(f"the packages that WiFo and WiFo-2 need cannot be installed: {why}")

TORCH_AFTER = torch_info()
if TORCH_AFTER["torch"] != TORCH_BEFORE["torch"] or TORCH_AFTER["available"] != TORCH_BEFORE["available"]:
    stop(f"torch changed during the installs: {TORCH_BEFORE} -> {TORCH_AFTER}")
_changed = [m for m, v in LOADED_BEFORE.items() if pkg(m) and pkg(m) != v]
if _changed:
    stop("pip replaced packages that this session had already loaded (" + ", ".join(_changed)
         + "). Restart the session (Run -> Restart & clear cell outputs) and run all cells again.")
VERSIONS = {n: pkg(n) for n in ("torch", "numpy", "scipy", "pandas", "timm", "einops", "joblib", "h5py", "hdf5storage", "setproctitle",
                                "scikit-learn", "tensorboard", "psutil")}
print("packages:", VERSIONS)

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUTOCAST = {}
if DEVICE.type == "cuda":                                     # the GPU must really compute (old cards can fail here)
    try:
        _a = torch.randn(256, 256, device="cuda")
        float((_a @ _a).sum().item())
    except Exception as e:
        stop(f"the GPU {TORCH_AFTER['names']} cannot run this torch build ({e}). Choose Accelerator -> GPU T4 x2.")
    # The released code runs CUDA inference inside torch.amp.autocast("cuda", dtype=torch.bfloat16) without asking whether the card
    # supports it. A T4 has no native bf16. Print what this torch build does, and use the same context everywhere.
    AUTOCAST["capability"] = list(torch.cuda.get_device_capability(0))
    for _k in ("default", "native_only"):
        try:
            AUTOCAST["is_bf16_supported_" + _k] = bool(torch.cuda.is_bf16_supported() if _k == "default" else torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            AUTOCAST["is_bf16_supported_" + _k] = "not available in this torch version"
    try:
        import warnings
        with warnings.catch_warnings(record=True) as _w:
            warnings.simplefilter("always")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _y = _a @ _a
        AUTOCAST["matmul_dtype_inside_autocast"] = str(_y.dtype)
        AUTOCAST["warnings"] = [str(x.message)[:200] for x in _w]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):      # a float32 tensor through einsum, reshape and permute inside autocast
            _e = torch.einsum("ij,jk->ik", _a, _a)
            _p = _a.reshape(1, *_a.shape).permute(0, 2, 1)
        AUTOCAST["einsum_of_float32_inside_autocast"] = str(_e.dtype)
        AUTOCAST["permute_of_float32_inside_autocast"] = str(_p.dtype)
    except Exception as e:
        AUTOCAST["matmul_dtype_inside_autocast"] = f"error: {e}"
    print("bf16 autocast on this GPU:", AUTOCAST)
    note("bf16 autocast of the released code on this GPU: " + json.dumps(AUTOCAST))
else:
    AUTOCAST["note"] = "CPU: no autocast (the released code uses none on the CPU)"
log(f"device {DEVICE} {TORCH_AFTER['names']}; torch {torch.__version__}; numpy {np.__version__}; python "
    f"{platform.python_version()}")
with open(os.path.join(OUT, "kaggle_task25_environment.json"), "w") as f:
    json.dump(dict(python=sys.version, platform=platform.platform(), torch=TORCH_AFTER, versions=VERSIONS, autocast=AUTOCAST,
                   components=COMP_STATE, device=str(DEVICE), cpu_count=os.cpu_count(), tiny=TINY, mode=MODE, w2_size=W2_SIZE,
                   laptop_dry_run=LAPTOP, range_read=RANGE_READ, force_bf16=int(os.environ.get("TASK25_FORCE_BF16", "0")) if LAPTOP else 0), f, indent=1)

# %%
# ---------------------------------------------------------------- 3. project code, WiFo code, WiFo-2 code and checkpoint (pinned, checked)
def stage_file(src, dst, what, want_sha):
    """Copy a file that has been checked into the work folder and check the copy again."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    got = sha256_file(dst)
    if got != want_sha:
        stop(f"content differs: the copy of {what} in {dst} ({os.path.getsize(dst):,} bytes, sha256 {got}) is not the file {src} "
             "that was checked")


_from = set()
for name, want in REF["code_sha256"].items():
    p = find_verified("project code", name, want)
    stage_file(p, os.path.join(CODE_DIR, name), "project code " + name, want)
    _from.add(os.path.dirname(os.path.abspath(p)))
for name, want in REF["code_sha256"].items():
    got = sha256_file(os.path.join(CODE_DIR, name))
    if got != want:
        stop(f"content differs: {name} in {CODE_DIR} (sha256 {got} instead of {want}). {PACKAGE_HINT}")
log(f"project code from {', '.join(sorted(_from))}: {len(REF['code_sha256'])} files (the Task 15b files, task17_core.py, task20_core.py and task25_core.py), all checksums equal to the laptop's")

WIFO_SRC = os.path.join(CODE_DIR, "WiFo", "src")
WIFO_WEIGHTS = os.path.join(CODE_DIR, "WiFo", "wifo_base.pkl")
if "U1c" in ONLY or "U3" in ONLY:
    _wsrc = find_wifo_src()
    for name, want in REF["wifo1"]["code_sha256"].items():
        stage_file(os.path.join(_wsrc, name), os.path.join(WIFO_SRC, name), "official WiFo code " + name, want)
    _ck = find_verified("WiFo-Base checkpoint", "wifo_base.pkl", REF["wifo1"]["ckpt"]["sha256"], REF["wifo1"]["ckpt"]["bytes"])
    stage_file(_ck, WIFO_WEIGHTS, "WiFo-Base checkpoint", REF["wifo1"]["ckpt"]["sha256"])
    log(f"WiFo code (commit {REF['wifo1']['commit'][:10]}, {len(REF['wifo1']['code_sha256'])} files) from {_wsrc}; WiFo-Base checkpoint from "
        f"{_ck}; the sha256 of every file is equal to the laptop's")

sys.path.insert(0, CODE_DIR)
import switching as sw
import finetune_pilot as fp
import wifo_eval as we
import baselines_wifo as bw
import fair_wifo as fw
import task15b_core as t15
import task17_core as t17
import task20_core as t20
import task25_core as t25
FORCE_BF16 = int(os.environ.get("TASK25_FORCE_BF16", "0")) if LAPTOP else 0     # laptop test of the bf16 path only: 1 = CPU bf16 autocast, 2 = + einsum as CUDA does
t15.FORCE_BF16 = FORCE_BF16
if FORCE_BF16:
    log(f"FORCED BF16 (laptop test, level {FORCE_BF16}): WiFo-2 runs inside torch.autocast(\"cpu\", dtype=torch.bfloat16)"
        + (" with torch.einsum lowered to bfloat16 as CUDA autocast does" if FORCE_BF16 >= 2 else ""))

we.DATA_DIR = W1_DATA                                         # where wifo_eval.mat_path looks for <D>/X_test.mat
we.WIFO_SRC, we.WEIGHTS = WIFO_SRC, WIFO_WEIGHTS              # build_model imports model.py from here
assert we.NOISE_SEED == REF["noise"]["seed"] and we.SNR_DB == REF["noise"]["snr_db"] and t15.N_BOOT == fw.N_BOOT and t15.BOOT_SEED == fw.BOOT_SEED
assert t17.VERSION == "task17" and t20.VERSION == "task20" and t25.VERSION == "task25" and t25.REVISION == "25b" and REF["version"] == "task25" and REF.get("revision") == "25b"

# ---- WiFo-2: six files from GitHub at the pinned commit, checked by git blob id and sha256; the checkpoint from Hugging Face
W2 = REF["wifo2"]
W2_SIZES = W2["sizes"][W2_SIZE]
print(f"\nWiFo-2: GitHub {W2['github_repo']} at commit {W2['commit'][:10]}; Hugging Face model repository {W2['model_repo']} at revision "
      f"{W2['model_rev'][:10]}, test sets {W2['data_repo']} at revision {W2['data_rev'][:10]}")
for name, spec in W2["code"].items():
    url = f"https://raw.githubusercontent.com/{W2['github_repo']}/{W2['commit']}/{name}"
    dest = os.path.join(W2_CODE_DIR, name)
    t15.download(url, dest, spec["bytes"], spec["sha256"], log=log)
    if t15.git_blob_sha1(open(dest, "rb").read()) != spec["blob"]:
        stop(f"content differs: {name} downloaded from {url} has the expected sha256 but not the git blob id {spec['blob']}")
log(f"WiFo-2 code: {len(W2['code'])} files in {W2_CODE_DIR}; sha256 and git blob id of each equal to the manifest")
W2_CKPT = os.path.join(W2_CKPT_DIR, "model_best.pkl")
_url = f"https://huggingface.co/{W2['model_repo']}/resolve/{W2['model_rev']}/{W2_SIZES['path']}"
print(f"WiFo-2 checkpoint: {W2_SIZES['path']} ({W2_SIZES['bytes']:,} bytes) from {_url}")
_state = t15.download(_url, W2_CKPT, W2_SIZES["bytes"], W2_SIZES["sha256"], log=log)
log(f"WiFo-2 checkpoint {W2_SIZE}: {_state}, size and sha256 equal to the manifest ({W2_SIZES['sha256'][:16]}...)")

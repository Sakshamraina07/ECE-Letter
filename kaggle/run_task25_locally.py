"""Dry run of kaggle/task25_kaggle.ipynb on the laptop (CPU): runs its code cells in order, in one namespace, in MODE TINY with the
laptop settings, through the same code path as on Kaggle:

    python kaggle/run_task25_locally.py --work kaggle/task25_dryrun/run1 [--force-bf16 2]

What is real: the two packages (the Task 15b zip and the Task 25 add-on zip) are unpacked into folders named after them inside one folder that
plays /kaggle/input/wireless-tsfm-code, as Kaggle shows a dataset with both uploaded (the notebook finds and checks every file there by sha256), the
WiFo-2 code (six files, GitHub commit f9a9368cff) and the Tiny-dense checkpoint (1.4 MB, Hugging Face, pinned revision, sha256,
torch.load(weights_only=True)) are downloaded and checked, the first 32 samples of RM_070703 and D17 are read by HTTP range requests (no
test file is downloaded), one pre-flight range request per file of the whole plan is made, and WiFo (first model) runs with the real
wifo_base.pkl on the first 32 samples of D3 and D5 from data/wifo/dataset.
What differs from Kaggle: CPU, Tiny-dense instead of Base-Dense, 32 samples, range reads (so the noise power reference of the WiFo-2 sets is the
mean square of the 32 samples read, not of the whole file), packages not installed, and gates G10 and G11 compare with Task 15b's run_cell and gate G13 with Task 17's run_cell17, each replayed on the
same blocks (the packed full-file values need the full files). Numbers from this run are not results.

--force-bf16 N (1 or 2) is the Task 15b test of the bfloat16 path on the CPU: WiFo-2 runs inside torch.autocast("cpu", dtype=torch.bfloat16)
(level 1) and, at level 2, with torch.einsum returning bfloat16 inside autocast as it does on CUDA. Laptop only: the notebook ignores
TASK25_FORCE_BF16 on Kaggle.

--input DIR   the folder that plays /kaggle/input (default <work>/input); the zips are unpacked into it unless it already holds them.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NOTEBOOK = os.environ.get("TASK25_NOTEBOOK") or os.path.join(HERE, "task25_kaggle.ipynb")
MIN_FREE_MB = float(os.environ.get("WIFO_MIN_FREE_MB", 600.0))
GUARD_FREE_MB = float(os.environ.get("WIFO_GUARD_FREE_MB", 100.0))
GUARD_SECONDS = 20


def child():
    ns = {"__name__": "__main__"}
    nb = json.load(open(NOTEBOOK, encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    last = int(os.environ.get("TASK25_LAST_CELL", "0"))
    for k, cell in enumerate(code, start=1):
        if last and k > last:
            print(f"\n[dry run] stopped after code cell {k - 1}", flush=True)
            return
        src = "".join(cell["source"])
        title = src.splitlines()[0][:110]
        print(f"\n######## code cell {k}/{len(code)}: {title}", flush=True)
        t0 = time.time()
        exec(compile(src, f"<notebook code cell {k}>", "exec"), ns)
        print(f"######## code cell {k} finished in {time.time() - t0:.1f} s", flush=True)
    print("\n[dry run] all code cells ran", flush=True)


def tree_rss(proc):
    import psutil
    try:
        p = psutil.Process(proc.pid)
        procs = [p] + p.children(recursive=True)
        return sum(x.memory_info().rss for x in procs if x.is_running())
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(HERE, "task25_dryrun", "run1"))
    ap.add_argument("--input", default="")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--w1sets", default="D3,D5")
    ap.add_argument("--units", default="")
    ap.add_argument("--size", default="tiny")
    ap.add_argument("--w2sets", default="")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--cells", type=int, default=0)
    ap.add_argument("--force-bf16", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--zip15b", default=os.path.join(HERE, "wireless_tsfm_code_task15b.zip"))
    ap.add_argument("--zip25", default=os.path.join(HERE, "wireless_tsfm_code_task25.zip"))
    args = ap.parse_args()
    if args.child:
        return child()
    import psutil
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    root_in = os.path.abspath(args.input) if args.input else os.path.join(work, "input")
    inp = os.path.join(root_in, "wireless-tsfm-code")
    for z_path in (args.zip15b, args.zip25):
        folder = os.path.join(inp, os.path.splitext(os.path.basename(z_path))[0])
        if not os.path.isdir(folder):
            with zipfile.ZipFile(z_path) as z:
                z.extractall(folder)                           # Kaggle unpacks an uploaded zip into a folder named after it
    env = dict(os.environ, TASK25_LAPTOP="1", TASK25_RANGE="1", TASK25_TINY_N=str(args.n), TASK25_W2_SIZE=args.size,
               TASK25_WORK=os.path.join(work, "task25"), TASK25_TEMP=os.path.join(work, "temp"), TASK25_INPUT_ROOT=root_in,
               TASK25_SKIP_INSTALL="1", TASK25_W1_DATA_DIR=os.path.join(ROOT, "data", "wifo", "dataset"), TASK25_TINY_W1SETS=args.w1sets,
               PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
    if args.force_bf16:
        env["TASK25_FORCE_BF16"] = str(args.force_bf16)
    if args.units:
        env["TASK25_UNITS"] = args.units
    if args.w2sets:
        env["TASK25_W2SETS"] = args.w2sets
    if args.cells:
        env["TASK25_LAST_CELL"] = str(args.cells)
    free = lambda: psutil.virtual_memory().available / 2 ** 20
    t0 = time.time()
    while free() < MIN_FREE_MB:
        if time.time() - t0 > 1800:
            sys.exit(f"STOP: available memory stayed under {MIN_FREE_MB:.0f} MB for 30 minutes")
        time.sleep(15)
    print(f"[dry run] start with {free():.0f} MB available; work {work}; input {root_in}; n {args.n}; WiFo-2 size {args.size}; forced bf16 level {args.force_bf16}", flush=True)
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child"] + (["--cells", str(args.cells)] if args.cells else []),
                            env=env, cwd=work)
    low_since, low_min, peak = None, free(), 0
    while proc.poll() is None:
        f = free()
        low_min = min(low_min, f)
        peak = max(peak, tree_rss(proc))
        if f < GUARD_FREE_MB:
            low_since = low_since or time.time()
            if time.time() - low_since > GUARD_SECONDS:
                proc.kill()                                    # our own child only
                proc.wait()
                print(f"[dry run] STOPPED by the memory safeguard after {time.time() - t0:.0f} s", flush=True)
                return 3
        else:
            low_since = None
        time.sleep(1)
    secs = time.time() - t0
    print(f"[dry run] exit code {proc.returncode}; {secs:.0f} s; peak memory of the notebook process and its children {peak / 2 ** 20:.0f} MB; "
          f"lowest available memory {low_min:.0f} MB", flush=True)
    json.dump(dict(exit_code=proc.returncode, seconds=secs, peak_rss_mb=peak / 2 ** 20, lowest_available_mb=low_min, n=args.n, size=args.size, force_bf16=args.force_bf16),
              open(os.path.join(work, "dryrun_run_info.json"), "w"), indent=1)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

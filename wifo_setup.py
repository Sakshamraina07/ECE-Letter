"""Task 02, Part A: list the WiFo repositories on Hugging Face, download the
base weights and six test sets, and write results/wifo_dataset_info.csv.

Run from the project root:  python wifo_setup.py
Files that are already on disk are not downloaded again. The CSV is written
only if it does not exist yet (results/ files are never overwritten).

Nothing here is random, so there is no seed.
"""
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "models", "wifo")
DATA_DIR = os.path.join(ROOT, "data", "wifo")
# keep every Hugging Face side file inside the project, away from models/hf_cache
os.environ.setdefault("HF_HOME", os.path.join(MODEL_DIR, ".hf_home"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL_REPO, MODEL_REV = "liuboxun/WiFo", "8168bb2fc595558a436f40d63f6cbae06a0d19e5"
DATA_REPO, DATA_REV = "liuboxun/WiFo-dataset", "59bcb9c72ce82fb21f1be828a9f9c6bcb50643f6"
WEIGHTS = "wifo_base.pkl"
DATASETS = ["D1", "D2", "D3", "D5", "D17", "D18"]
LIMIT_MB = 5000.0
INFO_CSV = os.path.join(ROOT, "results", "wifo_dataset_info.csv")
CHUNK = 250  # samples read at a time when computing the mean power


def list_repos():
    from huggingface_hub import HfApi
    api = HfApi()
    sizes = {}
    for rid, rt, rev in [(MODEL_REPO, "model", MODEL_REV), (DATA_REPO, "dataset", DATA_REV)]:
        info = api.repo_info(rid, repo_type=rt, revision=rev, files_metadata=True)
        print(f"== {rt} {rid} revision {info.sha}")
        total = 0
        for s in sorted(info.siblings, key=lambda s: s.rfilename):
            size = s.size or 0
            total += size
            sizes[(rt, s.rfilename)] = size
            print(f"{size / 1e6:10.2f} MB  {s.rfilename}")
        print(f"{total / 1e6:10.2f} MB  total")
    return sizes


def download(sizes):
    from huggingface_hub import hf_hub_download
    wanted = [("model", MODEL_REPO, MODEL_REV, WEIGHTS, MODEL_DIR)]
    wanted += [("dataset", DATA_REPO, DATA_REV, f"dataset/{d}/X_test.mat", DATA_DIR) for d in DATASETS]
    data_mb = sum(sizes[(rt, f)] for rt, _, _, f, _ in wanted if rt == "dataset") / 1e6
    all_mb = sum(sizes[(rt, f)] for rt, _, _, f, _ in wanted) / 1e6
    print(f"to download: six test sets {data_mb:.2f} MB, with base weights {all_mb:.2f} MB")
    if all_mb > LIMIT_MB:
        sys.exit(f"STOP: {all_mb:.2f} MB is over the {LIMIT_MB:.0f} MB limit; nothing downloaded")
    for rt, rid, rev, fname, local_dir in wanted:
        t0 = time.time()
        path = hf_hub_download(rid, fname, repo_type=rt, revision=rev, local_dir=local_dir)
        on_disk = os.path.getsize(path)
        ok = "ok" if on_disk == sizes[(rt, fname)] else "SIZE MISMATCH"
        print(f"{fname}: {on_disk / 1e6:.2f} MB on disk, {ok}, {time.time() - t0:.0f} s", flush=True)
        if ok != "ok":
            sys.exit("STOP: downloaded size differs from the repository listing")


def dataset_info():
    """Shape, dtype and mean power (mean |h|^2 per complex entry) of each test
    set, read in pieces so that no file is held in memory whole.

    Five files are MATLAB v7.3 (HDF5); D17 is a MATLAB v5 file and is read with
    wifo_eval.mat_v5_stream. h5py shows the axes in reverse MATLAB
    order; the shape written to the CSV is the MATLAB order, which is what
    hdf5storage.loadmat (used by the WiFo loader) returns:
    (samples, T, antennas, subcarriers). The antenna/subcarrier assignment
    follows WiFo's own code: its frequency masking (mask_strategy.fre_masking)
    masks along the last axis.
    """
    import h5py
    import numpy as np
    import wifo_eval                       # MATLAB v5 reader (D17 is not an HDF5 file)
    rows = []

    def add_row(d, path, shape, dtype, acc, count):
        row = dict(dataset=d, array_shape="x".join(map(str, shape)), n_samples=shape[0], T=shape[1],
                   n_subcarriers=shape[3], n_antennas=shape[2], dtype=dtype,
                   mean_power=f"{acc / count:.6g}",
                   file_size_mb=f"{os.path.getsize(path) / 1e6:.2f}",
                   file_format="MATLAB v7.3 (HDF5)" if wifo_eval.is_hdf5(path) else "MATLAB v5",
                   in_memory_mb_complex128=f"{np.prod(shape) * 16 / 1e6:.1f}",
                   in_memory_mb_float32_pair=f"{np.prod(shape) * 8 / 1e6:.1f}")
        rows.append(row)
        print(row, flush=True)

    for d in DATASETS:
        path = os.path.join(DATA_DIR, "dataset", d, "X_test.mat")
        if not wifo_eval.is_hdf5(path):
            wifo_eval.check_mat_v5_stream()
            shape, parts = wifo_eval.mat_v5_stream(path)
            acc = 0.0
            for _, arr in parts:
                acc += float(np.sum(arr ** 2))      # real and imaginary parts both add to |h|^2
            add_row(d, path, tuple(shape), "complex(real:float64,imag:float64)", acc, int(np.prod(shape)))
            continue
        with h5py.File(path, "r") as f:
            ds = f["X_val"]
            h5_shape = ds.shape                      # reversed MATLAB order
            shape = tuple(reversed(h5_shape))        # (N, T, antennas, subcarriers)
            fields = ds.dtype.names
            n = shape[0]
            acc, count = 0.0, 0
            for i in range(0, n, CHUNK):
                blk = ds[..., i:i + CHUNK]
                if fields:                            # compound (real, imag)
                    p = blk[fields[0]].astype(np.float64) ** 2 + blk[fields[1]].astype(np.float64) ** 2
                else:
                    p = np.abs(blk.astype(np.complex128)) ** 2
                acc += float(p.sum())
                count += p.size
            if fields:
                dtype = "complex(" + ",".join(f"{k}:{ds.dtype[k]}" for k in fields) + ")"
            else:
                dtype = str(ds.dtype)
        add_row(d, path, shape, dtype, acc, count)
    if os.path.exists(INFO_CSV):
        print(f"{INFO_CSV} exists, not overwritten")
        return
    with open(INFO_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", INFO_CSV)


if __name__ == "__main__":
    t0 = time.time()
    sizes = list_repos()
    download(sizes)
    if "--no-info" not in sys.argv:
        dataset_info()
    print(f"wifo_setup.py done in {time.time() - t0:.0f} s")

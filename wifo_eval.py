"""Task 02, Part C: reusable WiFo evaluation with the noise added outside the model.

Same model, weights and masking as the official time-domain inference
(WiFo-Base, mask_strategy temporal, mask ratio 0.5, t_patch_size 4,
patch_size 4, pos_emb SinCos_3D), but the 20 dB noise is drawn here from a
recorded NumPy seed, so any other predictor can be given exactly the same
noisy history (see `load_clean` and `noisy_blocks`).

Run from the project root:
    python wifo_eval.py              all six test sets, one process per test set
    python wifo_eval.py --dataset D5 one test set in this process

Noise (WiFo's formula, model.py WiFo.forward): the CSI is held as a real array
x[n, c, t, a, k] (c = real/imag, t = time, a = antenna, k = subcarrier), and
    noisy = x + standard_normal * sqrt(mean(x**2) * 10**(-20/10)).
Difference from the official code, on purpose: the mean is taken over the whole
test set, not over the current batch, so the noise does not depend on the batch
size. The noise is drawn with numpy.random.default_rng(seed).standard_normal in
C order over x (sample by sample), so drawing it block by block gives the same
values as drawing it for the whole array at once (checked at start-up).

Errors, per sample, for the predicted (second) half of the time axis:
    NMSE = mean|pred - target|^2 / mean|target|^2
with target = noisy future (WiFo's metric) and target = clean future, over the
whole future block and for each future time step. Averages over samples are
means of the per-sample ratios, as in the official code (train.py Sample). The
per-sample files also hold the error and target powers per step, so pooled
ratios can be formed later.

Outputs (never overwritten; a finished test set is skipped on restart):
    results/wifo_eval_per_sample_<dataset>.csv
    results/wifo_eval_runs.csv           one row per finished test set
    results/wifo_eval_per_step.csv       dataset, future_step, target, nmse
    results/wifo_repro_nmse.csv          dataset, source, target, nmse, published
Progress: wifo_eval.log
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.abspath(__file__))
WIFO_SRC = os.path.join(ROOT, "external", "WiFo", "src")
WEIGHTS = os.path.join(ROOT, "models", "wifo", "wifo_base.pkl")
DATA_DIR = os.path.join(ROOT, "data", "wifo", "dataset")
RESULTS = os.path.join(ROOT, "results")
LOG = os.path.join(ROOT, "wifo_eval.log")
RUNS_CSV = os.path.join(RESULTS, "wifo_eval_runs.csv")
STEP_CSV = os.path.join(RESULTS, "wifo_eval_per_step.csv")
REPRO_CSV = os.path.join(RESULTS, "wifo_repro_nmse.csv")
OFFICIAL_CSV = os.path.join(RESULTS, "wifo_official_runs.csv")

ORDER = ["D5", "D3", "D1", "D17", "D2", "D18"]          # smallest file first
REPORT_ORDER = ["D1", "D2", "D3", "D5", "D17", "D18"]
PUBLISHED = {"D1": 0.082, "D2": 0.260, "D3": 0.016, "D5": 0.494, "D17": 0.305, "D18": 0.420}
NOISE_SEED = 20261207
SNR_DB = 20.0
MASK_RATIO = 0.5
T_PATCH = 4
PATCH = 4
BATCH = 16
THREADS = 1
# 1500 MB is the rule of the task text. On 2026-12-08, with the Task 01 job not running and on the
# user's instruction to try again, the remaining runs were started with WIFO_MIN_FREE_MB=600 and
# WIFO_GUARD_FREE_MB=100; the value in force is logged at the start of every run.
MIN_FREE_MB = float(os.environ.get("WIFO_MIN_FREE_MB", 1500.0))
GUARD_FREE_MB = float(os.environ.get("WIFO_GUARD_FREE_MB", 250.0))
GUARD_SECONDS = 20
READ_BLOCK = 100          # samples per HDF5 read


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free_mb():
    # available physical memory, the quantity Win32_OperatingSystem.FreePhysicalMemory reports
    return psutil.virtual_memory().available / 2**20


def per_sample_csv(dataset):
    return os.path.join(RESULTS, f"wifo_eval_per_sample_{dataset}.csv")


# ----------------------------------------------------------------------------
# data and noise: reusable by other predictors
# ----------------------------------------------------------------------------
def mat_path(dataset):
    return os.path.join(DATA_DIR, dataset, "X_test.mat")


def is_hdf5(path):
    with open(path, "rb") as f:
        head = f.read(128)
    if head.startswith(b"MATLAB 7.3"):
        return True
    if head.startswith(b"MATLAB 5.0"):
        return False
    raise RuntimeError(f"STOP: unknown file format: {path}")


def mat_v5_stream(path, name="X_val", piece=1 << 22):
    """Read one compressed complex double array from a MATLAB v5 file in pieces.

    Returns (dims, parts) where parts yields ("real" | "imag", float64 array)
    pieces in file order, which is MATLAB (column-major) order. Used for D17,
    the only one of the six test sets that is not a v7.3 (HDF5) file, so that
    the file is never held in memory several times over.
    """
    import struct
    import zlib
    f = open(path, "rb")
    head = f.read(128)
    if not head.startswith(b"MATLAB 5.0") or head[126:128] != b"IM":
        raise RuntimeError("STOP: not a little-endian MATLAB v5 file")
    dtype, remaining = struct.unpack("<II", f.read(8))
    if dtype != 15:
        raise RuntimeError("STOP: first element is not compressed")
    z = zlib.decompressobj()
    buf = bytearray()
    state = {"remaining": remaining}

    def read(k):
        while len(buf) < k:
            if state["remaining"] == 0:
                raise EOFError("unexpected end of the compressed element")
            raw = f.read(min(1 << 20, state["remaining"]))
            state["remaining"] -= len(raw)
            buf.extend(z.decompress(raw))
        out = bytes(buf[:k])
        del buf[:k]
        return out

    t, _ = struct.unpack("<II", read(8))
    if t != 14:
        raise RuntimeError("STOP: element is not a matrix")
    t, n = struct.unpack("<II", read(8))
    flags, _ = struct.unpack("<II", read(8))
    if t != 6 or n != 8 or (flags & 0xFF) != 6 or not (flags & 0x0800):
        raise RuntimeError("STOP: array is not complex double")
    t, n = struct.unpack("<II", read(8))
    if t != 5:
        raise RuntimeError("STOP: unexpected dimensions element")
    dims = struct.unpack(f"<{n // 4}i", read(n))
    read((-n) % 8)
    tag = read(8)
    first = struct.unpack("<I", tag[:4])[0]
    if first >> 16:                                   # small data element: name of at most 4 bytes
        got = tag[4:4 + (first >> 16)]
    else:
        n = struct.unpack("<I", tag[4:])[0]
        got = read(n)
        read((-n) % 8)
    if got.decode("ascii") != name:
        raise RuntimeError(f"STOP: first variable is {got!r}, expected {name}")
    total = int(np.prod(dims)) * 8

    def parts():
        try:
            for part in ("real", "imag"):
                t, n = struct.unpack("<II", read(8))
                if t != 9 or n != total:
                    raise RuntimeError("STOP: data is not stored as double")
                left = n
                while left:
                    k = min(piece, left)
                    yield part, np.frombuffer(read(k), dtype="<f8")
                    left -= k
                read((-n) % 8)
        finally:
            f.close()

    return dims, parts()


def check_mat_v5_stream():
    """The v5 reader must return what scipy.io.loadmat returns (small synthetic file)."""
    import tempfile
    import scipy.io
    rng = np.random.default_rng(5)                    # seed for the synthetic test array only
    a = rng.standard_normal((6, 4, 3, 5)) + 1j * rng.standard_normal((6, 4, 3, 5))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.mat")
        scipy.io.savemat(p, {"X_val": a}, do_compression=True)
        ref = scipy.io.loadmat(p)["X_val"]
        dims, parts = mat_v5_stream(p, piece=64)
        got = {"real": [], "imag": []}
        for part, arr in parts:
            got[part].append(arr)
        re = np.concatenate(got["real"]).reshape(dims, order="F")
        im = np.concatenate(got["imag"]).reshape(dims, order="F")
    if tuple(dims) != ref.shape or not np.array_equal(re, ref.real) or not np.array_equal(im, ref.imag):
        raise RuntimeError("STOP: MATLAB v5 reader disagrees with scipy.io.loadmat")


def dataset_shape(dataset):
    """(n_samples, T, antennas, subcarriers) without reading the data."""
    path = mat_path(dataset)
    if is_hdf5(path):
        import h5py
        with h5py.File(path, "r") as f:
            return tuple(reversed(f["X_val"].shape))
    dims, parts = mat_v5_stream(path)
    next(parts)                                        # start the reader so that close() releases the file
    parts.close()
    return tuple(dims)


def load_clean(dataset):
    """Clean test CSI of one test set; see load_clean_file."""
    return load_clean_file(mat_path(dataset))


def load_clean_file(path):
    """Clean test CSI as float32 x[n, 2, T, antennas, subcarriers] (real, imag).

    Same values and axis order as the official loader (hdf5storage.loadmat,
    then real and imaginary parts stacked on axis 1, then .float()), read in
    pieces so that the complex128 copy of the file is never held.
    Also returns mean(x**2), computed in float64 over the whole array.
    The WiFo loader uses this function when WIFO_LEAN_LOADER is set (see
    external/wifo_changes.patch); `python wifo_eval.py --check-loader D5`
    compares it with the unchanged official loader.
    """
    if not is_hdf5(path):
        check_mat_v5_stream()
        dims, parts = mat_v5_stream(path)
        n, t, a, k = dims
        x = np.empty((n, 2, t, a, k), dtype=np.float32)
        flat = np.empty(n * t * a * k, dtype=np.float32)
        sq, pos, current = 0.0, 0, "real"
        for part, arr in parts:
            if part != current:                        # real part complete
                x[:, 0] = flat.reshape(dims, order="F")
                pos, current = 0, part
            flat[pos:pos + arr.size] = arr
            sq += float(np.sum(flat[pos:pos + arr.size].astype(np.float64) ** 2))
            pos += arr.size
        x[:, 1] = flat.reshape(dims, order="F")
        return x, sq / x.size
    import h5py
    with h5py.File(path, "r") as f:
        ds = f["X_val"]                               # axes (subcarrier, antenna, T, n): reversed MATLAB order
        k, a, t, n = ds.shape
        x = np.empty((n, 2, t, a, k), dtype=np.float32)
        sq = 0.0
        for i in range(0, n, READ_BLOCK):
            blk = ds[..., i:i + READ_BLOCK]
            for c, name in enumerate(("real", "imag")):
                part = np.transpose(blk[name], (3, 2, 1, 0))      # -> (n, T, antenna, subcarrier), float64
                part32 = part.astype(np.float32)
                x[i:i + READ_BLOCK, c] = part32
                sq += float(np.sum(part32.astype(np.float64) ** 2))
    return x, sq / x.size


def noise_std(mean_square):
    return float(np.sqrt(mean_square * 10.0 ** (-SNR_DB / 10.0)))


def noisy_blocks(x, mean_square, seed, block):
    """Yield (start, clean_block, noisy_block) in sample order.

    The noise for sample n depends only on `seed` and n, not on `block`.
    """
    rng = np.random.default_rng(seed)
    std = np.float32(noise_std(mean_square))
    for i in range(0, x.shape[0], block):
        clean = x[i:i + block]
        noise = rng.standard_normal(size=clean.shape, dtype=np.float32) * std
        yield i, clean, clean + noise


def check_noise_blocking():
    """Block-wise drawing must equal drawing the whole array at once."""
    x = np.zeros((7, 2, 4, 3, 5), dtype=np.float32)
    whole = np.random.default_rng(123).standard_normal(size=x.shape, dtype=np.float32) * np.float32(noise_std(1.0))
    for block in (1, 3, 7):
        got = np.concatenate([nb for _, _, nb in noisy_blocks(x, 1.0, 123, block)])
        if not np.array_equal(got, whole):
            raise RuntimeError("STOP: block-wise noise differs from whole-array noise")


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def build_model():
    import torch
    torch.set_num_threads(THREADS)
    sys.path.insert(0, WIFO_SRC)
    from model import WiFo_model
    args = argparse.Namespace(size="base", t_patch_size=T_PATCH, patch_size=PATCH,
                              pos_emb="SinCos_3D", no_qkv_bias=0)
    model = WiFo_model(args=args)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    res = model.load_state_dict(state, strict=False)       # as in the official main.py
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    if missing:
        raise RuntimeError(f"STOP: model weights missing from the checkpoint: {missing}")
    # The official code never calls eval(); every dropout in the forward path has p = 0,
    # so train and eval mode give the same output. eval() is set here to make that explicit.
    model.eval()
    return model, missing, unexpected


def tokens_to_array(tokens, shape):
    """Inverse of WiFo.patchify for real token vectors [n, L, u*p*p*2] -> [n, 2, T, a, k].

    WiFo.patchify flattens each patch in the order (time, antenna, subcarrier,
    real/imag) and then calls the first half of that vector the "real part"
    and the second half the "imaginary part" of the training target; the
    network output uses the same layout. WiFo.unpatchify does not undo this
    (it is not used by the official inference), so the inverse is written
    here and checked against the input on every batch.
    """
    import torch
    n, _, T, A, K = shape
    t, a, k = T // T_PATCH, A // PATCH, K // PATCH
    x = tokens.reshape(n, t, a, k, T_PATCH, PATCH, PATCH, 2)
    x = torch.einsum("nthwupqc->nctuhpwq", x)
    return x.reshape(n, 2, T, A, K)


def predict(model, noisy):
    """WiFo.forward without its internal noise.

    Returns the prediction as a real array [n, 2, T, antennas, subcarriers]
    (the first half of the time axis is the model's reconstruction of the
    visible part and is not used), the raw output tokens, the mask and the
    token grid. Only the first (kept) half of the time axis reaches the
    encoder, so the output depends on the noisy history alone.
    """
    import torch
    scale = [1, 1, 1]
    latent, mask, ids_restore, input_size = model.forward_encoder(
        noisy, MASK_RATIO, "temporal", scale=scale)
    dec = model.forward_decoder(latent, ids_restore, "temporal", input_size=input_size, scale=scale)
    out = model.decoder_pred(dec)                           # [n, L, u*p*p*2], real
    target_tokens = model.patchify(noisy)                   # complex, WiFo's layout
    back = tokens_to_array(torch.cat([target_tokens.real, target_tokens.imag], dim=-1), noisy.shape)
    if not torch.equal(back, noisy):
        raise RuntimeError("STOP: tokens_to_array(patchify(x)) != x")
    return tokens_to_array(out, noisy.shape), out, mask, input_size


def official_forward_check(model, clean, torch_seed=0):
    """Largest difference between WiFo.forward (noise drawn inside the model)
    and `predict` given the same noise, on one batch. Also compares the
    official per-sample NMSE formula on tokens with the array-based one used
    here. The torch seed only serves this comparison; no result depends on it.
    """
    import torch
    imgs = torch.from_numpy(clean)
    torch.manual_seed(torch_seed)
    _, _, pred_c, target_c, mask = model(list(imgs.unsqueeze(1)), mask_ratio=MASK_RATIO, mask_strategy="temporal")
    torch.manual_seed(torch_seed)
    noise_power = torch.mean(imgs ** 2) * 10 ** (-SNR_DB / 10)
    noisy = imgs + torch.randn_like(imgs) * torch.sqrt(noise_power)
    pred, out, mask2, _ = predict(model, noisy)
    length = T_PATCH * PATCH ** 2
    d_pred = float(torch.max(torch.abs(torch.cat([pred_c.real, pred_c.imag], dim=-1) - out)))
    # official metric (train.py Sample)
    b = pred_c.shape[0]
    y_pred = pred_c[mask == 1].reshape(b, -1).numpy()
    y_tgt = target_c[mask == 1].reshape(b, -1).numpy()
    official = np.mean(np.abs(y_tgt - y_pred) ** 2, axis=1) / np.mean(np.abs(y_tgt) ** 2, axis=1)
    keep_t = int((clean.shape[2] // T_PATCH) * (1 - MASK_RATIO)) * T_PATCH
    e = ((pred[:, :, keep_t:] - noisy[:, :, keep_t:]).double() ** 2).mean(dim=(1, 2, 3, 4))
    p = (noisy[:, :, keep_t:].double() ** 2).mean(dim=(1, 2, 3, 4))
    d_nmse = float(np.max(np.abs(official - (e / p).numpy()) / official))
    return d_pred, d_nmse, bool(torch.equal(mask, mask2)), length


# ----------------------------------------------------------------------------
# one test set
# ----------------------------------------------------------------------------
def run_dataset(dataset, seed):
    import torch
    out_csv = per_sample_csv(dataset)
    if os.path.exists(out_csv):
        log(f"{dataset}: {os.path.basename(out_csv)} exists, nothing to do")
        return 0
    check_noise_blocking()
    t_start = time.time()
    proc = psutil.Process()
    n, T, A, K = dataset_shape(dataset)
    log(f"{dataset}: shape {n}x{T}x{A}x{K}, {n * T * A * K * 8 / 2**20:.0f} MB as float32, "
        f"{free_mb():.0f} MB free, seed {seed}, batch {BATCH}, threads {THREADS}")
    x, mean_sq = load_clean(dataset)
    std = noise_std(mean_sq)
    t_loaded = time.time()
    model, missing, unexpected = build_model()
    log(f"{dataset}: data read in {t_loaded - t_start:.0f} s; mean(x^2) {mean_sq:.6g}, noise std {std:.6g}; "
        f"missing_keys {missing}, unexpected_keys {unexpected}; torch threads {torch.get_num_threads()}")

    t_tok = T // T_PATCH
    keep_t = int(t_tok * (1 - MASK_RATIO)) * T_PATCH        # history length in time samples
    fut = T - keep_t
    cols = {name: [] for name in ("sample_power", "nmse_noisy", "nmse_clean")}
    per_step = {name: [] for name in ("err_noisy", "err_clean", "pow_noisy", "pow_clean")}
    with torch.inference_mode():
        d_pred, d_nmse, same_mask, _ = official_forward_check(model, x[:BATCH])
        log(f"{dataset}: check against WiFo.forward on the first {BATCH} samples: largest output difference "
            f"{d_pred:.3g}, largest relative NMSE difference {d_nmse:.3g}, same mask {same_mask}")
        if d_pred > 1e-4 or d_nmse > 1e-4 or not same_mask:
            raise RuntimeError("STOP: predict() does not reproduce WiFo.forward")
        t_inf = time.time()
        last_note = t_inf
        for i, clean, noisy in noisy_blocks(x, mean_sq, seed, BATCH):
            pred, _, mask, input_size = predict(model, torch.from_numpy(noisy))
            if i == 0:
                m = mask.reshape(-1, input_size[0], input_size[1] * input_size[2])
                if not (bool((m[:, :keep_t // T_PATCH] == 0).all()) and bool((m[:, keep_t // T_PATCH:] == 1).all())):
                    raise RuntimeError("STOP: the mask is not 'first half kept, second half predicted'")
            p = pred[:, :, keep_t:].numpy().astype(np.float64)                  # [b, 2, fut, A, K]
            # squared error and power per complex entry = sum over the real/imag axis
            e_n = ((p - noisy[:, :, keep_t:]) ** 2).sum(axis=1).mean(axis=(2, 3))    # [b, fut]
            e_c = ((p - clean[:, :, keep_t:]) ** 2).sum(axis=1).mean(axis=(2, 3))
            p_n = (noisy[:, :, keep_t:].astype(np.float64) ** 2).sum(axis=1).mean(axis=(2, 3))
            p_c = (clean[:, :, keep_t:].astype(np.float64) ** 2).sum(axis=1).mean(axis=(2, 3))
            per_step["err_noisy"].append(e_n)
            per_step["err_clean"].append(e_c)
            per_step["pow_noisy"].append(p_n)
            per_step["pow_clean"].append(p_c)
            cols["nmse_noisy"].append(e_n.mean(axis=1) / p_n.mean(axis=1))
            cols["nmse_clean"].append(e_c.mean(axis=1) / p_c.mean(axis=1))
            cols["sample_power"].append((clean.astype(np.float64) ** 2).mean(axis=(1, 2, 3, 4)))
            if time.time() - last_note >= 120:
                done = i + clean.shape[0]
                log(f"{dataset}: {done}/{n} samples, {(time.time() - t_inf) / done:.3f} s per sample, "
                    f"process {proc.memory_info().rss / 2**20:.0f} MB, system free {free_mb():.0f} MB")
                last_note = time.time()
    inf_seconds = time.time() - t_inf
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    per_step = {k: np.concatenate(v) for k, v in per_step.items()}
    nmse_step_noisy = per_step["err_noisy"] / per_step["pow_noisy"]             # [n, fut]
    nmse_step_clean = per_step["err_clean"] / per_step["pow_clean"]

    header = ["dataset", "sample", "noise_seed", "history_len", "future_len", "sample_power",
              "nmse_noisy", "nmse_clean"]
    for name in ("nmse_noisy", "nmse_clean", "err_noisy", "err_clean", "pow_noisy", "pow_clean"):
        header += [f"{name}_step{s + 1}" for s in range(fut)]
    tmp = out_csv + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for j in range(n):
            row = [dataset, j, seed, keep_t, fut, repr(float(cols["sample_power"][j])),
                   repr(float(cols["nmse_noisy"][j])), repr(float(cols["nmse_clean"][j]))]
            for arr in (nmse_step_noisy, nmse_step_clean, per_step["err_noisy"], per_step["err_clean"],
                        per_step["pow_noisy"], per_step["pow_clean"]):
                row += [repr(float(v)) for v in arr[j]]
            w.writerow(row)
    os.replace(tmp, out_csv)

    mem = proc.memory_info()
    peak_mb = getattr(mem, "peak_wset", mem.rss) / 2**20
    run_row = dict(dataset=dataset, noise_seed=seed, n_samples=n, T=T, n_antennas=A, n_subcarriers=K,
                   history_len=keep_t, future_len=fut, mean_square=repr(mean_sq), noise_std=repr(std),
                   nmse_noisy=repr(float(cols["nmse_noisy"].mean())),
                   nmse_clean=repr(float(cols["nmse_clean"].mean())),
                   batch_size=BATCH, threads=torch.get_num_threads(), device="cpu",
                   load_seconds=f"{t_loaded - t_start:.1f}", inference_seconds=f"{inf_seconds:.1f}",
                   total_seconds=f"{time.time() - t_start:.1f}", peak_rss_mb=f"{peak_mb:.0f}",
                   n_missing_keys=len(missing), n_unexpected_keys=len(unexpected),
                   official_forward_max_abs_diff=f"{d_pred:.3g}",
                   finished=f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    new = not os.path.exists(RUNS_CSV)
    with open(RUNS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(run_row.keys()))
        if new:
            w.writeheader()
        w.writerow(run_row)
    log(f"{dataset}: NMSE vs noisy future {run_row['nmse_noisy'][:8]}, vs clean future {run_row['nmse_clean'][:8]}; "
        f"inference {inf_seconds:.0f} s ({inf_seconds / n:.3f} s per sample), peak {peak_mb:.0f} MB")
    return 0


def check_loader(dataset):
    """Compare load_clean with the official WiFo loader (its unchanged branch) on one test set."""
    import torch
    torch.set_num_threads(THREADS)
    sys.path.insert(0, WIFO_SRC)
    os.environ.pop("WIFO_LEAN_LOADER", None)
    run_dir = os.path.join(ROOT, "data", "wifo", "run")      # the official loader reads ../dataset/<D>/X_test.mat
    os.makedirs(run_dir, exist_ok=True)
    os.chdir(run_dir)
    from DataLoader import data_load_single
    log(f"{dataset}: loader check, {free_mb():.0f} MB free")
    official = data_load_single(argparse.Namespace(batch_size=BATCH), dataset).dataset.X_train
    mine, mean_sq = load_clean(dataset)
    same = tuple(official.shape) == mine.shape and official.dtype == torch.float32 and         bool(torch.equal(official, torch.from_numpy(mine)))
    log(f"{dataset}: official loader tensor {tuple(official.shape)} {official.dtype}; load_clean {mine.shape} "
        f"{mine.dtype}; identical: {same}; mean(x^2) {mean_sq:.6g}; "
        f"peak {getattr(psutil.Process().memory_info(), 'peak_wset', 0) / 2**20:.0f} MB")
    return 0 if same else 1


# ----------------------------------------------------------------------------
# all test sets, then the summary files
# ----------------------------------------------------------------------------
def wait_for_memory():
    t0, last_note, low = time.time(), 0.0, None
    while True:
        m = free_mb()
        if m >= MIN_FREE_MB:
            time.sleep(10)                                   # ask twice, 10 s apart
            m = free_mb()
            if m >= MIN_FREE_MB:
                return time.time() - t0, m
        low = m if low is None else min(low, m)
        if time.time() - last_note >= 600:
            log(f"waiting for memory: {m:.0f} MB free, need {MIN_FREE_MB:.0f} MB "
                f"(waited {(time.time() - t0) / 60:.0f} min, lowest seen {low:.0f} MB)")
            last_note = time.time()
        time.sleep(30)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_summaries():
    runs = {r["dataset"]: r for r in read_rows(RUNS_CSV)}
    official = {r["dataset"]: r for r in read_rows(OFFICIAL_CSV)} if os.path.exists(OFFICIAL_CSV) else {}
    step_rows, repro_rows = [], []
    print("\ndataset  official  wifo_eval(noisy)  wifo_eval(clean)  published  |eval-official|  tolerance  agrees")
    all_ok = True
    for d in REPORT_ORDER:
        rows = read_rows(per_sample_csv(d))
        fut = int(rows[0]["future_len"])
        for target in ("noisy", "clean"):
            for s in range(1, fut + 1):
                v = np.mean([float(r[f"nmse_{target}_step{s}"]) for r in rows])
                step_rows.append(dict(dataset=d, future_step=s, target=target, nmse=repr(float(v))))
        e_noisy = float(np.mean([float(r["nmse_noisy"]) for r in rows]))
        e_clean = float(np.mean([float(r["nmse_clean"]) for r in rows]))
        if abs(e_noisy - float(runs[d]["nmse_noisy"])) > 1e-9:
            raise RuntimeError(f"STOP: {d} per-sample file and runs file disagree")
        if d in official:
            off = float(official[d]["nmse"])
            repro_rows.append(dict(dataset=d, source="official", target="noisy", nmse=repr(off), published=PUBLISHED[d]))
            tol = max(0.10 * off, 0.01)
            ok = abs(e_noisy - off) <= tol
            all_ok &= ok
            print(f"{d:7s}  {off:8.4f}  {e_noisy:16.4f}  {e_clean:16.4f}  {PUBLISHED[d]:9.3f}  "
                  f"{abs(e_noisy - off):15.4f}  {tol:9.4f}  {'yes' if ok else 'NO'}")
        else:
            all_ok = False
            print(f"{d:7s}  {'missing':>8s}  {e_noisy:16.4f}  {e_clean:16.4f}  {PUBLISHED[d]:9.3f}")
        repro_rows.append(dict(dataset=d, source="wifo_eval", target="noisy", nmse=repr(e_noisy), published=PUBLISHED[d]))
        repro_rows.append(dict(dataset=d, source="wifo_eval", target="clean", nmse=repr(e_clean), published=""))
    for path, rows in ((STEP_CSV, step_rows), (REPRO_CSV, repro_rows)):
        if os.path.exists(path):
            print(f"{path} exists, not overwritten")
            continue
        if path == REPRO_CSV and len(official) < len(REPORT_ORDER):
            print(f"{path} not written: official results are incomplete")
            continue
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)
    return all_ok


def main_all(seed, only=None):
    for d in ORDER:
        if only and d not in only:
            continue
        if os.path.exists(per_sample_csv(d)):
            log(f"{d}: already done, skipped")
            continue
        while True:
            waited, free = wait_for_memory()
            log(f"{d}: starting, {free:.0f} MB free (waited {waited / 60:.1f} min, "
                f"start threshold {MIN_FREE_MB:.0f} MB, guard {GUARD_FREE_MB:.0f} MB)")
            child = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--dataset", d,
                                      "--seed", str(seed)], cwd=ROOT)
            # Added after the restart of 2026-12-08 03:29: stop the own child process when available
            # memory stays under GUARD_FREE_MB for GUARD_SECONDS, then wait and redo the test set.
            low_since, stopped = None, False
            while child.poll() is None:
                m = free_mb()
                low_since = (low_since or time.time()) if m < GUARD_FREE_MB else None
                if low_since and time.time() - low_since >= GUARD_SECONDS:
                    child.kill()              # only the child started above
                    child.wait()
                    stopped = True
                    log(f"{d}: stopped own run (pid {child.pid}): system free {m:.0f} MB, under "
                        f"{GUARD_FREE_MB:.0f} MB for {GUARD_SECONDS} s; will wait for memory and redo it")
                    break
                time.sleep(1.0)
            if not stopped:
                break
            time.sleep(60)
        rc = child.returncode
        if rc != 0:
            log(f"STOP: {d} failed with exit code {rc}")
            return 1
    if not all(os.path.exists(per_sample_csv(d)) for d in ORDER):
        log("not all six test sets are done yet; summary files not written")
        return 0
    ok = write_summaries()
    log("wifo_eval finished; agreement with the official runs: " + ("all within tolerance" if ok else "NOT all within tolerance"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--seed", type=int, default=NOISE_SEED)
    ap.add_argument("--summaries-only", action="store_true")
    ap.add_argument("--check-loader", default=None, metavar="DATASET")
    ap.add_argument("--only", default=None, help="comma-separated test sets, e.g. D5,D3")
    a = ap.parse_args()
    if a.check_loader:
        wait_for_memory()
        sys.exit(check_loader(a.check_loader))
    if a.summaries_only:
        sys.exit(0 if write_summaries() else 1)
    only = a.only.split(",") if a.only else None
    sys.exit(run_dataset(a.dataset, a.seed) if a.dataset else main_all(a.seed, only))

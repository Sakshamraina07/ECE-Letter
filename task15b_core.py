"""Task 15: the functions behind kaggle/task15b_kaggle.ipynb (WiFo-2 on the project's protocol). Imported by the notebook, by the laptop
dry run (kaggle/run_task15b_locally.py) and by task15_summary_tables.py. Nothing here runs a model on import.

Sections
  A  reading a torch test file by HTTP range requests or from disk (first n samples, no pickle is executed)
  B  noise of the WiFo study (wifo_eval.noisy_blocks, history and future in one stream) and the per-sample variant
  C  predictors: hold and joint AR (baselines_wifo), WiFo-2 and WiFo (first model) behind one call
  D  blend of joint AR and a model (sums of products, one real weight per step), as in the Task 11 notebook (U5) and Task 12
  E  link-level metrics (maximum-ratio transmission from the predicted channel)
  F  one cell: everything that is computed for one set at one SNR and prediction ratio
  G  the official-code path of WiFo-2 (noise inside the model, batch of 16, seed 100) with our prediction wrapper
  H  bootstrap helpers and set-level tables (shared with the offline summary)

Conventions (unchanged from Tasks 02-12): NMSE per sample and step = error / power of the clean future, error and power averaged over antennas
and subcarriers (baselines_wifo.score); overall = mean error over steps / mean power over steps; set value = mean over samples of the per-sample
ratios, then 10 log10. Samples 1..n_sel select (order p of joint AR, blend weights), the rest report.
"""
import contextlib
import hashlib
import io
import math
import os
import pickle
import struct
import sys
import time
import urllib.request

import numpy as np

import baselines_wifo as bw
import wifo_eval as we

N_BOOT, BOOT_SEED = 2000, 1234
BLOCK_LEN = 50                                    # circular block bootstrap, offline summary
GAMMAS_DB = (0.0, 10.0, 20.0)                     # transmit SNR of the rate, dB; 10 dB is the primary one
GAMMA_PRIMARY = 10.0
W2_SETS = ["D17", "D18", "D19", "RM_070703", "RM_070704", "O1drone", "SionnaRT15"]
PAPER_NAME = {"D17": "QC17", "D18": "QC18", "D19": "QC19", "RM_070703": "RMC8", "RM_070704": "RMC9", "O1drone": "DEC3",
              "SionnaRT15": "RTC3"}
LINK_METHODS = ["hold", "ar_sel", "ar_half", "model", "blend_fit"]
STAT_COMMON = ("WW", "Wy_noisy", "Wy_clean", "yy_noisy", "yy_clean")
STAT_AR = ("AA", "AW", "Ay_noisy", "Ay_clean")
STAT_FIELDS = ("AA", "WW", "AW", "Ay_noisy", "Wy_noisy", "yy_noisy", "Ay_clean", "Wy_clean", "yy_clean")


def log_default(msg):
    print(msg, flush=True)


# ============================================================================================ A. test files
class FileFetcher:
    kind = "file"

    def __init__(self, path):
        self.path, self.size, self.bytes_read = path, os.path.getsize(path), 0

    def read(self, start, length):
        length = max(0, min(length, self.size - start))
        with open(self.path, "rb") as f:
            f.seek(start)
            b = f.read(length)
        self.bytes_read += len(b)
        return b


class HttpFetcher:
    """Range requests on one URL. `budget` (bytes) is a hard limit on what this object may transfer."""
    kind = "http"
    CHUNK = 8 << 20

    def __init__(self, url, budget=None, agent="wireless-tsfm-research"):
        self.url, self.budget, self.agent, self.bytes_read = url, budget, agent, 0
        body, total = self._get(0, 1)
        if total is None:
            raise RuntimeError("STOP: the server did not report the file size (no Content-Range) for " + url)
        self.size = total

    def _get(self, start, length):
        last = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": self.agent,
                                                                 "Range": "bytes=%d-%d" % (start, start + length - 1)})
                with urllib.request.urlopen(req, timeout=120) as r:
                    body = r.read(length + 1)
                    cr = r.headers.get("Content-Range", "")
                if len(body) > length:
                    raise RuntimeError("STOP: the server ignored the Range header (it sent more than %d bytes) for %s" % (length, self.url))
                total = int(cr.split("/")[-1]) if "/" in cr else None
                return body, total
            except RuntimeError:
                raise
            except Exception as e:                                  # network trouble: retry
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("STOP: range request failed after 4 attempts (%s): %s" % (type(last).__name__, last))

    def read(self, start, length):
        length = max(0, min(length, self.size - start))
        out, pos = [], start
        while pos < start + length:
            step = min(self.CHUNK, start + length - pos)
            if self.budget is not None and self.bytes_read + step > self.budget:
                raise RuntimeError("STOP: range reads of %s would exceed the budget of %d bytes" % (self.url, self.budget))
            body, _ = self._get(pos, step)
            if len(body) != step:
                raise RuntimeError("STOP: short range response (%d of %d bytes) for %s" % (len(body), step, self.url))
            out.append(body)
            self.bytes_read += step
            pos += step
        return b"".join(out)


class _Marker:
    def __init__(self, kind, *a):
        self.kind, self.a = kind, a

    def __call__(self, *a):
        return _Marker(self.kind + "()", *a)


class _SafeUnpickler(pickle.Unpickler):
    """Every global becomes an inert marker: nothing in the file can be called."""

    def find_class(self, module, name):
        return _Marker("%s.%s" % (module, name))

    def persistent_load(self, pid):
        return _Marker("storage", *pid)


def _zip_members(tail, total):
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("STOP: no end-of-central-directory record in the last bytes of the file")
    (_, _, _, _, n_ent, cd_size, cd_off, _) = struct.unpack("<4sHHHHIIH", tail[i:i + 22])
    base = total - len(tail)
    if cd_off == 0xFFFFFFFF or n_ent == 0xFFFF or cd_size == 0xFFFFFFFF:
        j = tail.rfind(b"PK\x06\x07")
        (_, _, eocd64_off, _) = struct.unpack("<4sIQI", tail[j:j + 20])
        k = eocd64_off - base
        (_, _, _, _, _, _, n_ent, _, cd_size, cd_off) = struct.unpack("<4sQHHIIQQQQ", tail[k:k + 56])
    p = cd_off - base
    if p < 0:
        raise RuntimeError("STOP: the central directory is not inside the bytes read")
    out = []
    for _ in range(n_ent):
        (sig, _, _, flag, comp, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, lho) = struct.unpack("<4sHHHHHHIIIHHHHHII", tail[p:p + 46])
        if sig != b"PK\x01\x02":
            raise RuntimeError("STOP: bad central directory entry")
        name = tail[p + 46:p + 46 + nlen].decode()
        extra = tail[p + 46 + nlen:p + 46 + nlen + elen]
        if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            q = 0
            while q + 4 <= len(extra):
                hid, sz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals = list(struct.unpack("<" + "Q" * (sz // 8), extra[q + 4:q + 4 + sz]))
                    if usize == 0xFFFFFFFF:
                        usize = vals.pop(0)
                    if csize == 0xFFFFFFFF:
                        csize = vals.pop(0)
                    if lho == 0xFFFFFFFF:
                        lho = vals.pop(0)
                q += 4 + sz
        out.append(dict(name=name, comp=comp, csize=csize, usize=usize, lho=lho))
        p += 46 + nlen + elen + clen
    return out


def _member_data_start(fetcher, m):
    head = fetcher.read(m["lho"], 30)
    (_, _, _, _, _, _, _, _, _, nlen, elen) = struct.unpack("<4sHHHHHIIIHH", head[:30])
    return m["lho"] + 30 + nlen + elen


def read_pt_header(fetcher):
    """Shape and byte position of the tensor in a torch .pt file that holds one bare float32 tensor (as the WiFo-2 test files do).
    Reads the zip directory and the small data.pkl only; data.pkl is decoded with a restricted unpickler."""
    total = fetcher.size
    tail = fetcher.read(total - min(total, 65536), min(total, 65536))
    mem = _zip_members(tail, total)
    pk = [m for m in mem if m["name"].endswith("data.pkl")]
    if len(pk) != 1:
        raise RuntimeError("STOP: expected one data.pkl member, found %s" % [m["name"] for m in mem])
    if pk[0]["comp"] != 0:
        raise RuntimeError("STOP: data.pkl is compressed")
    blob = fetcher.read(_member_data_start(fetcher, pk[0]), pk[0]["csize"])
    obj = _SafeUnpickler(io.BytesIO(blob)).load()
    if not isinstance(obj, _Marker) or "rebuild_tensor" not in obj.kind:
        raise RuntimeError("STOP: the file does not hold one bare tensor: %s" % getattr(obj, "kind", type(obj)))
    storage, offset, size, stride = obj.a[0], obj.a[1], tuple(obj.a[2]), tuple(obj.a[3])
    st_type, key, numel = storage.a[1].kind, storage.a[2], storage.a[4]
    if st_type != "torch.FloatStorage":
        raise RuntimeError("STOP: storage type %s, expected torch.FloatStorage" % st_type)
    data = [m for m in mem if m["name"].endswith("/data/" + str(key))]
    if len(data) != 1 or data[0]["comp"] != 0:
        raise RuntimeError("STOP: the tensor storage member is missing or compressed")
    contiguous = tuple(int(np.prod(size[k + 1:])) for k in range(len(size))) == stride
    prod = int(np.prod(size))
    if offset != 0 or not contiguous or prod != numel or data[0]["csize"] != 4 * numel:
        raise RuntimeError("STOP: unexpected tensor layout (offset %s, stride %s, shape %s, numel %s, storage bytes %s)"
                           % (offset, stride, size, numel, data[0]["csize"]))
    return dict(shape=size, data_start=_member_data_start(fetcher, data[0]), numel=numel, file_bytes=total)


def read_pt_samples(fetcher, hdr, i0, i1):
    """Samples i0..i1-1 of the tensor as float32 [i1-i0, ...]; the samples are contiguous in the file (C order)."""
    n = hdr["shape"][0]
    if not (0 <= i0 <= i1 <= n):
        raise RuntimeError("STOP: samples %d..%d are outside the %d of the file" % (i0, i1, n))
    per = int(np.prod(hdr["shape"][1:])) * 4
    raw = fetcher.read(hdr["data_start"] + i0 * per, (i1 - i0) * per)
    if len(raw) != (i1 - i0) * per:
        raise RuntimeError("STOP: short read of the tensor data")
    return np.frombuffer(raw, dtype="<f4").reshape((i1 - i0,) + tuple(hdr["shape"][1:])).copy()


def sha256_file(path, piece=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(piece)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download(url, dest, want_bytes, want_sha, agent="wireless-tsfm-research", log=log_default):
    """Download url to dest unless dest is already the expected file; check size and sha256 (stop on a difference)."""
    if os.path.exists(dest) and os.path.getsize(dest) == want_bytes and sha256_file(dest) == want_sha:
        return "present"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp, last = dest + ".part", None
    for attempt in range(4):
        try:
            h, n, t0 = hashlib.sha256(), 0, time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    n += len(b)
            if n != want_bytes or h.hexdigest() != want_sha:
                raise RuntimeError("content differs: %s: %d bytes, sha256 %s; expected %d bytes, sha256 %s"
                                   % (url, n, h.hexdigest(), want_bytes, want_sha))
            os.replace(tmp, dest)
            log("downloaded %s (%.1f MB) in %.0f s" % (os.path.basename(dest), n / 1e6, time.time() - t0))
            return "downloaded"
        except RuntimeError as e:
            if str(e).startswith("content differs"):
                raise RuntimeError("STOP: " + str(e))
            last = e
        except Exception as e:
            last = e
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("STOP: download of %s failed after 4 attempts: %s: %s" % (url, type(last).__name__, last))


# ============================================================================================ B. noise
def mean_square(x, piece=256):
    """mean(x**2) over the whole array, float64 accumulation (the power reference of the dataset-level noise)."""
    s = 0.0
    for i in range(0, x.shape[0], piece):
        s += float(np.sum(x[i:i + piece].astype(np.float64) ** 2))
    return s / x.size


def noise_std_snr(ms, snr_db):
    """Same formula as wifo_eval.noise_std, with the SNR as an argument."""
    return float(np.sqrt(ms * 10.0 ** (-snr_db / 10.0)))


def noisy_stream(x, ms, seed, block, snr_db, mode="dataset"):
    """Yield (start, clean block, noisy block, noise block) in sample order.

    mode "dataset": exactly wifo_eval.noisy_blocks (noise std from the mean square of the whole test set, standard normal draws from
    numpy default_rng(seed) in blocks of `block` samples; the noise of sample n does not depend on the block size), at any SNR.
    mode "sample": the same standard normal draws, scaled to each sample's own mean power (over all of its 2 x T x A x K entries),
    so every sample has the nominal SNR."""
    rng = np.random.default_rng(seed)
    std = np.float32(noise_std_snr(ms, snr_db))
    for i in range(0, x.shape[0], block):
        clean = x[i:i + block]
        z = rng.standard_normal(size=clean.shape, dtype=np.float32)
        if mode == "dataset":
            noise = z * std
        elif mode == "sample":
            pw = np.mean(clean.astype(np.float64) ** 2, axis=(1, 2, 3, 4))
            s = np.sqrt(pw * 10.0 ** (-snr_db / 10.0)).astype(np.float32)
            noise = z * s[:, None, None, None, None]
        else:
            raise RuntimeError("STOP: noise mode %r" % mode)
        yield i, clean, clean + noise, noise


def noise_check():
    """The dataset-level stream must equal wifo_eval.noisy_blocks bit for bit at 20 dB and, with wifo_eval.SNR_DB set to 10 for the
    comparison, at 10 dB. Returns the number of values compared."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((7, 2, 4, 3, 5)).astype(np.float32)
    ms, n = mean_square(x), 0
    old = we.SNR_DB
    try:
        for snr in (20.0, 10.0):
            we.SNR_DB = snr
            ref = np.concatenate([nb for _, _, nb in we.noisy_blocks(x, ms, we.NOISE_SEED, 3)])
            for block in (1, 3, 7):
                got = np.concatenate([nb for _, _, nb, _ in noisy_stream(x, ms, we.NOISE_SEED, block, snr)])
                if not np.array_equal(got, ref):
                    raise RuntimeError("STOP: noisy_stream differs from wifo_eval.noisy_blocks at %g dB (block %d)" % (snr, block))
                n += got.size
    finally:
        we.SNR_DB = old
    return n


# ============================================================================================ C. predictors
def hist_len(T, ratio):
    """Observed time samples: the first int((T / 4) * (1 - ratio)) patches of 4 (the 'temporal' mask of WiFo and WiFo-2)."""
    return int(T // 4 * (1 - ratio)) * 4


def import_isolated(src_dir, module="model"):
    """Import `module` from src_dir without leaving WiFo / WiFo-2 modules behind in sys.modules (both repositories use the file names
    model.py, Embed.py, mask_strategy.py, DataLoader.py, utils.py)."""
    names = ("model", "Embed", "mask_strategy", "DataLoader", "utils", "train", "inference", "main")
    for n in names:
        sys.modules.pop(n, None)
    sys.path.insert(0, src_dir)
    try:
        mod = __import__(module)
    finally:
        sys.path.remove(src_dir)
        for n in names:
            sys.modules.pop(n, None)
    return mod


W2_ARG_SIZE = {"tiny": "tinypro", "little": "littlepro", "small": "smallpro", "base": "basepro1"}


def setup_seed(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_wifo2(src_dir, ckpt_path, size, device, expect_params=None, seed=None):
    """WiFo-2 (repository code in src_dir, dense, --MoE False) with the released weights; weights_only=True, strict=False as in main.py,
    but missing or unexpected keys stop the run. With `seed`, the global RNG is seeded first (the order of main.py)."""
    import argparse
    import torch
    if seed is not None:
        setup_seed(seed)
    mod = import_isolated(src_dir)
    args = argparse.Namespace(size=W2_ARG_SIZE[size], MoE=False, t_patch_size=4, patch_size=4, pos_emb="SinCos_3D", no_qkv_bias=0,
                              device_id="0")
    model = mod.WiFo2_model(args=args)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError("STOP: WiFo-2 checkpoint %s: missing keys %s, unexpected keys %s" % (ckpt_path, res.missing_keys, res.unexpected_keys))
    n = int(sum(p.numel() for p in model.parameters()))
    if expect_params is not None and n != expect_params:
        raise RuntimeError("STOP: WiFo-2 %s has %d parameters, expected %d" % (size, n, expect_params))
    return model.to(device).eval(), n


FORCE_BF16 = 0           # laptop dry run only (TASK15_FORCE_BF16 with TASK15_LAPTOP=1, set by the notebook): 1 = CPU bf16 autocast, 2 = + einsum as CUDA does


def autocast_ctx(device, enabled=True):
    """The official runner: bf16 autocast on CUDA, nothing on the CPU. enabled=False gives no autocast on any device (the fp32 comparison of
    U0). In the laptop dry run FORCE_BF16 makes the CPU use bf16 autocast as well (task15b_bf16_force)."""
    import torch
    if not enabled:
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if FORCE_BF16:
        import task15b_bf16_force as force
        return force.forced_bf16(FORCE_BF16)
    return contextlib.nullcontext()


def to_numpy32(t):
    """The only way a WiFo-2 tensor becomes a numpy array: converted to float32 INSIDE torch (a dtype conversion that no autocast rule touches),
    outside autocast, then moved to the CPU. numpy cannot hold bfloat16 (CUDA autocast makes einsum and linear outputs bfloat16)."""
    import torch
    with torch.autocast(device_type=t.device.type, enabled=False):
        return t.detach().to(torch.float32).cpu().numpy()


def tokens_to_tensor(out, shape):
    """WiFo-2 decoder output [n, L, 2*Len] (layout o, u, p, q: real part first) -> float32 torch tensor [n, 2, T, A, K] on the same device;
    inverse of the token layout of WiFo2.patchify (t, h, w order of the tokens). No einsum (CUDA autocast lowers its precision): reshape and
    permute only, and the result is float32 whatever the dtype of `out` and whatever autocast region the caller is in."""
    import torch
    n, _, T, A, K = shape
    t, h, w = T // 4, A // 4, K // 4
    with torch.autocast(device_type=out.device.type, enabled=False):
        y = out.to(torch.float32).reshape(n, t, h, w, 2, 4, 4, 4)                  # n t h w | o u p q
        y = y.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(n, 2, T, A, K)               # n o | t u | h p | w q
        return y.to(torch.float32)


def tokens_to_array(out, shape):
    """tokens_to_tensor, as float32 numpy [n, 2, T, A, K]."""
    return to_numpy32(tokens_to_tensor(out, shape))


def wifo2_forward_tokens(model, x, ratio, dataset="x", seed=100):
    """WiFo-2 on a noisy tensor x [n, 2, T, A, K] (torch, on the model's device); the caller sets autocast and inference mode.
    Same calls as WiFo2.forward without its noise line. Returns (decoder output tokens [n, L, 2*Len] in the dtype the model gives (bfloat16 under
    CUDA autocast), token mask [n, L])."""
    latent, mask, ids_restore, input_size, _ = model.forward_encoder(x, ratio, "temporal", seed=seed, data=dataset, scale=[1, 1, 1])
    dec, _ = model.forward_decoder(latent, ids_restore, "temporal", input_size=input_size, data=dataset, scale=[1, 1, 1], mask=mask)
    return model.decoder_pred(dec), mask


def wifo2_forward_t(model, x, ratio, dataset="x", seed=100):
    """As wifo2_forward_tokens, then the tokens as a float32 torch tensor [n, 2, T, A, K] (still on the model's device; no numpy here)."""
    out, mask = wifo2_forward_tokens(model, x, ratio, dataset, seed)
    return tokens_to_tensor(out, tuple(x.shape)), mask


def wifo2_predict_fn(model, device, ratio, T, dataset="x", seed=100):
    """noisy numpy block [b, 2, T, A, K] -> prediction of the future steps, float32 numpy [b, 2, fut, A, K]."""
    import torch
    L = hist_len(T, ratio)
    state = {"mask_checked": False}

    def f(noisy):
        x = torch.from_numpy(np.ascontiguousarray(noisy)).to(device)
        with torch.inference_mode(), autocast_ctx(device):
            pred, mask = wifo2_forward_t(model, x, ratio, dataset, seed)
        pred = to_numpy32(pred)                                        # outside autocast; float32 inside torch first
        if not state["mask_checked"]:                                  # the hidden tokens are the future time patches, the same for all samples
            t = T // 4
            mk = to_numpy32(mask).reshape(x.shape[0], t, -1)
            hidden = [k for k in range(t) if mk[0, k].min() == 1]
            if mk.min(axis=(0, 2)).tolist() != mk.max(axis=(0, 2)).tolist() or hidden != list(range(L // 4, t)):
                raise RuntimeError("STOP: the temporal mask hides time patches %s, expected %s" % (hidden, list(range(L // 4, t))))
            state["mask_checked"] = True
        return pred[:, :, L:]
    return f


def bf16_selftest(model, device, ratio=0.25, T=16, A=4, K=64, n=4, seed=7):
    """Before any unit: WiFo-2 on a few random samples through the notebook's own path, with autocast as the notebook uses it and with autocast
    off. The result must be float32 numpy and finite. Returns what dtype each stage had (information for the log: on a GPU this shows where the
    bfloat16 is) and how far the autocast prediction is from the float32 one (relative, information only)."""
    import torch
    x = torch.from_numpy(np.random.default_rng(seed).standard_normal((n, 2, T, A, K)).astype(np.float32)).to(device)
    seen = {}
    res = {}
    for name, on in (("autocast", True), ("fp32", False)):
        with torch.inference_mode(), autocast_ctx(device, enabled=on):
            out, mask = wifo2_forward_tokens(model, x, ratio, "x", 100)
            seen[name + "_decoder_tokens"] = str(out.dtype).replace("torch.", "")
            pred, _ = wifo2_forward_t(model, x, ratio, "x", 100)
            seen[name + "_tensor"] = str(pred.dtype).replace("torch.", "")
            tgt = model.patchify(x)
            seen[name + "_patchify_target"] = str(tgt.dtype).replace("torch.", "")
        arr = to_numpy32(pred)
        if arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise RuntimeError("STOP: the WiFo-2 prediction (%s) is %s, finite %s: expected finite float32 numpy" % (name, arr.dtype, bool(np.isfinite(arr).all())))
        res[name] = arr
    L = hist_len(T, ratio)
    a, b = res["autocast"][:, :, L:].astype(np.float64), res["fp32"][:, :, L:].astype(np.float64)
    seen["rel_diff_autocast_vs_fp32"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return seen


def wifo1_predict_fn(model, device, ratio, T):
    """WiFo (first model, project wrapper wifo_eval.predict) at the given mask ratio; checks once that the hidden tokens are the future
    time patches."""
    import torch
    L = hist_len(T, ratio)
    state = {"mask_checked": False}

    def f(noisy):
        old = we.MASK_RATIO
        we.MASK_RATIO = ratio
        try:
            with torch.inference_mode():
                pred, _, mask, _ = we.predict(model, torch.from_numpy(np.ascontiguousarray(noisy)).to(device))
        finally:
            we.MASK_RATIO = old
        if not state["mask_checked"]:
            t = T // 4
            mk = mask.reshape(mask.shape[0], t, -1).float().cpu().numpy()
            hidden = [k for k in range(t) if mk[0, k].min() == 1]
            if mk.min(axis=(0, 2)).tolist() != mk.max(axis=(0, 2)).tolist() or hidden != list(range(L // 4, t)):
                raise RuntimeError("STOP: the temporal mask of WiFo at ratio %g hides time patches %s, expected %s" % (ratio, hidden, list(range(L // 4, t))))
            state["mask_checked"] = True
        return pred[:, :, L:].float().cpu().numpy()
    return f


# ============================================================================================ D. blend
def _z(x):
    x = np.asarray(x, dtype=np.float64)
    return x[:, 0] + 1j * x[:, 1]                                              # [b, fut, A, K]


def stats_common(pw, cf, nf):
    """Per sample and step (means over antennas and subcarriers): |W|^2, conj(W) y, |y|^2 for the noisy and the clean future."""
    w = _z(pw)
    out = {"WW": (w.real ** 2 + w.imag ** 2).mean(axis=(2, 3))}
    for t, f in (("noisy", nf), ("clean", cf)):
        y = _z(f)
        out["Wy_" + t] = (np.conj(w) * y).mean(axis=(2, 3))
        out["yy_" + t] = (y.real ** 2 + y.imag ** 2).mean(axis=(2, 3))
    return out


def stats_ar(pa, pw, cf, nf):
    a, w = _z(pa), _z(pw)
    out = {"AA": (a.real ** 2 + a.imag ** 2).mean(axis=(2, 3)), "AW": (np.conj(a) * w).mean(axis=(2, 3))}
    for t, f in (("noisy", nf), ("clean", cf)):
        out["Ay_" + t] = (np.conj(a) * _z(f)).mean(axis=(2, 3))
    return out


def fit_weight(st, n_fit, tgt="noisy"):
    """Per step the real weight w in [0, 1] that minimises sum |y - w A - (1 - w) W|^2 over the first n_fit samples (against the noisy
    future, as in Tasks 11 and 12); a step where A and W coincide gets 0."""
    sl = slice(0, n_fit)
    s = {f: st[f][sl].sum(axis=0) for f in ("AA", "WW", "AW", "Ay_" + tgt, "Wy_" + tgt)}
    num = np.real(s["Ay_" + tgt] - s["AW"] - s["Wy_" + tgt]) + s["WW"]
    den = s["AA"] - 2.0 * np.real(s["AW"]) + s["WW"]
    ok = den > 0
    return np.clip(np.where(ok, num / np.where(ok, den, 1.0), 0.0), 0.0, 1.0)


def blend_err(st, tgt, w, sl=slice(None)):
    """Per-sample error [n, fut] of w A + (1 - w) W against the future of target tgt, from the sums of products (w real, [fut])."""
    a = np.asarray(w, dtype=np.float64)[None, :]
    b = 1.0 - a
    AA, WW, AW = st["AA"][sl], st["WW"][sl], st["AW"][sl]
    Ay, Wy, yy = st["Ay_" + tgt][sl], st["Wy_" + tgt][sl], st["yy_" + tgt][sl]
    return yy - 2.0 * np.real(a * Ay + b * Wy) + a ** 2 * AA + b ** 2 * WW + 2.0 * a * b * np.real(AW)


def merge_stats(common, arst):
    out = dict(common)
    out.update(arst)
    return out


# ============================================================================================ E. link-level metrics
def link_metrics(h, hh, gammas_db=GAMMAS_DB):
    """Maximum-ratio transmission from the predicted channel. h, hh: [b, 2, fut, A, K] (true and predicted antenna vectors per step and
    subcarrier). Per sample and step (mean over subcarriers) returns:
      rho         |h^H hh|^2 / (||h||^2 ||hh||^2)                      beamforming gain relative to perfect CSI
      frac_lt_half  share of subcarriers with rho < 0.5
      rate_g<dB>  log2(1 + gamma |h^H w|^2), w = hh / ||hh||, channel scaled to unit mean power per antenna and subcarrier (the sample's
                  clean future power)
      perfect_g<dB>  log2(1 + gamma ||h||^2)   rate with perfect CSI"""
    zh, zp = _z(h), _z(hh)
    ip = np.einsum("btak,btak->btk", zh.conj(), zp)                           # h^H hh
    nh = (zh.real ** 2 + zh.imag ** 2).sum(axis=2)                           # ||h||^2   [b, fut, K]
    npp = (zp.real ** 2 + zp.imag ** 2).sum(axis=2)
    num = ip.real ** 2 + ip.imag ** 2
    rho = np.where((nh > 0) & (npp > 0), num / np.where((nh * npp) > 0, nh * npp, 1.0), 0.0)
    gain = np.where(npp > 0, num / np.where(npp > 0, npp, 1.0), 0.0)         # |h^H w|^2
    g = (zh.real ** 2 + zh.imag ** 2).mean(axis=(1, 2, 3))                    # [b] mean power of the sample's clean future
    gain, perfect = gain / g[:, None, None], nh / g[:, None, None]
    out = {"rho": rho.mean(axis=2), "frac_lt_half": (rho < 0.5).mean(axis=2)}
    for gdb in gammas_db:
        gam = 10.0 ** (gdb / 10.0)
        out["rate_g%d" % int(gdb)] = np.log2(1.0 + gam * gain).mean(axis=2)
        out["perfect_g%d" % int(gdb)] = np.log2(1.0 + gam * perfect).mean(axis=2)
    return out


def link_selftest():
    """rho = 1 and no rate loss when the prediction is the truth times a complex scalar; vectorised result equals a plain loop."""
    rng = np.random.default_rng(11)
    h = rng.standard_normal((3, 2, 2, 4, 5))
    c = rng.standard_normal((3, 1, 1, 1)) + 1j * rng.standard_normal((3, 1, 1, 1))
    hz = h[:, 0] + 1j * h[:, 1]
    hp = hz * c
    hh = np.stack([hp.real, hp.imag], axis=1)
    m = link_metrics(h, hh)
    ok1 = bool(np.allclose(m["rho"], 1.0, atol=1e-12) and np.allclose(m["rate_g10"], m["perfect_g10"], atol=1e-12))
    hh2 = rng.standard_normal(h.shape)
    m2 = link_metrics(h, hh2)
    zp = hh2[:, 0] + 1j * hh2[:, 1]
    worst = 0.0
    for b in range(3):
        g = np.mean(np.abs(hz[b]) ** 2)
        for t in range(2):
            rho, r10, p10 = [], [], []
            for k in range(5):
                a, d = hz[b, t, :, k], zp[b, t, :, k]
                rho.append(abs(np.vdot(a, d)) ** 2 / (np.vdot(a, a).real * np.vdot(d, d).real))
                r10.append(np.log2(1 + 10.0 * abs(np.vdot(a, d)) ** 2 / np.vdot(d, d).real / g))
                p10.append(np.log2(1 + 10.0 * np.vdot(a, a).real / g))
            worst = max(worst, abs(np.mean(rho) - m2["rho"][b, t]), abs(np.mean(r10) - m2["rate_g10"][b, t]), abs(np.mean(p10) - m2["perfect_g10"][b, t]))
    ok2 = worst < 1e-12
    const = np.ones((2, 2, 3, 4, 5))
    hold = link_metrics(const, const)
    ok3 = bool(np.allclose(hold["rho"], 1.0))
    return dict(scalar_ok=ok1, loop_ok=ok2, loop_worst=worst, constant_ok=ok3)


def _corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def lag1_corr(r):
    r = np.asarray(r, dtype=np.float64)
    if r.size < 3 or np.std(r[:-1]) == 0 or np.std(r[1:]) == 0:
        return float("nan")
    return float(np.corrcoef(r[:-1], r[1:])[0, 1])


# ============================================================================================ F. one cell
def overall_ratio(err, pw):
    return err.mean(axis=1) / pw.mean(axis=1)


def db(x):
    return 10.0 * math.log10(x)


def run_cell(blocks, n, T, A, K, L, model_fn, n_sel, log=log_default, link=True, tag=""):
    """One set at one SNR and prediction ratio. blocks: iterator of (start, clean, noisy, noise), float32 [b, 2, T, A, K]; model_fn: noisy
    block -> prediction of the future steps [b, 2, fut, A, K]. n_sel: samples 1..n_sel select and fit; the others report.
    Returns (arrays, meta) with every per-sample number needed offline (see the key names below)."""
    t_start = time.time()
    fut = T - L
    grid = tuple(bw.AR_ORDERS[L])
    p_half = L // 2
    if p_half not in grid:
        raise RuntimeError("STOP: p = L/2 = %d is not in the order grid %s" % (p_half, grid))
    keys = ["hold"] + ["ar_p%d" % p for p in grid] + ["model"]
    err = {k: np.empty((n, fut)) for k in keys}
    pw = np.empty((n, fut))
    com = {"WW": np.empty((n, fut)), "Wy_noisy": np.empty((n, fut), np.complex128), "Wy_clean": np.empty((n, fut), np.complex128),
           "yy_noisy": np.empty((n, fut)), "yy_clean": np.empty((n, fut))}
    ars = {p: {"AA": np.empty((n, fut)), "AW": np.empty((n, fut), np.complex128), "Ay_noisy": np.empty((n, fut), np.complex128),
               "Ay_clean": np.empty((n, fut), np.complex128)} for p in grid}
    cfut = np.empty((n, 2, fut, A, K), np.float32)
    last = np.empty((n, 2, A, K), np.float32)
    pa = {p: np.empty((n, 2, fut, A, K), np.float32) for p in grid}
    pmod = np.empty((n, 2, fut, A, K), np.float32)
    snr_h, snr_a = np.empty(n), np.empty(n)
    t_cls = t_mod = 0.0
    seen = 0
    for i, clean, noisy, noise in blocks:
        b = clean.shape[0]
        j = i + b
        if j > n or noisy.shape[2:] != (T, A, K):
            raise RuntimeError("STOP: block %d..%d does not fit the cell (n %d, shape %s)" % (i, j, n, noisy.shape))
        cf, nf = clean[:, :, L:], noisy[:, :, L:]
        ch = clean[:, :, :L].astype(np.float64)
        snr_h[i:j] = 10 * np.log10((ch ** 2).mean(axis=(1, 2, 3, 4)) / (noise[:, :, :L].astype(np.float64) ** 2).mean(axis=(1, 2, 3, 4)))
        snr_a[i:j] = 10 * np.log10((clean.astype(np.float64) ** 2).mean(axis=(1, 2, 3, 4)) / (noise.astype(np.float64) ** 2).mean(axis=(1, 2, 3, 4)))
        t0 = time.time()
        x = bw.to_series(noisy[:, :, :L])
        pf = {"hold": bw.from_series(bw.predict_hold(x, fut), A, K)}
        for p in grid:
            pf["ar_p%d" % p] = bw.from_series(bw.predict_ar_joint(x, fut, p), A, K)
        t_cls += time.time() - t0
        t0 = time.time()
        pm = np.asarray(model_fn(noisy), dtype=np.float32)
        t_mod += time.time() - t0
        if pm.shape != (b, 2, fut, A, K):
            raise RuntimeError("STOP: the model returned shape %s, expected %s" % (pm.shape, (b, 2, fut, A, K)))
        pm64 = pm.astype(np.float64)
        for k, v in pf.items():
            err[k][i:j] = bw.score(v, cf, nf)[1]
        e_n, e_c, p_n, p_c = bw.score(pm64, cf, nf)
        err["model"][i:j], pw[i:j] = e_c, p_c
        for f, v in stats_common(pm64, cf, nf).items():
            com[f][i:j] = v
        for p in grid:
            for f, v in stats_ar(pf["ar_p%d" % p], pm64, cf, nf).items():
                ars[p][f][i:j] = v
            pa[p][i:j] = pf["ar_p%d" % p]
        cfut[i:j], last[i:j], pmod[i:j] = cf, noisy[:, :, L - 1], pm
        seen += b
        if (i // max(b, 1)) % 20 == 0:
            log("%s: %d/%d samples (model %.0f s, classical %.0f s)" % (tag, seen, n, t_mod, t_cls))
    if seen != n:
        raise RuntimeError("STOP: %d samples came from the stream, %d expected" % (seen, n))

    ov = {k: overall_ratio(err[k], pw) for k in keys}
    sel_scores = {p: float(ov["ar_p%d" % p][:n_sel].mean()) for p in grid}
    sel_p = min(grid, key=lambda p: sel_scores[p])
    n16 = min(16, n_sel)
    used = sorted({sel_p, p_half})
    arrays = {"pow": pw}
    for k in keys:
        arrays["err." + k] = err[k]
    for f, v in com.items():
        arrays["st.common." + f] = v
    for p in used:
        for f, v in ars[p].items():
            arrays["st.p%d.%s" % (p, f)] = v
    w, berr = {}, {}
    for name, p in (("sel", sel_p), ("half", p_half)):
        st = merge_stats(com, ars[p])
        w["fit_" + name], w["w16_" + name] = fit_weight(st, n_sel), fit_weight(st, n16)
        berr["fit_" + name], berr["w16_" + name] = blend_err(st, "clean", w["fit_" + name]), blend_err(st, "clean", w["w16_" + name])
    for k, v in w.items():
        arrays["w." + k] = v
    for k, v in berr.items():
        arrays["err.blend_" + k] = v
    st_sel = merge_stats(com, ars[sel_p])
    rel0 = float(np.max(np.abs(blend_err(st_sel, "clean", np.zeros(fut)) / err["model"] - 1.0)))
    rel1 = float(np.max(np.abs(blend_err(st_sel, "clean", np.ones(fut)) / err["ar_p%d" % sel_p] - 1.0)))
    arrays["snr.hist"], arrays["snr.all"] = snr_h, snr_a

    err_of = {"hold": err["hold"], "ar_sel": err["ar_p%d" % sel_p], "ar_half": err["ar_p%d" % p_half], "model": err["model"],
              "blend_fit": berr["fit_sel"]}
    lag = []
    for m in LINK_METHODS:
        r = overall_ratio(err_of[m], pw)
        lag.append([lag1_corr(r), lag1_corr(r[n_sel:]), lag1_corr(10 * np.log10(r)), lag1_corr(10 * np.log10(r[n_sel:]))])
    lag = np.array(lag)
    lag_step = np.array([[lag1_corr((err_of[m][:, k] / pw[:, k])[n_sel:]) for k in range(fut)] for m in LINK_METHODS])
    arrays["lag1.overall"], arrays["lag1.step"] = lag, lag_step
    ar_e, mo_e = err["ar_p%d" % sel_p], err["model"]
    arrays["corr.test"] = np.array([_corr(ar_e[n_sel:, k], mo_e[n_sel:, k]) for k in range(fut)])      # correlation of the errors of joint AR (selected p) and the model, per step
    arrays["corr.fit"] = np.array([_corr(ar_e[:n_sel, k], mo_e[:n_sel, k]) for k in range(fut)])

    if link:
        fields = ["rho", "frac_lt_half"] + ["rate_g%d" % int(g) for g in GAMMAS_DB]
        res = {m: {f: np.empty((n, fut), np.float32) for f in fields} for m in LINK_METHODS}
        perf = {"perfect_g%d" % int(g): np.empty((n, fut), np.float32) for g in GAMMAS_DB}
        wf = w["fit_sel"][None, None, :, None, None]
        for c in range(0, n, 100):
            sl = slice(c, min(n, c + 100))
            h = cfut[sl]
            preds = {"hold": np.repeat(last[sl][:, :, None], fut, axis=2), "ar_sel": pa[sel_p][sl], "ar_half": pa[p_half][sl], "model": pmod[sl]}
            preds["blend_fit"] = wf * preds["ar_sel"].astype(np.float64) + (1.0 - wf) * preds["model"].astype(np.float64)
            for m in LINK_METHODS:
                lm = link_metrics(h, preds[m])
                for f in fields:
                    res[m][f][sl] = lm[f]
                if m == "hold":
                    for f in perf:
                        perf[f][sl] = lm[f]
        for m in LINK_METHODS:
            for f in fields:
                arrays["link.%s.%s" % (m, f)] = res[m][f]
        for f, v in perf.items():
            arrays["link.perfect." + f[len("perfect_"):]] = v
    meta = dict(n=n, T=T, A=A, K=K, L=L, fut=fut, n_sel=n_sel, n16=n16, grid=list(grid), selected_p=int(sel_p), p_half=int(p_half),
                sel_scores={str(k): v for k, v in sel_scores.items()}, selftest_w0=rel0, selftest_w1=rel1, model_seconds=t_mod,
                classical_seconds=t_cls, seconds=time.time() - t_start, link=bool(link), stats_p=[int(p) for p in used],
                lag_methods=LINK_METHODS)
    return arrays, meta


# ============================================================================================ G. official-code path of WiFo-2
class _ChannelDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, index):
        return self.samples[index]


def released_batch_error(pred_complex, target, mask):
    """The lines of InferenceRunner._evaluate_one after the model call (inference.py lines 52-62), as released, on the tensors that the released
    WiFo2.forward returns: pred_complex [B, L, 2, Len] = stack of the two halves of decoder_pred's output, target = patchify(clean batch), the
    token mask. Every tensor keeps the dtype it has (bfloat16 under CUDA autocast: the arithmetic below then runs in bfloat16, as released).
    Returns (sum over the samples of numerator / denominator.clamp_min(1e-12), as a Python float; dtypes of prediction, target, numerator)."""
    import torch
    batch_size, _, _, last_dim = pred_complex.shape
    prediction = pred_complex[mask == 1].reshape(batch_size, -1, 2, last_dim).permute(0, 1, 3, 2).reshape(batch_size, -1, 2)
    target = target[mask == 1].reshape(batch_size, -1, 2, last_dim).permute(0, 1, 3, 2).reshape(batch_size, -1, 2)
    numerator = torch.mean(torch.sum((target - prediction) ** 2, dim=2), dim=1)
    denominator = torch.mean(torch.sum(target ** 2, dim=2), dim=1)
    return torch.sum(numerator / denominator.clamp_min(1e-12)).item(), (str(prediction.dtype).replace("torch.", ""), str(target.dtype).replace("torch.", ""),
                                                                         str(numerator.dtype).replace("torch.", ""))


def official_path_nmse(load_fn, samples, ratio=0.25, batch_size=16, snr_db=20, seed=100, device=None, dataset="x", use_autocast=True):
    """What `python main.py ... --mask_strategy temporal` does (seed, loader without shuffling, batches of 16, the noise line of
    WiFo2.forward: power = mean of the squares of the whole batch tensor, noise from the global RNG), with the model calls of this module.
    load_fn(): builds the model after the global seed is set (the order of main.py). samples: float32 tensor [N, 2, T, A, K].
    use_autocast=False: no autocast on any device (fp32), same noise.
    The batch is processed as the released code does: noise, forward_encoder, forward_decoder, decoder_pred and patchify(clean batch) inside the
    autocast region, the error arithmetic of inference.py outside it on the tensors as they come (released_batch_error). Returns a dict:
      nmse_released  mean over samples of that arithmetic, in the dtypes of the released code (the number that must equal main.py: gate G2)
      nmse_tok32     the same arithmetic on the same predictions with every tensor in float32 (clean target in float32)
      nmse_arrays    the arithmetic of the notebook cells: tokens -> float32 array -> float64 error against the clean float32 target (as in U1)
      n, dtypes      samples, and the dtypes that prediction, target and numerator had in the released arithmetic."""
    import torch
    from torch.utils.data import DataLoader
    setup_seed(seed)
    model = load_fn()
    T = samples.shape[2]
    L = hist_len(T, ratio)
    Len = model.t_patch_size * model.patch_size ** 2
    loader = DataLoader(_ChannelDataset(samples), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    se_rel, se_tok, se_arr, count, dtypes = 0.0, 0.0, 0.0, 0, {}
    for batch in loader:
        imgs = batch.to(device)
        with torch.inference_mode():
            with autocast_ctx(device, enabled=use_autocast):
                noise_power = torch.mean(imgs ** 2) * 10 ** (-snr_db / 10)
                noise = torch.randn_like(imgs) * torch.sqrt(noise_power)
                imgs_n = imgs + noise
                out, mask = wifo2_forward_tokens(model, imgs_n, ratio, dataset, seed)
                pred_complex = torch.stack([out[:, :, :Len], out[:, :, Len:]], dim=2)            # [B, L, 2, Len], as in WiFo2.forward
                target = model.patchify(imgs)                                                    # as WiFo2.forward_loss (inside autocast)
            e, dt = released_batch_error(pred_complex, target, mask)
            se_rel += e
            dtypes = dict(decoder_tokens=str(out.dtype).replace("torch.", ""), prediction=dt[0], target=dt[1], numerator=dt[2])
            se_tok += released_batch_error(pred_complex.to(torch.float32), model.patchify(imgs).to(torch.float32), mask)[0]
            pred_arr = to_numpy32(tokens_to_tensor(out, tuple(imgs_n.shape)))
        cf = batch.numpy()[:, :, L:].astype(np.float64)
        e_n, e_c, p_n, p_c = bw.score(pred_arr[:, :, L:].astype(np.float64), cf, cf)
        se_arr += float(np.sum(e_c.mean(axis=1) / p_c.mean(axis=1)))
        count += batch.shape[0]
    return dict(nmse_released=se_rel / count, nmse_tok32=se_tok / count, nmse_arrays=se_arr / count, n=count, dtypes=dtypes)


# ============================================================================================ H. bootstrap and tables
def boot_indices(n, B=N_BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def boot_indices_block(n, block=BLOCK_LEN, B=N_BOOT, seed=BOOT_SEED):
    """Circular block bootstrap: blocks of `block` consecutive samples (wrapping around the end), n // block + 1 blocks, cut to n."""
    block = max(1, min(block, n))
    nb = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(B, nb * block)[:, :n]


def diff_ci(a, b, idx):
    """db(mean a) - db(mean b) on all samples and its 2.5 / 97.5 percentiles over the resamples idx [B, n]; a, b: per-sample values [n]."""
    point = db(float(a.mean())) - db(float(b.mean()))
    d = 10 * np.log10(a[idx].mean(axis=1)) - 10 * np.log10(b[idx].mean(axis=1))
    return point, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(lo, hi):
    return "better" if hi < 0 else ("worse" if lo > 0 else "tied")


def cell_values(arrays, meta, method_err):
    """Per-sample ratios on the test half: {'step': [n_test, fut], 'overall': [n_test]} for an error array [n, fut]."""
    n_sel = meta["n_sel"]
    e, p = method_err[n_sel:], arrays["pow"][n_sel:]
    return {"step": e / p, "overall": e.mean(axis=1) / p.mean(axis=1)}


def method_errors(arrays, meta):
    """{method: per-sample error [n, fut]} of the methods of one cell; ar_sel and ar_half are the AR orders chosen / L/2."""
    sp, ph = meta["selected_p"], meta["p_half"]
    out = {"hold": arrays["err.hold"], "ar_sel": arrays["err.ar_p%d" % sp], "ar_half": arrays["err.ar_p%d" % ph], "model": arrays["err.model"],
           "blend_fit": arrays["err.blend_fit_sel"], "blend_w16": arrays["err.blend_w16_sel"],
           "blend_fit_half": arrays["err.blend_fit_half"], "blend_w16_half": arrays["err.blend_w16_half"]}
    for p in meta["grid"]:
        out["ar_p%d" % p] = arrays["err.ar_p%d" % p]
    return out


def borrow_weights(cells):
    """cells: {set: (arrays, meta)} of one group (same model, SNR, ratio, noise mode). Returns {set: dict(w_sel, w_half, err_sel, err_half)}:
    weights = mean over the other sets of their fitted weights, errors of the blend of the set's own sums of products with them."""
    out = {}
    for s, (arr, meta) in cells.items():
        others = [t for t in cells if t != s]
        if not others:
            continue
        r = {}
        for name, p in (("sel", meta["selected_p"]), ("half", meta["p_half"])):
            wb = np.mean([cells[t][0]["w.fit_" + name] for t in others], axis=0)
            st = {f: arr["st.common." + f] for f in STAT_COMMON}
            st.update({f: arr["st.p%d.%s" % (p, f)] for f in STAT_AR})
            r["w_" + name], r["err_" + name] = wb, blend_err(st, "clean", wb)
        out[s] = r
    return out


# ============================================================================================ I. units on disk, table rows
KEEP64 = ("w.", "lag1.", "corr.")                          # stored as float64; every other float array is stored as float32 (complex as complex64)


def pack_arrays(arrays):
    out = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        if k.startswith(KEEP64):
            out[k] = v.astype(np.float64)
        elif v.dtype == np.float64:
            out[k] = v.astype(np.float32)
        elif v.dtype == np.complex128:
            out[k] = v.astype(np.complex64)
        else:
            out[k] = v
    return out


def save_unit(path, arrays, meta):
    """Atomic: written to <path>.tmp.npz, then renamed."""
    import json
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **{"__meta__": np.array(json.dumps(meta, default=float))}, **pack_arrays(arrays))
    os.replace(tmp, path)


def load_unit(path, meta_only=False, upcast=False):
    """(arrays, meta) of a unit file. upcast: float32 -> float64 and complex64 -> complex128 (as needed before computing with them)."""
    import json
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        if meta_only:
            return None, meta
        out = {}
        for k in z.files:
            if k == "__meta__":
                continue
            v = z[k]
            if upcast and v.dtype == np.float32:
                v = v.astype(np.float64)
            elif upcast and v.dtype == np.complex64:
                v = v.astype(np.complex128)
            out[k] = v
        return out, meta


def cell_rows(arrays, meta):
    """One row per method of one cell, on the test half (samples n_sel...): NMSE dB at step 1, at the last step, overall, and on all
    samples overall. Arrays may come from run_cell (float64) or from a unit file (float32)."""
    n_sel, fut = meta["n_sel"], meta["fut"]
    pw = np.asarray(arrays["pow"], dtype=np.float64)
    me = {k: np.asarray(v, dtype=np.float64) for k, v in method_errors(arrays, meta).items()}
    rows = []
    for m in ("hold", "ar_sel", "ar_half", "model", "blend_fit", "blend_w16"):
        e = me[m]
        rows.append(dict(method=m, step1_db=db(float((e[n_sel:, 0] / pw[n_sel:, 0]).mean())),
                         last_db=db(float((e[n_sel:, -1] / pw[n_sel:, -1]).mean())),
                         overall_db=db(float(overall_ratio(e[n_sel:], pw[n_sel:]).mean())),
                         overall_all_db=db(float(overall_ratio(e, pw).mean()))))
    return rows


def borrowed_rows(arrays, meta, borrowed):
    """Rows of the borrowed-weights blends of one cell (borrowed: output of borrow_weights for this set)."""
    n_sel = meta["n_sel"]
    pw = np.asarray(arrays["pow"], dtype=np.float64)
    rows = []
    for name in ("sel", "half"):
        e = borrowed["err_" + name]
        rows.append(dict(method="blend_borrowed_" + name, step1_db=db(float((e[n_sel:, 0] / pw[n_sel:, 0]).mean())),
                         last_db=db(float((e[n_sel:, -1] / pw[n_sel:, -1]).mean())),
                         overall_db=db(float(overall_ratio(e[n_sel:], pw[n_sel:]).mean())),
                         overall_all_db=db(float(overall_ratio(e, pw).mean()))))
    return rows


def snr_row(arrays):
    """Realised per-sample SNR of the noisy samples: minimum, 5th percentile and median over the samples, for the history (what the
    models see) and for the whole sample (history and future)."""
    out = {}
    for k, name in (("snr.hist", "history"), ("snr.all", "whole")):
        v = np.asarray(arrays[k], dtype=np.float64)
        out[name + "_min"], out[name + "_p5"], out[name + "_median"] = float(v.min()), float(np.percentile(v, 5)), float(np.median(v))
    return out


def link_rows(arrays, meta):
    """One row per method on the test half: gain loss -10 log10(mean rho) (linear mean over samples, steps and subcarriers; step 1 and all
    steps), the share of (sample, step, subcarrier) with rho < 0.5, and for each transmit SNR the mean rate, the mean rate with perfect CSI
    and their difference (bit/s/Hz), at step 1 and over all steps."""
    n_sel = meta["n_sel"]
    rows = []
    for m in LINK_METHODS:
        rho = np.asarray(arrays["link.%s.rho" % m], dtype=np.float64)[n_sel:]
        row = dict(method=m, gain_loss_db=-10 * math.log10(float(rho.mean())), gain_loss_step1_db=-10 * math.log10(float(rho[:, 0].mean())),
                   frac_rho_lt_half=float(np.asarray(arrays["link.%s.frac_lt_half" % m], dtype=np.float64)[n_sel:].mean()))
        for g in GAMMAS_DB:
            r = np.asarray(arrays["link.%s.rate_g%d" % (m, g)], dtype=np.float64)[n_sel:]
            pf = np.asarray(arrays["link.perfect.g%d" % g], dtype=np.float64)[n_sel:]
            row["rate_g%d" % g], row["perfect_g%d" % g] = float(r.mean()), float(pf.mean())
            row["rate_loss_g%d" % g], row["rate_loss_step1_g%d" % g] = float((pf - r).mean()), float((pf[:, 0] - r[:, 0]).mean())
        rows.append(row)
    return rows

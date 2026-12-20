# %%
# ---------------------------------------------------------------- 4. test files: pre-flight, downloads, checks (G0)
W1 = REF["wifo1"]
W2_ORDER, W1_ORDER = W2["order"], W1["order"]
SETS_ROWS = []                                                # one row per test file that was used (kaggle_task25_sets.csv)
N_PCT = lambda ratio: int(round(ratio * 100))


def w2_url(d):
    return f"https://huggingface.co/datasets/{W2['data_repo']}/resolve/{W2['data_rev']}/{d}/X_test.pt"


def w1_url(d):
    return f"https://huggingface.co/datasets/{W1['data_repo']}/resolve/{W1['data_rev']}/dataset/{d}/X_test.mat"


def preflight():
    """One range request of 1 byte for every file of the whole plan (WiFo-2 test files, WiFo test files, the checkpoint): the file must
    exist at the pinned revision and have the size of the manifest. Costs seconds; fails before anything big is downloaded."""
    items = [("WiFo-2 test file", d, w2_url(d), W2["sets"][d]["bytes"]) for d in W2_ORDER]
    items += [("WiFo test file", d, w1_url(d), W1["sets"][d]["bytes"]) for d in W1_ORDER]
    items += [(f"WiFo-2 checkpoint {W2_SIZE}", W2_SIZES["path"], f"https://huggingface.co/{W2['model_repo']}/resolve/{W2['model_rev']}/{W2_SIZES['path']}",
               W2_SIZES["bytes"])]
    bad, rows = [], []
    for what, d, url, want in items:
        try:
            got = t15.HttpFetcher(url).size
            ok = got == want
            if not ok:
                bad.append(f"content differs: {what} {d}: {got:,} bytes at {url}, the manifest says {want:,}")
        except Exception as e:
            ok = False
            bad.append(f"not found or not reachable: {what} {d} at {url}: {str(e)[:200]}")
        rows.append((what, d, want, "ok" if ok else "FAILED"))
    log(f"pre-flight (one range request each): {sum(r[3] == 'ok' for r in rows)} of {len(rows)} files exist at the pinned revision with the size "
        f"of the manifest")
    if bad:
        fail("pre-flight", "pre-flight failed:\n  " + "\n  ".join(bad))
    return rows


PREFLIGHT = guard("pre-flight", preflight)
W2_CACHE, W1_VERIFIED, W2_VERIFIED, RANGE_STORE = {}, set(), set(), {}


def n_w2(d):
    n_file = W2["sets"][d]["shape"][0]
    return min(TINY_N, n_file) if TINY else n_file


def w2_clean(d):
    """(clean samples float32 [n, 2, 16, A, K], power reference, record) of one WiFo-2 test set. The power reference is the mean of the
    squares over the WHOLE test file (the convention of the WiFo study), except in the laptop dry run, where only the first samples
    are read by HTTP range requests and the reference is their mean square (flagged in kaggle_task25_sets.csv)."""
    if d in W2_CACHE:
        return W2_CACHE[d]
    spec = W2["sets"][d]
    shape = tuple(spec["shape"])
    t0 = time.time()
    if RANGE_READ and d in RANGE_STORE:                       # dry run: the samples read earlier stay in memory (they are small)
        x, ms, rec = RANGE_STORE[d]
    elif RANGE_READ:
        f = t15.HttpFetcher(w2_url(d), budget=RANGE_BUDGET)
        if f.size != spec["bytes"]:
            stop(f"content differs: {d}: {f.size:,} bytes at {w2_url(d)}, expected {spec['bytes']:,}")
        hdr = t15.read_pt_header(f)
        if tuple(hdr["shape"]) != shape:
            stop(f"content differs: {d}: tensor shape {hdr['shape']}, expected {shape}")
        x = t15.read_pt_samples(f, hdr, 0, n_w2(d))
        ms = t15.mean_square(x)
        rec = dict(set=d, family="WiFo-2", bytes=spec["bytes"], sha256_ok="not checked (range read)", shape="x".join(map(str, shape)),
                   n_used=x.shape[0], power_reference=ms,
                   power_reference_of=f"the {x.shape[0]} samples read by range requests (DRY RUN ONLY; the notebook uses the whole file)",
                   source=f"range read of {f.bytes_read:,} bytes")
        RANGE_STORE[d] = (x, ms, rec)
    else:
        path = os.path.join(W2_DATA, d, "X_test.pt")
        state = "present, checked earlier in this run"
        if d not in W2_VERIFIED:
            state = t15.download(w2_url(d), path, spec["bytes"], spec["sha256"], log=log)
            W2_VERIFIED.add(d)
        full = torch.load(path, map_location="cpu", weights_only=True)
        if not torch.is_tensor(full) or tuple(full.shape) != shape or full.dtype != torch.float32:
            stop(f"content differs: {d}: loaded {type(full).__name__} {getattr(full, 'shape', None)} {getattr(full, 'dtype', None)}; expected a float32 "
                 f"tensor of shape {shape}")
        full = full.numpy()
        ms = t15.mean_square(full)
        x = full[:n_w2(d)]
        rec = dict(set=d, family="WiFo-2", bytes=spec["bytes"], sha256_ok="equal to the manifest", shape="x".join(map(str, shape)),
                   n_used=x.shape[0], power_reference=ms, power_reference_of=f"the whole file ({shape[0]} samples)", source=state)
    if not any(r["set"] == d and r["family"] == "WiFo-2" for r in SETS_ROWS):
        SETS_ROWS.append(rec)
    W2_CACHE.clear()
    W2_CACHE[d] = (x, ms, rec)
    log(f"{d}: {x.shape[0]} samples {tuple(x.shape[1:])}, power reference {ms:.10f} ({rec['power_reference_of']}); read in {time.time() - t0:.1f} s")
    return W2_CACHE[d]


def w1_source(d):
    """(CleanSource limited to the samples used, power reference over the WHOLE test file, record) of one WiFo test set (first model)."""
    path = we.mat_path(d)
    spec = W1["sets"][d]
    state = "present"
    if d not in W1_VERIFIED:
        if not os.path.exists(path):
            state = t15.download(w1_url(d), path, spec["bytes"], spec["sha256"], log=log)
        elif os.path.getsize(path) != spec["bytes"] or sha256_file(path) != spec["sha256"]:
            stop(f"content differs: {path} ({os.path.getsize(path):,} bytes) is not the file {spec['bytes']:,} bytes, sha256 {spec['sha256']}")
        W1_VERIFIED.add(d)
    src = bw.CleanSource(d, limit=TINY_N if TINY else None)
    ms = src.mean_square()
    if spec.get("mean_square") and abs(ms / float(spec["mean_square"]) - 1.0) > 1e-9:
        stop(f"content differs: {d}: mean square {ms!r}, the laptop's value is {spec['mean_square']}")
    if spec.get("shape") and [src.n_total, src.T, src.A, src.K] != list(spec["shape"]):
        stop(f"content differs: {d}: shape {[src.n_total, src.T, src.A, src.K]}, expected {spec['shape']}")
    if not any(r["set"] == d and r["family"] == "WiFo" for r in SETS_ROWS):
        SETS_ROWS.append(dict(set=d, family="WiFo", bytes=spec["bytes"], sha256_ok="equal to the reference (size and sha256)",
                              shape=f"{src.n_total}x2x{src.T}x{src.A}x{src.K}", n_used=src.n, power_reference=ms,
                              power_reference_of=f"the whole file ({src.n_total} samples)", source=state))
    return src, ms


# ---- G0: files of the plan that this mode uses
for d in W2_SETS:
    if "U1" in ONLY or "U1c" in ONLY:
        guard("G0 " + d, lambda d=d: w2_clean(d))
print(f"{'set':<11} {'family':<7} {'bytes':>12} {'n used':>6}  {'file check':<44} power reference")
for r in SETS_ROWS:
    print(f"{r['set']:<11} {r['family']:<7} {r['bytes']:>12,} {r['n_used']:>6}  {r['sha256_ok']:<44} {r['power_reference']:.8f} ({r['power_reference_of'][:60]})")

# %%
# ---------------------------------------------------------------- 5. models, gates before the units, the cell runner
MODELS = {}


def bf16_gate():
    """G8: WiFo-2 on a few random samples through the notebook's own conversion, under the autocast of this device and with autocast off: the result must
    be finite float32 numpy (no bfloat16 reaches numpy). The dtype of every stage is logged, so that a GPU run shows where the bfloat16 is."""
    try:
        seen = t15.bf16_selftest(MODELS["w2"], DEVICE)
    except Exception as e:
        gate("G8 bf16 path: WiFo-2 output reaches numpy as float32", False, f"{type(e).__name__}: {str(e)[:300]}")
        raise
    STATE["bf16_selftest"] = seen
    gate("G8 bf16 path: WiFo-2 output reaches numpy as float32", True,
         f"autocast on {DEVICE}{' (forced bf16 level %d)' % FORCE_BF16 if FORCE_BF16 else ''}: decoder tokens {seen['autocast_decoder_tokens']}, "
         f"converted tensor {seen['autocast_tensor']}, patchify target {seen['autocast_patchify_target']}; autocast off: decoder tokens "
         f"{seen['fp32_decoder_tokens']}, patchify target {seen['fp32_patchify_target']}; relative difference of the predictions "
         f"{seen['rel_diff_autocast_vs_fp32']:.2e} (information)")


def get_w2():
    if "w2" not in MODELS:
        t0 = time.time()
        try:
            model, n = t15.load_wifo2(W2_CODE_DIR, W2_CKPT, W2_SIZE, DEVICE, expect_params=W2_SIZES["params"])
        except RuntimeError as e:
            gate("G1 WiFo-2 parameter count and keys", False, str(e)[:400])
            raise
        gate("G1 WiFo-2 parameter count and keys", True, f"{n:,} parameters (expected {W2_SIZES['params']:,}), no missing and no unexpected checkpoint "
                                                         f"keys, torch.load(weights_only=True), loaded in {time.time() - t0:.1f} s on {DEVICE}")
        MODELS["w2"] = model
        bf16_gate()                                           # G8: the bf16 path, once, right after the model is loaded
    return MODELS["w2"]


def get_w1():
    if "w1" not in MODELS:
        t0 = time.time()
        model, missing, unexpected = we.build_model()
        for _n in ("model", "Embed", "mask_strategy", "DataLoader", "utils"):          # WiFo and WiFo-2 use the same module names
            sys.modules.pop(_n, None)
        while WIFO_SRC in sys.path:
            sys.path.remove(WIFO_SRC)
        if missing:
            gate("G1 WiFo checkpoint keys", False, f"missing keys: {missing}")
        MODELS["w1"] = model.to(DEVICE).eval()
        log(f"WiFo-Base loaded on {DEVICE} in {time.time() - t0:.1f} s; missing keys {missing}; unexpected keys {unexpected} (as in Task 11)")
    return MODELS["w1"]


def batched(fn, bs):
    def g(noisy):
        return np.concatenate([fn(noisy[i:i + bs]) for i in range(0, noisy.shape[0], bs)], axis=0)
    return g


def unit_path(name):
    return os.path.join(UNITS, name + ".npz")


def unit_done(name, n):
    p = unit_path(name)
    if not os.path.exists(p):
        return False
    try:
        _, meta = t15.load_unit(p, meta_only=True)
    except Exception:
        return False
    return meta.get("n") == n and meta.get("mode") == MODE and meta.get("w2_size") == W2_SIZE and meta.get("version") == "task25" and meta.get("revision") == t25.REVISION


def register_gates(meta):
    """The gates of one cell were evaluated when the cell was computed and are stored in its unit file; record them (FULL: a failed gate stops
    the notebook here, after the unit file has been written)."""
    for gname, ok, detail in meta.get("gate_rows", []):
        gate(gname, ok, detail)


def run_unit(name, n, fn):
    """Run fn() -> (arrays, meta) unless the unit file exists; save it atomically. False if the time budget is used up."""
    if unit_done(name, n):
        log(f"{name}: finished earlier, skipped")
        register_gates(t15.load_unit(unit_path(name), meta_only=True)[1])
        return True
    if seconds_left() < 0:
        STATE["out_of_time"] = True
        STATE["skipped"].append(name)
        log(f"{name}: not started, the time budget of {TIME_BUDGET_H} h is used up")
        return False
    t0 = time.time()
    arrays, meta = fn()
    meta.update(unit=name, n=n, mode=MODE, w2_size=W2_SIZE, device=str(DEVICE), seconds_total=time.time() - t0,
                finished=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    t15.save_unit(unit_path(name), arrays, meta)
    log(f"{name}: saved ({os.path.getsize(unit_path(name)) / 1e6:.2f} MB, {time.time() - t0:.0f} s; model {meta['model_seconds']:.0f} s, classical "
        f"{meta['classical_seconds']:.0f} s, noise-aware {meta['noise_aware_seconds']:.0f} s, stabilised {meta['stabilised_seconds']:.0f} s, "
        f"multi-user {meta['mu_seconds']:.0f} s; second pass for the new methods {meta['new_seconds']:.0f} s); hours used so far {hours_used():.2f}")
    register_gates(meta)
    return True


def reference_values(name, replay):
    """The Task 15b values that gates G10 and G11 compare with. FULL: those packed in the reference file (cell of the same name). TINY: the 64 (or 32)
    samples of this run cannot be compared with the full-file numbers, so Task 15b's own run_cell is run again on the same noisy blocks with the
    predictions of this run replayed (same code path of the gates), and its numbers play the part of the packed ones."""
    if TINY:
        crow, lrows, rmeta, _ = replay
        return dict(selected_p=rmeta["selected_p"], methods={r["method"]: [r["step1_db"], r["overall_db"]] for r in crow},
                    link={r["method"]: {"rate_loss_g10": r["rate_loss_g10"], "rate_loss_step1_g10": r["rate_loss_step1_g10"]} for r in lrows},
                    source="Task 15b run_cell replayed on the same blocks and predictions (TINY)")
    if name not in REF15["cells"]:
        return None
    c = REF15["cells"][name]                                  # link: None in the 14 U1c cells (Task 15b computed no link metrics there)
    return dict(selected_p=c["selected_p"], methods=c["methods"], link=REF15["link"].get(name), source="packed Task 15b values (kaggle_task15_cells.csv, kaggle_task15_link.csv)")


def reference_values17(name, replay17):
    """The values that gate G13 compares with. FULL: the imported Task 17 values packed in the reference file (cell of the same name). TINY: Task 17's own
    run_cell17 is run again on the same noisy blocks with the model predictions of this run replayed, and its numbers play the part of the packed ones."""
    if TINY:
        a17, m17 = replay17
        return t20.g13_values(a17, m17, 17), "task17_core.run_cell17 replayed on the same blocks and predictions (TINY)"
    if name not in REF17["cells"]:
        return None, ""
    return REF17["cells"][name], "packed Task 17 values (kaggle_task17_cells.csv, kaggle_task17_rate.csv)"


def reference_values20(name, replay20):
    """The values that gate G14 compares with. FULL: the imported Task 20 values packed in the reference file (cell of the same name). TINY: Task 20's own
    run_cell20 is run again on the same noisy blocks with the model predictions of this run replayed, and its numbers play the part of the packed ones."""
    if TINY:
        a20, m20 = replay20
        return t25.g14_values(a20, m20), "task20_core.run_cell20 replayed on the same blocks and predictions (TINY)"
    if name not in REF20["cells"]:
        return None, ""
    return REF20["cells"][name], "packed Task 20 values (kaggle_task20_cells.csv, kaggle_task20_rate.csv)"


NOT_APPLICABLE = "not applicable: this cell is new in Task 25 (WiFo-2 on a WiFo test set), no earlier value exists to compare with"


def compute_cell(name, kind, d, x, ms, snr, ratio, noise_mode, n_sel, family, new_cell=False):
    n, _, T, A, K = x.shape
    L = t15.hist_len(T, ratio)
    if kind == "wifo2":
        fn = batched(t15.wifo2_predict_fn(get_w2(), DEVICE, ratio, T, dataset=d), MODEL_BATCH)
    else:
        fn = batched(t15.wifo1_predict_fn(get_w1(), DEVICE, ratio, T), MODEL_BATCH)

    def stream():
        return t15.noisy_stream(x, ms, we.NOISE_SEED, NOISE_BLOCK, snr, noise_mode)

    arrays, meta, extra = t25.run_cell25(stream, n, T, A, K, L, fn, n_sel, ms, snr, log=log, tag=name, keep_model=TINY)
    rows = t20.cell_rows20(arrays, meta)
    replay = t17.replay_task15b(stream(), n, T, A, K, L, extra["pm_all"], n_sel) if TINY else None
    replay17 = t20.replay_task17(stream(), n, T, A, K, L, extra["pm_all"], n_sel, ms, snr) if TINY else None
    replay20 = t25.replay_task20(stream(), n, T, A, K, L, extra["pm_all"], n_sel, ms, snr) if TINY else None
    na = new_cell and not TINY                                # FULL, a cell that no earlier task computed: the comparisons with earlier values do not exist
    ref = None if na else reference_values(name, replay)
    gates = []
    # G5: the blends with forced weights 0 and 1 reproduce the model and the joint AR (standard and noise-aware)
    st_ = meta["selftest"]
    worst = max(st_.values())
    gates.append([f"G5 blend self-test {name}", worst <= SELFTEST_REL,
                  f"forced weight 0 reproduces the model to {max(st_['w0_std'], st_['w0_dd'], st_['w0_dds']):.2e}, weight 1 reproduces joint AR to {st_['w1_std']:.2e}, "
                  f"noise-aware joint AR to {st_['w1_dd']:.2e} and stabilised noise-aware joint AR to {st_['w1_dds']:.2e} (limit {SELFTEST_REL:g})"])
    # G9: with the gain forced to 1 the noise-aware AR equals the standard joint AR; the DFT round trip
    ok9 = meta["g9_equal_rel"] <= G9_EQUAL_REL and meta["g9_hold_equal_rel"] <= G9_EQUAL_REL and meta["g9_roundtrip"] <= G9_ROUNDTRIP
    gates.append([f"G9 noise-aware AR {name}", ok9,
                  f"gain forced to 1: ar_dd against ar_sel, every order of the grid, first block of this cell: relative difference {meta['g9_equal_rel']:.2e} "
                  f"(limit {G9_EQUAL_REL:g}); hold_dd against hold {meta['g9_hold_equal_rel']:.2e}; DFT round trip {meta['g9_roundtrip']:.2e} (limit {G9_ROUNDTRIP:g})"])
    # G10 and G11: Task 15b numbers reproduced, multi-user code with U = 1
    same = meta["g11_same_run_max_diff"]
    ok11a = max(same.values()) <= G11_SAME_RUN
    oracle0 = all(r["oracle_loss_max"] == 0.0 for r in meta["mu"].values())
    g11_text = (f"U = 1 at 10 dB against task15b_core.link_metrics on the same arrays: largest |rate difference| {max(same.values()):.2e} bit/s/Hz over {', '.join(t17.G11_METHODS)} "
                f"and perfect CSI (limit {G11_SAME_RUN:g})")
    if na:
        gates.append([f"G10 Task 15b values {name}", True, NOT_APPLICABLE])
        gates.append([f"G11 multi-user rate, U = 1 {name}", ok11a and oracle0, f"{g11_text}; no Task 15b rate loss exists for this cell, only the same-array comparison is made; "
                                                                               f"loss with the true channel as the prediction exactly 0: {oracle0}"])
    elif ref is None:
        gates.append([f"G10 Task 15b values {name}", False, f"no Task 15b value is packed for the cell {name}"])
        gates.append([f"G11 multi-user rate, U = 1 {name}", False, f"no Task 15b value is packed for the cell {name}"])
    else:
        ok10, worst10, diffs, p_equal = t17.g10_compare(ref, rows, meta["selected_p"])
        meta["g10"] = [[m, s, float(a), float(b), float(c)] for m, s, a, b, c in diffs]
        meta["g10_source"] = ref["source"]
        gates.append([f"G10 Task 15b values {name}", ok10,
                      f"step-1 and overall NMSE of {', '.join(t17.G10_METHODS)}: largest |difference| {worst10:.5f} dB (limit {G10_DB} dB); selected order {meta['selected_p']} here, "
                      f"{ref['selected_p']} in Task 15b; reference: {ref['source']}"])
        if ref["link"] is None:
            ok11b, rows11, vs15 = True, [], "no Task 15b rate loss exists for this cell (Task 15b computed no link metrics for U1c): only the same-array comparison is made"
        else:
            ok11b, rows11 = t17.g11_ref_compare(ref["link"], meta["g11_loss"])
            vs15 = (f"against the Task 15b rate loss ({ref['source']}): largest |difference| {max(abs(r[4]) for r in rows11):.2e} (tolerance "
                    f"{t17.G11_REF_ABS:g} + {t17.G11_REF_REL:g} x value)")
        meta["g11_ref"] = [[m, k, float(a), float(b), float(c), float(t)] for m, k, a, b, c, t in rows11]
        gates.append([f"G11 multi-user rate, U = 1 {name}", ok11a and ok11b and oracle0, f"{g11_text}; {vs15}; loss with the true channel as the prediction exactly 0: {oracle0}"])
    # G12: the stabilised AR. Rows without a root outside the unit circle equal ar_dd (and ar_sel) bit for bit, in every block, order and q of the cell; every moved
    # root has modulus at most 1 + 1e-9; the rebuilt polynomial vanishes at the roots it was built from
    g12 = meta["g12"]
    n_fits = g12["rows_unmodified"] + g12["rows_modified"]
    ok12 = (g12["mismatch_rows"] == 0 and g12["max_projected_excess"] <= t20.G12_MODULUS and g12["max_reflected_excess"] <= t20.G12_MODULUS
            and g12["max_residual"] <= 1e-9 and n_fits > 0)
    gates.append([f"G12 stabilised AR {name}", ok12,
                  f"{g12['rows_unmodified']} of {n_fits} fitted AR models (samples x orders x q, ar_sel_s and ar_dds candidates) have no root outside the unit circle and equal ar_sel / ar_dd bit for bit "
                  f"(rows that differ: {g12['mismatch_rows']}); {g12['rows_modified']} were moved; largest modulus of a moved root minus 1: {g12['max_projected_excess']:.1e} "
                  f"(limit {t20.G12_MODULUS:g}); rebuilt polynomial at its roots, first block: {g12['max_residual']:.1e} (limit 1e-9)"])
    # G13: every Task 17 method reproduces the Task 17 values
    ref17, ref17_name = (None, "") if na else reference_values17(name, replay17)
    if na:
        gates.append([f"G13 Task 17 values {name}", True, NOT_APPLICABLE])
    elif ref17 is None:
        gates.append([f"G13 Task 17 values {name}", False, f"no Task 17 value is packed for the cell {name}"])
    else:
        ok13, g13 = t20.g13_compare(ref17, t20.g13_values(arrays, meta, 20), ref17_name)
        meta["g13_nmse"] = [[m, s_, float(a), float(b), float(c_)] for m, s_, a, b, c_ in g13["nmse"]]
        meta["g13_rate"] = [[k_, s_, float(a), float(b), float(c_), float(t_)] for k_, s_, a, b, c_, t_ in g13["rate"]]
        meta["g13_source"] = ref17_name
        meta["g13_choices_equal"] = dict(selected_p_ar_sel=g13["p_ar_sel_equal"], **g13["other_choices_equal"])
        gates.append([f"G13 Task 17 values {name}", ok13,
                      f"{g13['n_nmse_values']} NMSE values (16 methods, step 1 and overall): largest |difference| {g13['worst_nmse_db']:.5f} dB at {g13['where_nmse']} (limit {t20.G13_LIMIT_DB} dB); "
                      f"{g13['n_rate_values']} rate values (8 methods, gamma 0, 10, 20 dB, step 1 and average, users {', '.join(map(str, meta['mu_users']))}, and the perfect-CSI rate): largest |difference| "
                      f"{g13['worst_rate']:.2e} at {g13['where_rate']}, {g13['worst_rate_over_tolerance']:.3f} of the tolerance ({t17.G11_REF_ABS:g} + {t17.G11_REF_REL:g} x value); "
                      f"selected order of ar_sel equal: {g13['p_ar_sel_equal']}; (q, order) of ar_dd, order of ar_ddk, ar_auto choice equal: {g13['other_choices_equal']}; reference: {ref17_name}"])
    # G14: every Task 20 method reproduces the Task 20 values (21 NMSE methods, 11 rate methods)
    ref20, ref20_name = (None, "") if na else reference_values20(name, replay20)
    if na:
        gates.append([f"G14 Task 20 values {name}", True, NOT_APPLICABLE])
    elif ref20 is None:
        gates.append([f"G14 Task 20 values {name}", False, f"no Task 20 value is packed for the cell {name}"])
    else:
        ok14, g14 = t25.g14_compare(ref20, t25.g14_values(arrays, meta), ref20_name)
        meta["g14_nmse"] = [[m, s_, float(a), float(b), float(c_)] for m, s_, a, b, c_ in g14["nmse"]]
        meta["g14_rate"] = [[k_, s_, float(a), float(b), float(c_), float(t_)] for k_, s_, a, b, c_, t_ in g14["rate"]]
        meta["g14_source"] = ref20_name
        meta["g14_choices_equal"] = dict(selected_p_ar_sel=g14["p_ar_sel_equal"], **g14["other_choices_equal"])
        gates.append([f"G14 Task 20 values {name}", ok14,
                      f"{g14['n_nmse_values']} NMSE values (21 methods, step 1 and overall): largest |difference| {g14['worst_nmse_db']:.5f} dB at {g14['where_nmse']} (limit {t25.G14_LIMIT_DB} dB); "
                      f"{g14['n_rate_values']} rate values (11 methods, gamma 0, 10, 20 dB, step 1 and average, users {', '.join(map(str, meta['mu_users']))}, and the perfect-CSI rate): largest |difference| "
                      f"{g14['worst_rate']:.2e} at {g14['where_rate']}, {g14['worst_rate_over_tolerance']:.3f} of the tolerance ({t17.G11_REF_ABS:g} + {t17.G11_REF_REL:g} x value); "
                      f"selected order of ar_sel equal: {g14['p_ar_sel_equal']}; the other choices (q and order of ar_dd, ar_ddk, ar_auto, ar_dds, ar_dds_refl) equal: {g14['other_choices_equal']}; reference: {ref20_name}"])
    # G15: the second pass reproduces the first (model, hold, hold_dd, ar_sel errors, powers, groups, perfect-CSI rates)
    ident = meta["g15"]
    worst15 = max(v for k_, v in ident.items() if k_ != "groups_equal")
    gates.append([f"G15 second pass {name}", worst15 <= t25.G15_REL and ident["groups_equal"],
                  f"model, hold, hold_dd (q of ar_dd) and ar_sel (order {meta['selected_p']}) test-half errors, step 1 and overall, and the powers: largest relative difference between the two passes "
                  f"{max(v for k_, v in ident.items() if k_ not in ('groups_equal', 'perfect_max_diff', 'oracle_loss_max')):.2e}; user groups equal: {ident['groups_equal']}; perfect-CSI rate "
                  f"{ident['perfect_max_diff']:.2e}; loss with the true channel {ident['oracle_loss_max']:.1e} (limit {t25.G15_REL:g})"])
    # G16: forced weights and the gain
    s25 = meta["selftest25"]
    worst16 = max(v for k_, v in s25.items() if k_ != "gain_normal_eq")
    gates.append([f"G16 new-method self-test {name}", worst16 <= SELFTEST_REL and s25["gain_normal_eq"] <= 1e-9,
                  f"blend_hold with weight 0 equals the model to {s25['w0_hold']:.2e}, with weight 1 equals hold to {s25['w1_hold']:.2e}; blend_holddd weight 0: {s25['w0_holddd']:.2e}, weight 1 "
                  f"equals hold_dd (q = {meta['holddd_q']:.2f}) to {s25['w1_holddd']:.2e}; gain 1 equals the model to {s25['gain1']:.2e} (limit {SELFTEST_REL:g}); the fitted gains solve their "
                  f"normal equation to {s25['gain_normal_eq']:.2e} (limit 1e-9); ar_ext chose order {meta['selected_p_ext']} of {meta['ext_grid']}; ar_vp forecasts with a non-finite value in "
                  f"{meta['vp_nonfinite_samples']} samples"])
    # G19 (revision 25b): the methods selected on the noisy future that coincide with a Task 20 method have exactly its per-sample errors; the recomputed candidates at the Task 20
    # choices are the Task 20 methods
    g19, c19 = meta["g19"], meta["choices25b"]
    done19 = [f"{r['method']} = {r['base']}" for r in g19["compared"] if r["applies"]]
    gates.append([f"G19 selection on noisy data {name}", g19["ok"],
                  f"ar_sel order: Task 20 {c19['ar_sel']['task20_order']}, noisy selection half {c19['ar_sel']['nz_order']}, first 16 samples {c19['ar_sel']['nz16_order']}; ar_dds (q, order): Task 20 "
                  f"({c19['ar_dds']['task20_q']}, {c19['ar_dds']['task20_order']}), noisy selection half ({c19['ar_dds']['nz_q']}, {c19['ar_dds']['nz_order']}), first 16 samples "
                  f"({c19['ar_dds']['nz16_q']}, {c19['ar_dds']['nz16_order']}); fixed order {c19['fixed_order']}; {g19['n_applicable']} per-sample comparisons with an equal choice "
                  f"({', '.join(done19) if done19 else 'none in this cell'}) and the recomputed ar_sel and ar_dds at the Task 20 choices: largest absolute difference of the per-sample errors "
                  f"(step 1 and overall) and of the blend weights {g19['worst']:.1e} (limit {t25.G19_ABS:g}, exact)"])
    meta["gate_rows"] = [[g, bool(o), s] for g, o, s in gates]
    meta.update(kind=kind, set=d, family=family, snr_db=snr, ratio=ratio, noise_mode=noise_mode, noise_seed=we.NOISE_SEED, power_reference=ms,
                block=NOISE_BLOCK, model_batch=MODEL_BATCH, autocast=AUTOCAST if kind == "wifo2" and DEVICE.type == "cuda" else "none", new_cell=bool(new_cell))
    if kind == "wifo1" and family == "WiFo-2":
        meta["flag"] = "25% (and 50%) is not the prediction ratio WiFo (first model) was trained for" if ratio != 0.5 else "50% is WiFo's own ratio"
    if kind == "wifo2" and family == "WiFo":
        meta["flag"] = ("WiFo-2 on a WiFo test set, history = horizon: the shapes (time samples, antennas, subcarriers) differ from those of the WiFo-2 test sets; "
                        "the released WiFo-2 code is used unchanged")
    return arrays, meta


def cell_w2(name, kind, d, snr, ratio, noise_mode):
    x, ms, _ = w2_clean(d)
    return compute_cell(name, kind, d, x, ms, snr, ratio, noise_mode, x.shape[0] // 2, "WiFo-2")


def group_cells(unit, kind, snr, ratio, noise_mode):
    """The cells (one unit file per WiFo-2 set) of one group (model, SNR, ratio, noise mode). Returns {set: unit name}."""
    names = {}
    for d in W2_SETS:
        name = f"{unit}_{d}_s{int(snr)}_r{N_PCT(ratio)}"
        names[d] = name
        if not run_unit(name, n_w2(d), lambda d=d, name=name: cell_w2(name, kind, d, snr, ratio, noise_mode)):
            break
        gc.collect()
    return names


# ---- gates that need no model
_n_cmp = t15.noise_check()
we.check_noise_blocking()
gate("G-noise: same noise as the WiFo study", True, f"noisy_stream equals wifo_eval.noisy_blocks bit for bit at 20 and 10 dB, for blocks of 1, 3 and 7 samples "
                                                      f"({_n_cmp} values); power reference = the whole test file; the noise is added to all time samples of a sample, only the "
                                                      "history reaches the models; seed " + str(we.NOISE_SEED))
_lt = t15.link_selftest()
gate("G5 link metric self-test", _lt["scalar_ok"] and _lt["loop_ok"] and _lt["constant_ok"],
     f"rho = 1 and no rate loss for a prediction that is the truth times a complex scalar: {_lt['scalar_ok']}; vectorised metric equals a plain loop "
     f"(largest difference {_lt['loop_worst']:.1e}): {_lt['loop_ok']}; hold on a constant channel gives rho = 1: {_lt['constant_ok']}")
_g9 = t17.g9_selftest()
_toy_q = ", ".join(f"q = {q:g}: estimate / truth {_g9['s2_toy_ratio_' + lab]:.3f}, mean gain {_g9['gain_signal_taps_mean_' + lab]:.3f} on the signal taps and "
                   f"{_g9['gain_noise_taps_mean_' + lab]:.3f} on the noise taps" for q, lab in zip(t17.QS, t17.QLAB))
gate("G9 noise-aware AR: self-test", _g9["equal_worst"] <= G9_EQUAL_REL and _g9["hold_equal"] <= G9_EQUAL_REL and _g9["roundtrip"] <= G9_ROUNDTRIP
     and 0.9 < _g9["s2_toy_ratio_q50"] < 1.1 and _g9["q_order_ok"] and _g9["gain_noise_taps_mean_q50"] < 0.2
     and all(_g9["gain_signal_taps_mean_" + lab] > 0.9 for lab in t17.QLAB),
     f"random histories (L = 8 and 12, every order of the grid, {_g9['cases']} cases): gain forced to 1, ar_dd against ar_sel {_g9['equal_worst']:.2e} (limit {G9_EQUAL_REL:g}), "
     f"hold_dd against hold {_g9['hold_equal']:.2e}, DFT round trip {_g9['roundtrip']:.2e} (limit {G9_ROUNDTRIP:g}); toy channel with 4 signal taps of 32 and noise variance 0.05: "
     + _toy_q)
_g12 = t20.g12_selftest()
gate("G12 stabilised AR: self-test", _g12["ok"],
     f"random AR coefficients, orders {_g12['orders']}, {_g12['cases']} cases: roots equal numpy.roots to {_g12['roots_vs_numpy_roots']:.1e}; rebuilding from the unmodified roots reproduces the "
     f"coefficients to {_g12['rebuild_rel']:.1e} (numpy.poly: {_g12['rebuild_rel_numpy_poly']:.1e}; limit {t20.G12_REBUILD_REL:g}); after the projection the largest modulus of a moved root "
     f"is 1 + {_g12['proj_modulus_excess']:.1e} and, for the roots of the rebuilt polynomial ({_g12['proj_recomputed_rows']} well-separated rows), 1 + {_g12['proj_recomputed_excess']:.1e} "
     f"(limit {t20.G12_MODULUS:g}); {100 * _g12['share_changed_min']:.0f} to {100 * _g12['share_changed_max']:.0f}% of the rows had a root outside; rows without one keep their coefficients "
     f"bit for bit: {_g12['unmodified_rows_equal']}; fit + roll equal baselines_wifo.predict_ar_joint bit for bit: {_g12['fit_roll_equal']}; on random series ({_g12['series_rows_unmodified']} "
     f"rows without and {_g12['series_rows_modified']} with a root outside) the rows without equal predict_ar_joint bit for bit (rows that differ: {_g12['series_mismatch_rows']})")
_g17 = t25.g17_selftest()
gate("G17 ar_vp and the new blends: self-test", _g17["ok"],
     f"ar_vp on noise-free exponentials (vector coefficients of full column rank, poles inside, on and outside the unit circle): relative error of the forecast {_g17['vp_exact_rel_L8']:.1e} "
     f"for 8 history samples and {_g17['vp_exact_rel_L12']:.1e} for 12 (limit {t25.VP_EXACT_REL:g}); the pseudo-inverse solution equals the ridge-free normal equations to "
     f"{_g17['vp_vs_normal_equations']:.1e}; the extended order grids {t25.AR_EXT_ORDERS} contain the standard grids: {_g17['grids_ok']}; random predictions: blend weight 0 equals the "
     f"model to {_g17['w0']:.1e}, weight 1 the predictor to {_g17['w1']:.1e}, gain 1 the model to {_g17['gain1']:.1e}; the fitted gain solves its normal equation to "
     f"{_g17['gain_normal_eq']:.1e} and beats both neighbours: {_g17['gain_neighbours_ok']}")
_g20 = t25.g20_selftest()
gate("G20 PAD predictor: self-test", _g20["ok"],
     f"ar_pad_g100 on noise-free taps in the angle-delay domain that are sums of 1 to N = history / 2 complex exponentials (poles on and near the unit circle, amplitudes 0.5 to 2), "
     f"through the unitary transform of the antenna and subcarrier axes, the square Prony system with the pseudo-inverse and the inverse transform: relative error of the forecast "
     f"{_g20['pad_exact_rel_L8']:.1e} for 8 history samples (N = 4) and {_g20['pad_exact_rel_L12']:.1e} for 12 (N = 6) (limit {t25.PAD_EXACT_REL:g}); transform round trip "
     f"{_g20['roundtrip']:.1e}; the kept taps hold at least the fraction g of the energy and are minimal, g = 1 keeps all: {_g20['mask_ok'] and _g20['kept_all_g100']}; g90 and g99 equal the "
     f"g100 forecast with the other taps zero to {_g20['masked_equal']:.1e}; one tap against a direct solve {_g20['direct_solve_rel']:.1e}")
_g21 = t25.g21_selftest()
gate("G21 SGCS: self-test", _g21["ok"],
     f"SGCS of the clean channel with itself differs from 1 by {_g21['self_minus_1']:.1e}; a different complex scalar on each subcarrier changes it by {_g21['scalar_per_subcarrier']:.1e} "
     f"(a different one on every sample, step and subcarrier: {_g21['scalar_per_entry']:.1e}; limit {t25.SGCS_TOL:g}); values in [0, 1]: {_g21['in_unit_interval']}; orthogonal antenna "
     f"vectors give {_g21['orthogonal_zero']:.1e}; a zero prediction gives {_g21['zero_prediction']:g}; equal to a plain loop to {_g21['loop_diff']:.1e}")
_mu = t17.mu_selftest()
gate("G11 multi-user metric: self-test", max(_mu["loop_worst_U3"], _mu["loop_worst_U1"]) <= 1e-12 and _mu["perfect_loss_max"] == 0.0
     and _mu["noise_prediction_has_loss"] and _mu["rate_rises_with_gamma"] and _mu["u1_vs_link_metrics"] <= G11_SAME_RUN and _mu["u1_perfect_vs_link_metrics"] <= G11_SAME_RUN,
     f"vectorised rate equals plain loops over group, step, subcarrier, user (U = 3: {_mu['loop_worst_U3']:.1e}, U = 1: {_mu['loop_worst_U1']:.1e} bit/s/Hz); "
     f"the true channel as prediction gives loss exactly {_mu['perfect_loss_max']:g}; a noise prediction loses rate: {_mu['noise_prediction_has_loss']}; rate rises with gamma: "
     f"{_mu['rate_rises_with_gamma']}; U = 1 against task15b_core.link_metrics: {_mu['u1_vs_link_metrics']:.1e}, perfect CSI {_mu['u1_perfect_vs_link_metrics']:.1e}")

# %%
# ---------------------------------------------------------------- 6. U1 and U1c: the cells on the WiFo-2 sets
GROUPS = {}                                                   # group -> {set: unit name}


def u1():
    if "U1" not in ONLY:
        return
    for snr in SNRS_U1:
        for ratio in RATIOS:
            g = f"u1_s{int(snr)}_r{N_PCT(ratio)}"
            GROUPS[g] = group_cells("u1", "wifo2", snr, ratio, "dataset")


def u1c():
    if "U1c" not in ONLY:
        return
    note("U1c: WiFo (first model) at prediction ratio 25% is outside the ratio it was trained for; 50% on 16 time samples is its own setting")
    for ratio in RATIOS:
        g = f"u1c_s20_r{N_PCT(ratio)}"
        GROUPS[g] = group_cells("u1c", "wifo1", 20.0, ratio, "dataset")


guard("U1", u1)
guard("U1c", u1c)

# %%
# ---------------------------------------------------------------- 7. U3: WiFo (first model) on its own 18 test sets
U3_NAMES = {}


def u3_cell(d):
    src, ms = w1_source(d)
    arrays, meta = compute_cell(f"u3_{d}", "wifo1", d, src, ms, 20.0, 0.5, "dataset", src.n // 2, "WiFo")
    src.close()
    return arrays, meta


def u3():
    if "U3" not in ONLY:
        return
    for d in W1_SETS:
        n = TINY_N if TINY else W1["sets"][d]["n"]
        U3_NAMES[d] = f"u3_{d}"
        if not run_unit(U3_NAMES[d], n, lambda d=d: u3_cell(d)):
            break
        gc.collect()


guard("U3", u3)

# %%
# ---------------------------------------------------------------- 8. U3b: WiFo-2 on the 18 WiFo test sets (history = horizon, 20 dB)
U3B_NAMES = {}


def u3b_shape_check(d, src):
    """G18: the released WiFo-2 code accepts the shape of this WiFo test set unchanged: two noisy samples go through the notebook's own WiFo-2 path (the temporal mask is
    checked inside wifo2_predict_fn); the output must have the shape [2, 2, fut, A, K] and be finite."""
    T, A, K = src.T, src.A, src.K
    L = t15.hist_len(T, 0.5)
    clean = np.ascontiguousarray(src[0:2]).astype(np.float32)
    ms_ = float(np.mean(clean.astype(np.float64) ** 2))
    noisy = clean + np.random.default_rng(25).standard_normal(clean.shape).astype(np.float32) * np.float32(np.sqrt(ms_ * 10.0 ** (-2.0)))
    try:
        pred = t15.wifo2_predict_fn(get_w2(), DEVICE, 0.5, T, dataset=d)(noisy)
        ok = tuple(pred.shape) == (2, 2, T - L, A, K) and bool(np.isfinite(pred).all())
        detail = f"{d}: T = {T}, A = {A}, K = {K}, history {L}: WiFo-2 {W2_SIZE} output {tuple(pred.shape)}, finite {bool(np.isfinite(pred).all())}"
    except Exception as e:
        ok, detail = False, f"{d}: T = {T}, A = {A}, K = {K}: WiFo-2 raised {type(e).__name__}: {str(e)[:300]}"
    gate(f"G18 WiFo-2 shape check {d}", ok, detail)
    return ok


def u3b_cell(d):
    src, ms = w1_source(d)
    if not u3b_shape_check(d, src):
        src.close()
        raise RuntimeError(f"STOP: the released WiFo-2 code does not accept the shape of {d}")
    arrays, meta = compute_cell(f"u3b_{d}", "wifo2", d, src, ms, 20.0, 0.5, "dataset", src.n // 2, "WiFo", new_cell=True)
    src.close()
    return arrays, meta


def u3b():
    if "U3b" not in ONLY:
        return
    for d in W1_SETS:
        n = TINY_N if TINY else W1["sets"][d]["n"]
        U3B_NAMES[d] = f"u3b_{d}"
        if not run_unit(U3B_NAMES[d], n, lambda d=d: u3b_cell(d)):
            break
        gc.collect()


guard("U3b", u3b)

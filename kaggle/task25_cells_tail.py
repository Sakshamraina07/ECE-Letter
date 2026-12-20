# %%
# ---------------------------------------------------------------- 8. statistics, tables, files, zip and the verdict (ONE cell: the last printed line is the verdict)
def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


lines = []


def out(s=""):
    print(s)
    lines.append(s)


def cell_units():
    """Every finished cell unit file: (unit name, group, set)."""
    res = []
    for g, names in GROUPS.items():
        for d, nm in names.items():
            if unit_done(nm, n_w2(d)):
                res.append((nm, g, d))
    for d, nm in U3_NAMES.items():
        if unit_done(nm, TINY_N if TINY else W1["sets"][d]["n"]):
            res.append((nm, "u3_s20_r50", d))
    for d, nm in U3B_NAMES.items():
        if unit_done(nm, TINY_N if TINY else W1["sets"][d]["n"]):
            res.append((nm, "u3b_s20_r50", d))
    return res


f4 = lambda v: f"{v:.4f}"
CELLS_ROWS, DIFF_ROWS, ORDER_ROWS, AUTO_ROWS, WEIGHT_ROWS, NOISE_ROWS, RATE_ROWS, RATED_ROWS = [], [], [], [], [], [], [], []
G10_ROWS, G11_ROWS, G12_ROWS, G13_ROWS, TIMING_ROWS = [], [], [], [], []
G14_ROWS, G15_ROWS, G16_ROWS, EXT_ROWS, GAIN_ROWS = [], [], [], [], []
CHOICE_ROWS, SGCS_ROWS, GRAM_ROWS, G19_ROWS = [], [], [], []                      # revision 25b
STEP_ROWS, RSTEP_ROWS, CORR_ROWS, TIMAR_ROWS, ROBUST_ROWS, ROOT_ROWS = [], [], [], [], [], []
TABLE = {}                                                    # (group, set) -> what the printed tables need
BOOT_CACHE = {}
t_stats = time.time()
_units = cell_units()
for _k, (_nm, _g, _d) in enumerate(_units, 1):
    _arr, _meta = t15.load_unit(unit_path(_nm), upcast=True)
    _rows = t25.cell_rows25(_arr, _meta)
    for _m, _s1, _ov in _rows:
        CELLS_ROWS.append([_g, _nm, _d, _meta["family"], _meta["kind"], _meta["snr_db"], _meta["ratio"], _meta["noise_mode"], _meta["n"], _meta["n_sel"], _meta["n_test"],
                           _meta["selected_p"], _meta["selected_p_dd"], f"{_meta['selected_q_dd']:.2f}", _meta["selected_p_ddk"], _meta["auto_choice"],
                           _meta["selected_p_dds"], f"{_meta['selected_q_dds']:.2f}", _meta["selected_p_ddr"], f"{_meta['selected_q_ddr']:.2f}", _m, f4(_s1), f4(_ov)])
    _diffs = t25.nmse_diff_rows25(_arr, _meta, BOOT_CACHE)
    for _r in _diffs:
        DIFF_ROWS.append([_g, _nm, _d, _r[0], _r[1], _r[2]] + [f4(v) for v in _r[3:10]] + [_r[10]])
    for _r in t20.order_rows20(_meta):
        ORDER_ROWS.append([_g, _nm, _d, _r[0], _r[1], _r[2] if _r[2] == "" else f"{_r[2]:.2f}", _r[3], f"{_r[4]:.8f}", _r[5], _r[6]])
    for _r in t25.ext_rows(_meta):
        EXT_ROWS.append([_g, _nm, _d, _r[0], f"{_r[1]:.8f}", _r[2], _r[3], _meta["selected_p"]])
    for _r in t25.gain_rows(_arr):
        GAIN_ROWS.append([_g, _nm, _d, _r[0], _r[1], f"{_r[2]:.6f}"])
    for _r in t25.weight_rows25(_arr):
        WEIGHT_ROWS.append([_g, _nm, _d, _r[0], _r[1], f"{_r[2]:.6f}"])
    for _r in t25.choice_rows25(_meta):
        CHOICE_ROWS.append([_g, _nm, _d] + list(_r))
    for _r in t25.sgcs_rows25(_arr, _meta):
        SGCS_ROWS.append([_g, _nm, _d, _r[0], _r[1], f"{_r[2]:.6f}"])
    for _r in t25.gram_rows25(_meta):
        GRAM_ROWS.append([_g, _nm, _d, _r[0], _r[1]] + [f"{v:.6g}" for v in _r[2:]])
    _g19 = _meta["g19"]
    for _c in _g19["compared"]:
        G19_ROWS.append([_g, _nm, _d, "per_sample_error", _c["method"], _c["base"], _c["applies"], f"{_c['max_abs_step1']:.3e}", f"{_c['max_abs_overall']:.3e}"])
    for _c in _g19["weights"]:
        G19_ROWS.append([_g, _nm, _d, "blend_weight", _c["kind"], _c["base"], _c["applies"], f"{_c['max_abs']:.3e}", ""])
    for _c in _g19["recomputed"]:
        G19_ROWS.append([_g, _nm, _d, "recomputed_at_task20_choice", _c["method"], _c["method"], True, f"{_c['max_abs_step1']:.3e}", f"{_c['max_abs_overall']:.3e}"])
    AUTO_ROWS.append([_g, _nm, _d, _meta["selected_p"], _meta["selected_p_dd"], f"{_meta['selected_q_dd']:.2f}", _meta["auto_choice"], f"{_meta['score_ar_sel']:.8f}",
                      f"{_meta['score_ar_dd']:.8f}", f"{_meta['score_ar_dd'] - _meta['score_ar_sel']:+.8f}", _meta["selected_p_dds"], f"{_meta['selected_q_dds']:.2f}",
                      f"{_meta['score_ar_dds']:.8f}", _meta["selected_p_ddr"], f"{_meta['selected_q_ddr']:.2f}", f"{_meta['score_ar_dds_refl']:.8f}"])
    _suffix = "dd" if _meta["auto_choice"] == "ar_dd" else "std"
    for _kind in ("fit_std", "w16_std", "fit_dd", "w16_dd", "fit_dds", "w16_dds"):
        for _s, _v in enumerate(_arr["w." + _kind], 1):
            WEIGHT_ROWS.append([_g, _nm, _d, _kind, _s, f"{_v:.6f}"])
    for _kind in ("fit", "w16"):
        for _s, _v in enumerate(_arr[f"w.{_kind}_{_suffix}"], 1):
            WEIGHT_ROWS.append([_g, _nm, _d, _kind + "_auto", _s, f"{_v:.6f}"])
    for _r in t17.noise_rows(_meta):
        NOISE_ROWS.append([_g, _nm, _d, _meta["snr_db"], f"{_meta['noise_variance_true']:.8f}", _r[0], f"{_r[1]:.2f}", _r[2]] + [f4(v) for v in _r[3:]])
    for _r in t25.step_rows25(_meta):
        STEP_ROWS.append([_g, _nm, _d, _r[0], _r[1], f4(_r[2])])
    for _r in t25.rate_step_rows25(_meta):
        RSTEP_ROWS.append([_g, _nm, _d, _r[0], _r[1], _r[2], f"{_r[3]:.6f}", f"{_r[4]:.6f}"])
    for _r in t20.corr_rows20(_arr, _meta):
        CORR_ROWS.append([_g, _nm, _d, _r[0], _r[1], f"{_r[2]:.6f}", f"{_r[3]:.6f}"])
    _tr = t20.timing_ar_row20(_meta)
    TIMAR_ROWS.append([_g, _nm, _d, _tr[0], _tr[1], _tr[2], _tr[3]] + [f"{v:.4f}" for v in _tr[4:]] + [_meta["selected_p"], _meta["selected_p_dd"], f"{_meta['selected_q_dd']:.2f}",
                                                                                                   _meta["selected_p_dds"], f"{_meta['selected_q_dds']:.2f}"])
    _mp = t25.mu_point_rows25(_arr, _meta)
    for _r in _mp:
        RATE_ROWS.append([_g, _nm, _d] + [_r[0], _r[1], _r[2], _r[3]] + [f"{v:.6f}" for v in _r[4:]])
    for _r in t25.mu_diff_rows25(_arr, _meta):
        RATED_ROWS.append([_g, _nm, _d, _r[0], _r[1], _r[2], _r[3], _r[4]] + [f"{v:.6f}" for v in _r[5:8]] + [_r[8]])
    for _gm, _st, _a, _b, _c in _meta.get("g10", []):
        G10_ROWS.append([_g, _nm, _d, _gm, _st, f4(_a), f4(_b), f"{_c:+.5f}", _meta.get("g10_source", "")])
    for _gm, _kd, _a, _b, _c, _t in _meta.get("g11_ref", []):
        G11_ROWS.append([_g, _nm, _d, _gm, _kd, f"{_a:.6f}", f"{_b:.6f}", f"{_c:+.2e}", f"{_t:.2e}", "multi-user code with U = 1 against the Task 15b rate loss at 10 dB"])
    for _gm, _v in _meta.get("g11_same_run_max_diff", {}).items():
        G11_ROWS.append([_g, _nm, _d, _gm, "same arrays, task15b_core.link_metrics", "", "", f"{_v:.2e}", f"{G11_SAME_RUN:.0e}", "largest |rate difference| over samples and steps, 10 dB"])
    _g12 = _meta["g12"]
    G12_ROWS.append([_g, _nm, _d, _g12["rows_unmodified"], _g12["rows_modified"], _g12["mismatch_rows"], f"{_g12['max_projected_excess']:.2e}", f"{_g12['max_reflected_excess']:.2e}",
                     f"{_g12['max_residual']:.2e}", _g12["candidate_blocks"]])
    for _gm, _st, _a, _b, _c in _meta.get("g13_nmse", []):
        G13_ROWS.append([_g, _nm, _d, "nmse_db", _gm, _st, f4(_a), f4(_b), f"{_c:+.5f}", f"{t20.G13_LIMIT_DB:g}", _meta.get("g13_source", "")])
    for _key, _st, _a, _b, _c, _t in _meta.get("g13_rate", []):
        G13_ROWS.append([_g, _nm, _d, "rate", _key, _st, f"{_a:.6f}", f"{_b:.6f}", f"{_c:+.2e}", f"{_t:.2e}", _meta.get("g13_source", "")])
    for _r in t25.robust_rows25(_arr):
        ROBUST_ROWS.append([_g, _nm, _d, _r[0], f"{_r[1]:.4f}", _r[2], _r[3]])
    for _gm, _st, _a, _b, _c in _meta.get("g14_nmse", []):
        G14_ROWS.append([_g, _nm, _d, "nmse_db", _gm, _st, f4(_a), f4(_b), f"{_c:+.5f}", f"{t25.G14_LIMIT_DB:g}", _meta.get("g14_source", "")])
    for _key, _st, _a, _b, _c, _t in _meta.get("g14_rate", []):
        G14_ROWS.append([_g, _nm, _d, "rate", _key, _st, f"{_a:.6f}", f"{_b:.6f}", f"{_c:+.2e}", f"{_t:.2e}", _meta.get("g14_source", "")])
    _i15, _s16 = _meta["g15"], _meta["selftest25"]
    G15_ROWS.append([_g, _nm, _d] + [f"{_i15[k_]:.2e}" for k_ in ("model_e1", "model_eo", "hold_e1", "hold_eo", "hold_dd_e1", "hold_dd_eo", "ar_sel_e1", "ar_sel_eo", "power_step1", "power_overall",
                                                                   "power_all", "perfect_max_diff", "oracle_loss_max")] + [_i15["groups_equal"]])
    G16_ROWS.append([_g, _nm, _d] + [f"{_s16[k_]:.2e}" for k_ in ("w0_hold", "w1_hold", "w0_holddd", "w1_holddd", "gain1", "gain_normal_eq")]
                    + [_meta["holddd_q_label"], _meta["selected_p_ext"], _meta["selected_p"], _meta["vp_nonfinite_samples"]])
    for _r in t20.root_rows(_meta):
        ROOT_ROWS.append([_g, _nm, _d, _r[0], _r[1], _r[2], _r[3], f"{_r[4]:.6f}", f"{_r[5]:.6f}", f"{_r[6]:.6f}"])
    TIMING_ROWS.append([_nm, _meta["n"], _meta["device"], f"{_meta['model_seconds']:.1f}", f"{_meta['classical_seconds']:.1f}", f"{_meta['noise_aware_seconds']:.1f}",
                        f"{_meta['stabilised_seconds']:.1f}", f"{_meta['mu_seconds']:.1f}", f"{_meta['seconds_total']:.1f}", f"{_meta['pass1_seconds']:.1f}", f"{_meta['new_seconds']:.1f}"]
                       + [f"{_meta['new_parts_seconds'][k_]:.1f}" for k_ in ("hold", "hold_dd", "ar_ext", "ar_vp", "stats", "score")] + [f"{_meta['new_mu_seconds']:.1f}"]
                       + [f"{_meta['new_parts_seconds'][k_]:.1f}" for k_ in ("dds", "dds_stats", "pad", "pad_score", "gram")] + [f"{_meta['new_sgcs_seconds']:.1f}"])
    TABLE[(_g, _d)] = dict(rows={m: (s1, ov) for m, s1, ov in _rows}, meta=_meta, rate={(r[0], r[1], r[2]): r for r in _mp},
                           diff={(r[0], r[1], r[2]): (r[3], r[10]) for r in _diffs}, gains=(_arr["w.gain_fit"], _arr["w.gain_w16"]),
                           sgcs={m_: (float(np.mean(_arr["sgcs.s1." + m_])), float(np.mean(_arr["sgcs.step." + m_]))) for m_ in t25.SGCS_METHODS})
    del _arr
    if _k % 10 == 0:
        log(f"statistics: {_k}/{len(_units)} cells ({time.time() - t_stats:.0f} s)")
STATS_SECONDS = time.time() - t_stats

write_csv("kaggle_task25_cells.csv", ["group", "unit", "set", "family", "model", "snr_db", "ratio", "noise_mode", "n", "n_sel", "n_test", "selected_p_ar_sel",
                                      "selected_p_ar_dd", "selected_q_ar_dd", "selected_p_ar_ddk", "ar_auto_choice", "selected_p_ar_dds", "selected_q_ar_dds",
                                      "selected_p_ar_dds_refl", "selected_q_ar_dds_refl", "method", "step1_db", "overall_db"], CELLS_ROWS)
write_csv("kaggle_task25_diffs.csv", ["group", "unit", "set", "statistic", "method_a", "method_b", "a_minus_b_db", "paired_lo", "paired_hi", "block_lo", "block_hi",
                                      "wide_lo", "wide_hi", "verdict"], DIFF_ROWS)
write_csv("kaggle_task25_orders.csv", ["group", "unit", "set", "predictor", "q_label", "q", "order_p", "selection_score_overall_ratio", "selected", "selected_within_q"], ORDER_ROWS)
write_csv("kaggle_task25_auto.csv", ["group", "unit", "set", "selected_p_ar_sel", "selected_p_ar_dd", "selected_q_ar_dd", "ar_auto_choice", "score_ar_sel", "score_ar_dd",
                                     "score_dd_minus_sel", "selected_p_ar_dds", "selected_q_ar_dds", "score_ar_dds", "selected_p_ar_dds_refl", "selected_q_ar_dds_refl",
                                     "score_ar_dds_refl"], AUTO_ROWS)
write_csv("kaggle_task25_weights.csv", ["group", "unit", "set", "kind", "step", "weight_on_predictor"], WEIGHT_ROWS)
write_csv("kaggle_task25_noise_estimate.csv", ["group", "unit", "set", "snr_db", "noise_variance_true", "q_label", "q", "chosen", "estimate_over_true_mean",
                                               "estimate_over_true_median", "estimate_over_true_p5", "estimate_over_true_p95", "fraction_taps_with_zero_gain", "mean_gain"], NOISE_ROWS)
write_csv("kaggle_task25_steps.csv", ["group", "unit", "set", "method", "step", "nmse_db"], STEP_ROWS)
write_csv("kaggle_task25_rate_steps.csv", ["group", "unit", "set", "users", "method", "step", "rate_loss_10db", "rate_perfect_10db"], RSTEP_ROWS)
write_csv("kaggle_task25_corr.csv", ["group", "unit", "set", "pair", "step", "corr_test", "corr_fit"], CORR_ROWS)
write_csv("kaggle_task25_timing_ar.csv", ["group", "unit", "set", "n", "candidates_ar_sel", "candidates_ar_dd", "candidates_ar_dds", "ar_sel_fit_forecast_s_per_1000",
                                          "ar_sel_search_s_per_1000", "ar_dd_fit_forecast_s_per_1000", "ar_dd_search_s_per_1000", "ar_dd_transform_gain_part_s_per_1000",
                                          "ar_dds_fit_forecast_s_per_1000", "ar_dds_search_s_per_1000", "ar_dds_root_step_s_per_1000", "ar_dds_search_root_step_s_per_1000",
                                          "ar_sel_s_fit_forecast_s_per_1000", "ar_sel_s_root_step_s_per_1000", "selected_p_ar_sel", "selected_p_ar_dd", "selected_q_ar_dd",
                                          "selected_p_ar_dds", "selected_q_ar_dds"], TIMAR_ROWS)
write_csv("kaggle_task25_rate.csv", ["group", "unit", "set", "users", "gamma_db", "method", "n_groups", "rate_loss_step1", "rate_loss_horizon_average",
                                     "rate_perfect_step1", "rate_perfect_horizon_average"], RATE_ROWS)
write_csv("kaggle_task25_rate_diffs.csv", ["group", "unit", "set", "users", "gamma_db", "statistic", "method_a", "method_b", "a_minus_b", "lo", "hi", "verdict"], RATED_ROWS)
write_csv("kaggle_task25_robust.csv", ["group", "unit", "set", "method", "median_overall_nmse_db", "n_test_samples_overall_error_above_signal_power", "n_test"], ROBUST_ROWS)
write_csv("kaggle_task25_roots.csv", ["group", "unit", "set", "method", "q_label", "order_p", "n_test", "share_test_samples_with_root_outside",
                                      "median_largest_root_modulus", "max_largest_root_modulus"], ROOT_ROWS)
write_csv("kaggle_task25_g10.csv", ["group", "unit", "set", "method", "statistic", "here_db", "task15b_db", "difference_db", "reference"], G10_ROWS)
write_csv("kaggle_task25_g11.csv", ["group", "unit", "set", "method", "kind", "here", "task15b", "difference", "tolerance", "what"], G11_ROWS)
write_csv("kaggle_task25_g12.csv", ["group", "unit", "set", "fits_without_root_outside", "fits_moved", "rows_not_bit_equal_to_ar_dd_or_ar_sel", "max_moved_root_modulus_minus_1",
                                    "max_reflected_root_modulus_minus_1", "max_rebuilt_polynomial_residual", "candidate_blocks"], G12_ROWS)
write_csv("kaggle_task25_g13.csv", ["group", "unit", "set", "kind", "method_or_key", "statistic", "here", "task17", "difference", "tolerance", "reference"], G13_ROWS)
write_csv("kaggle_task25_timing.csv", ["unit", "n", "device", "model_s", "classical_s", "noise_aware_s", "stabilised_s", "multi_user_s", "total_s", "first_pass_s", "second_pass_s",
                                       "second_hold_s", "second_hold_dd_s", "second_ar_ext_s", "second_ar_vp_s", "second_blend_stats_s", "second_scoring_s", "second_multi_user_s",
                                       "second_ar_dds_candidates_s", "second_ar_dds_scoring_stats_s", "second_pad_s", "second_pad_scoring_s", "second_gram_diagonal_s", "second_sgcs_s"], TIMING_ROWS)
write_csv("kaggle_task25_g14.csv", ["group", "unit", "set", "kind", "method_or_key", "statistic", "here", "task20", "difference", "tolerance", "reference"], G14_ROWS)
write_csv("kaggle_task25_g15.csv", ["group", "unit", "set", "model_step1_rel", "model_overall_rel", "hold_step1_rel", "hold_overall_rel", "hold_dd_step1_rel", "hold_dd_overall_rel",
                                    "ar_sel_step1_rel", "ar_sel_overall_rel", "power_step1_rel", "power_overall_rel", "power_all_rel", "perfect_rate_max_abs_diff", "oracle_loss_max",
                                    "groups_equal"], G15_ROWS)
write_csv("kaggle_task25_g16.csv", ["group", "unit", "set", "weight0_hold_vs_model", "weight1_hold_vs_hold", "weight0_holddd_vs_model", "weight1_holddd_vs_hold_dd", "gain1_vs_model",
                                    "gain_normal_equation", "holddd_q_label", "selected_p_ar_ext", "selected_p_ar_sel", "ar_vp_samples_nonfinite"], G16_ROWS)
write_csv("kaggle_task25_ext_orders.csv", ["group", "unit", "set", "order_p", "selection_score_overall_ratio", "selected", "in_standard_grid", "selected_p_ar_sel"], EXT_ROWS)
write_csv("kaggle_task25_gains.csv", ["group", "unit", "set", "kind", "step", "gain"], GAIN_ROWS)
write_csv("kaggle_task25_nz_choices.csv", ["group", "unit", "set", "method", "task20_q", "task20_order", "noisy_q", "noisy_order", "noisy16_q", "noisy16_order",
                                           "noisy_same_as_task20", "noisy16_same_as_task20"], CHOICE_ROWS)
write_csv("kaggle_task25_sgcs.csv", ["group", "unit", "set", "method", "step_0_is_the_mean_over_steps", "sgcs_mean_over_test_half"], SGCS_ROWS)
write_csv("kaggle_task25_gram_diag.csv", ["group", "unit", "set", "order_p", "n_samples", "median_over_samples_of_mean_diagonal", "p5_of_mean_diagonal", "p95_of_mean_diagonal",
                                          "median_of_smallest_diagonal_entry", "smallest_diagonal_entry_over_samples", "ridge", "median_ridge_over_mean_diagonal"], GRAM_ROWS)
write_csv("kaggle_task25_g19.csv", ["group", "unit", "set", "kind", "method", "compared_with", "choices_coincide", "max_abs_difference_step1", "max_abs_difference_overall"], G19_ROWS)
write_csv("kaggle_task25_sets.csv", ["set", "family", "bytes", "file_check", "shape", "n_used", "power_reference", "power_reference_of", "source"],
          [[r["set"], r["family"], r["bytes"], r["sha256_ok"], r["shape"], r["n_used"], f"{r['power_reference']:.12f}", r["power_reference_of"], r["source"]]
           for r in SETS_ROWS])
write_csv("kaggle_task25_preflight.csv", ["what", "file", "bytes_in_manifest", "status"], PREFLIGHT or [])
write_csv("kaggle_task25_gates.csv", ["gate", "status", "detail"], GATE_ROWS)
log(f"tables: {len(CELLS_ROWS)} cell rows from {len(TABLE)} cells, {len(DIFF_ROWS)} NMSE difference rows, {len(RATE_ROWS)} rate rows, {len(RATED_ROWS)} rate difference rows, "
    f"{len(STEP_ROWS)} per-step NMSE rows, {len(RSTEP_ROWS)} per-step rate rows, {len(CORR_ROWS)} correlation rows, {len(ROBUST_ROWS)} robustness rows, {len(ROOT_ROWS)} root rows, "
    f"{len(G14_ROWS)} G14 rows, {len(GAIN_ROWS)} gain rows, {len(CHOICE_ROWS)} choice rows, {len(SGCS_ROWS)} SGCS rows, {len(G19_ROWS)} G19 rows; "
    f"statistics took {STATS_SECONDS:.0f} s")

out("=" * 118)
out(f"TASK 25 (revision {t25.REVISION}), MODE {MODE}, WiFo-2 size {W2_SIZE}, device {DEVICE} {TORCH_AFTER['names']}, torch {torch.__version__}, timm {pkg('timm')}")
if TINY:
    out(f"MODE = TINY: {TINY_N} samples per set. THE NUMBERS BELOW ARE NOT RESULTS: they test the notebook.")
out("Gates:")
_per_cell = ("G5 blend self-test ", "G9 noise-aware AR ", "G10 Task 15b values ", "G11 multi-user rate, U = 1 ", "G12 stabilised AR ", "G13 Task 17 values ", "G14 Task 20 values ",
             "G15 second pass ", "G16 new-method self-test ", "G19 selection on noisy data ", "G18 WiFo-2 shape check ")
for g, st_, det in GATE_ROWS:
    if not g.startswith(_per_cell):
        out(f"  {g}: {st_}: {det[:260]}")
for _p in _per_cell:
    _rs = [(g, s) for g, s, _ in GATE_ROWS if g.startswith(_p)]
    out(f"  {_p.strip()} (one per cell): {sum(1 for _, s in _rs if s == 'passed')} of {len(_rs)} cells passed")
_w10 = max([abs(float(r[7])) for r in G10_ROWS], default=float("nan"))
_w11 = max([abs(float(r[7])) for r in G11_ROWS if r[4] != "same arrays, task15b_core.link_metrics"], default=float("nan"))
_w11s = max([float(r[7]) for r in G11_ROWS if r[4] == "same arrays, task15b_core.link_metrics"], default=float("nan"))
_w13n = max([abs(float(r[8])) for r in G13_ROWS if r[3] == "nmse_db"], default=float("nan"))
_w13r = max([abs(float(r[8])) / float(r[9]) for r in G13_ROWS if r[3] == "rate"], default=float("nan"))
out(f"  G10: largest |difference| to the Task 15b values over all cells, five methods, step 1 and overall: {_w10:.5f} dB (limit {G10_DB} dB)")
out(f"  G11: largest |difference| of the rate loss at 10 dB to the Task 15b csv: {_w11:.2e} bit/s/Hz; against link_metrics on the same arrays: {_w11s:.2e}")
out(f"  G12: fitted AR models without a root outside the unit circle: {sum(r[3] for r in G12_ROWS)}, moved: {sum(r[4] for r in G12_ROWS)}; rows not bit-equal to ar_dd / ar_sel: "
    f"{sum(r[5] for r in G12_ROWS)}; largest modulus of a moved root minus 1: {max([float(r[6]) for r in G12_ROWS], default=float('nan')):.1e} (limit {t20.G12_MODULUS:g})")
out(f"  G13: largest |difference| of the 16 Task 17 methods to the Task 17 values: {_w13n:.5f} dB (limit {t20.G13_LIMIT_DB} dB); largest rate difference as a share of its tolerance: {_w13r:.3f}")
_w14n = max([abs(float(r[8])) for r in G14_ROWS if r[3] == "nmse_db"], default=float("nan"))
_w14r = max([abs(float(r[8])) / float(r[9]) for r in G14_ROWS if r[3] == "rate"], default=float("nan"))
_w15 = max([max(float(v) for v in r[3:14]) for r in G15_ROWS], default=float("nan"))
_w16 = max([max(float(v) for v in r[3:8]) for r in G16_ROWS], default=float("nan"))
out(f"  G14: largest |difference| of the 21 Task 20 methods to the Task 20 values (FULL: the 60 Task 20 cells, packed values; TINY: replay of Task 20's own code): {_w14n:.5f} dB (limit {t25.G14_LIMIT_DB} dB); largest rate difference as a share of its tolerance: {_w14r:.3f}; "
    f"{len(G14_ROWS)} values compared")
out(f"  G15: largest relative difference between the second pass and the first (errors, powers; 0 expected): {_w15:.2e}; user groups equal in {sum(1 for r in G15_ROWS if r[16] is True)} of {len(G15_ROWS)} cells")
out(f"  G16: largest relative deviation of blend weight 0 / weight 1 / gain 1 from the model / predictor: {_w16:.2e} (limit {t25.SELFTEST_REL:g})")
_w19 = max([max(float(r[7]), float(r[8]) if r[8] != "" else 0.0) for r in G19_ROWS if r[6] is True], default=float("nan"))
_n19 = sum(1 for r in G19_ROWS if r[3] == "per_sample_error" and r[6] is True)
out(f"  G19: largest absolute difference between a method selected on noisy data (or a fixed setting) and the Task 20 method it coincides with, per-sample errors and weights, over "
    f"{_n19} comparisons with an equal choice and the recomputed Task 20 methods: {_w19:.1e} (limit {t25.G19_ABS:g}, exact)")
out("\nPower reference of the noise: the mean of the squares over the WHOLE test file (the convention of the WiFo study, wifo_eval.noisy_blocks). The noise is added "
    "to all time samples; the models see the history only. Multi-user channels are scaled so that the file mean square per complex entry is 1.")

GROUP_TITLE = {"u1": "U1 WiFo-2", "u1c": "U1c WiFo (first model) on the WiFo-2 sets", "u3": "U3 WiFo (first model) on its own sets", "u3b": "U3b WiFo-2 on the WiFo sets"}
METHODS_SHOWN = ["hold", "ar_sel", "ar_dd", "ar_dds", "ar_auto", "model", "blend_fit", "blend_dd_fit", "blend_dds_fit"]
DIAG_SHOWN = ["blend_w16", "blend_dd_w16", "blend_dds_w16", "blend_auto_fit", "blend_auto_w16", "ar_sel_s", "ar_dds_refl", "ar_ddk", "hold_dd"] + list(t17.DD_DIAG)
MODEL_NAME = {"wifo2": f"WiFo-2 {W2_SIZE}", "wifo1": "WiFo"}
NEW_SHOWN = ["model", "blend_fit", "blend_dds_fit", "ar_sel", "hold"] + t25.NEW_NMSE
PAIR_SHOWN = t25.NEW_NMSE_PAIRS
SHOWN_B = [("selection without clean data (ar_sel / ar_dds on the noisy selection half: _nz; on its first 16 samples: _nz16) and fixed settings (history / 2; q 0.10, 0.25, 0.50)",
            ["ar_sel", "ar_sel_nz", "ar_sel_nz16", "ar_fix", "ar_dds", "ar_dds_nz", "ar_dds_nz16", "ar_dds_fq10", "ar_dds_fq25", "ar_dds_fq50"]),
           ("blends with the model", ["model", "blend_fit", "blend_nz_fit", "blend_nz16", "blend_dds_fit", "blend_dds_nz_fit", "blend_dds_nz16", "blend_holddd_nz_fit", "blend_holddd_nz16"]),
           ("more controls and PAD", ["blend_hold_w16", "model_gain_w16", "blend_ext_fit", "blend_ar_hold_fit", "blend_dds_holddd_fit", "ar_vp", "ar_pad_g90", "ar_pad_g99", "ar_pad_g100"])]
PAIR_CHUNKS_B = [t25.NEW_NMSE_PAIRS_B[k:k + 5] for k in range(0, len(t25.NEW_NMSE_PAIRS_B), 5)]
RATE_B = ["model", "blend_dds_fit"] + t25.NEW_MU_B
for g in list(GROUPS) + ["u3_s20_r50", "u3b_s20_r50"]:
    sets = [d for d in (W2_SETS if g in GROUPS else list(U3_NAMES if g == "u3_s20_r50" else U3B_NAMES)) if (g, d) in TABLE]
    if not sets:
        continue
    m0 = TABLE[(g, sets[0])]["meta"]
    out(f"\n===== {GROUP_TITLE[g.split('_')[0]]}: SNR {m0['snr_db']:g} dB, ratio {N_PCT(m0['ratio'])}% ({m0['L']} observed, {m0['fut']} predicted), model {MODEL_NAME[m0['kind']]} =====")
    if m0.get("flag"):
        out(f"  FLAG: {m0['flag']}")
    for title, ix in (("overall NMSE dB, test half (clean target)", 1), ("step 1 NMSE dB, test half", 0)):
        for shown in (METHODS_SHOWN, DIAG_SHOWN):
            out(f"  {title}" + ("" if shown is METHODS_SHOWN else " (more methods and diagnostics)"))
            out(f"  {'set':<11} {'p':>2} {'pdd':>3} {'qdd':>4} {'pds':>3} {'qds':>4} {'auto':>6} " + " ".join(f"{x:>13}" for x in shown))
            for d in sets:
                t = TABLE[(g, d)]
                out(f"  {d:<11} {t['meta']['selected_p']:>2} {t['meta']['selected_p_dd']:>3} {t['meta']['selected_q_dd']:>4.2f} {t['meta']['selected_p_dds']:>3} "
                    f"{t['meta']['selected_q_dds']:>4.2f} {t['meta']['auto_choice'][3:]:>6} " + " ".join(f"{t['rows'][x][ix]:>13.2f}" for x in shown))
    out("  multi-user rate loss at gamma = 10 dB (bit/s/Hz per user, perfect CSI minus method), test half; U = users per group; first line step 1, second line average over the horizon")
    out(f"  {'set':<11} {'U':>2} {'groups':>6} " + " ".join(f"{x:>13}" for x in t20.MU_METHODS20))
    for d in sets:
        t = TABLE[(g, d)]
        U0 = t["meta"]["mu_primary_users"]
        for lab, ix in (("step 1", 4), ("average", 5)):
            out(f"  {d:<11} {U0:>2} {t['rate'][(U0, 10, 'hold')][3]:>6} " + " ".join(f"{t['rate'][(U0, 10, x)][ix]:>13.4f}" for x in t20.MU_METHODS20) + f"  ({lab})")
    for title, ix in (("overall NMSE dB, test half: the new methods of Task 25 and their references", 1), ("step 1 NMSE dB, test half: the new methods of Task 25 and their references", 0)):
        out(f"  {title}")
        out(f"  {'set':<11} {'pext':>4} " + " ".join(f"{x:>16}" for x in NEW_SHOWN))
        for d in sets:
            t = TABLE[(g, d)]
            out(f"  {d:<11} {t['meta']['selected_p_ext']:>4} " + " ".join(f"{t['rows'][x][ix]:>16.2f}" for x in NEW_SHOWN))
    for stat in ("overall", "step1"):
        out(f"  new NMSE pairs, {stat} (a - b in dB, test half; verdict: better / worse / no clear difference, from the wider of the paired and block bootstrap intervals)")
        out(f"  {'set':<11} " + " ".join(f"{a[:14] + ' - ' + b[:11]:>28}" for a, b in PAIR_SHOWN))
        for d in sets:
            t = TABLE[(g, d)]
            out(f"  {d:<11} " + " ".join(f"{t['diff'][(stat, a, b)][0]:>+14.3f} {t['diff'][(stat, a, b)][1][:11]:<13}" for a, b in PAIR_SHOWN))
    out("  fitted gains of model_gain_fit per future step (selection half, no clipping), first, middle and last step")
    for d in sets:
        gf = TABLE[(g, d)]["gains"][0]
        out(f"  {d:<11} " + " ".join(f"{gf[k]:>8.3f}" for k in sorted({0, len(gf) // 2, len(gf) - 1})))
    out("  multi-user rate loss at gamma = 10 dB of the new methods and their references (bit/s/Hz per user, perfect CSI minus method), test half; first line step 1, second line average")
    _ms = ["model", "blend_dds_fit", "blend_hold_fit", "blend_holddd_fit"]
    out(f"  {'set':<11} {'U':>2} {'groups':>6} " + " ".join(f"{x:>17}" for x in _ms))
    for d in sets:
        t = TABLE[(g, d)]
        U0 = t["meta"]["mu_primary_users"]
        for lab, ix in (("step 1", 4), ("average", 5)):
            out(f"  {d:<11} {U0:>2} {t['rate'][(U0, 10, 'hold')][3]:>6} " + " ".join(f"{t['rate'][(U0, 10, x)][ix]:>17.4f}" for x in _ms) + f"  ({lab})")
    out("  revision 25b. Order (ar_sel) and (q, order) (ar_dds) chosen on: Task 20 (clean future of the selection half) | the noisy future of the selection half | the noisy future of its first 16 samples; "
        "ar_fix and ar_dds_fq use the order history / 2")
    out(f"  {'set':<11} {'ar_sel order':^18} {'ar_dds (q, order)':^40} {'history / 2':>11}")
    for d in sets:
        c_ = TABLE[(g, d)]["meta"]["choices25b"]
        a_, b_ = c_["ar_sel"], c_["ar_dds"]
        out(f"  {d:<11} {a_['task20_order']:>4} {a_['nz_order']:>4} {a_['nz16_order']:>4}     "
            f"({b_['task20_q']}, {b_['task20_order']}) ({b_['nz_q']}, {b_['nz_order']}) ({b_['nz16_q']}, {b_['nz16_order']})     {c_['fixed_order']:>3}")
    for title, ix in (("overall", 1), ("step 1", 0)):
        for lab_, shown in SHOWN_B:
            out(f"  {title} NMSE dB, test half: {lab_}")
            out(f"  {'set':<11} " + " ".join(f"{x:>20}" for x in shown))
            for d in sets:
                out(f"  {d:<11} " + " ".join(f"{TABLE[(g, d)]['rows'][x][ix]:>20.2f}" for x in shown))
    for stat in ("overall", "step1"):
        for chunk in PAIR_CHUNKS_B:
            out(f"  NMSE pairs of revision 25b, {stat} (a - b in dB, test half; verdict from the wider of the paired and block bootstrap intervals)")
            out(f"  {'set':<11} " + " ".join(f"{a[:19] + ' - ' + b[:19]:>40}" for a, b in chunk))
            for d in sets:
                t = TABLE[(g, d)]
                out(f"  {d:<11} " + " ".join(f"{t['diff'][(stat, a, b)][0]:>+27.3f} {t['diff'][(stat, a, b)][1][:11]:<12}" for a, b in chunk))
    out("  multi-user rate loss at gamma = 10 dB of the methods of revision 25b (bit/s/Hz per user, perfect CSI minus method), test half; first line step 1, second line average")
    out(f"  {'set':<11} {'U':>2} {'groups':>6} " + " ".join(f"{x:>19}" for x in RATE_B))
    for d in sets:
        t = TABLE[(g, d)]
        U0 = t["meta"]["mu_primary_users"]
        for lab, ix in (("step 1", 4), ("average", 5)):
            out(f"  {d:<11} {U0:>2} {t['rate'][(U0, 10, 'hold')][3]:>6} " + " ".join(f"{t['rate'][(U0, 10, x)][ix]:>19.4f}" for x in RATE_B) + f"  ({lab})")
    out("  SGCS against the clean channel (mean over the test half; step 1 | mean over the horizon)")
    out(f"  {'set':<11} " + " ".join(f"{x:>17}" for x in t25.SGCS_METHODS))
    for d in sets:
        out(f"  {d:<11} " + " ".join(f"{TABLE[(g, d)]['sgcs'][x][0]:>8.4f} {TABLE[(g, d)]['sgcs'][x][1]:>8.4f}" for x in t25.SGCS_METHODS))
    out("  diagonal of the Gram matrix of the joint AR fit on the noisy history at order history / 2 (a sum over all series and windows; the ridge is 0.001 added to each diagonal entry): "
        "median over samples of the mean diagonal entry, 5th and 95th percentile, median ridge / diagonal")
    for d in sets:
        gd_ = TABLE[(g, d)]["meta"]["gram_diag"][str(TABLE[(g, d)]["meta"]["choices25b"]["fixed_order"])]
        out(f"  {d:<11} order {TABLE[(g, d)]['meta']['choices25b']['fixed_order']}: median {gd_['median_mean_diag']:.4g}  p5 {gd_['p5_mean_diag']:.4g}  p95 {gd_['p95_mean_diag']:.4g}  "
            f"ridge / diagonal {gd_['median_ridge_over_mean_diag']:.2e}")
    out("  largest root of the fitted AR before the projection, test samples: share with a root outside the unit circle / median / maximum of the largest modulus")
    out(f"  {'set':<11} " + " ".join(f"{x:^26}" for x in ("ar_sel", "ar_dd", "ar_dds")))
    for d in sets:
        rm_ = TABLE[(g, d)]["meta"]["roots"]
        out(f"  {d:<11} " + " ".join(f"{rm_[x]['share_outside']:>8.3f} {rm_[x]['median_max_modulus']:>8.3f} {rm_[x]['max_max_modulus']:>8.3f}  " for x in ("ar_sel", "ar_dd", "ar_dds")))
    out("  ar_dd noise estimate for each q: estimate s2 / true noise variance (median over samples), share of delay taps with zero gain, mean gain; * = the q chosen on the selection half")
    out(f"  {'set':<11} " + " ".join(f"{'q = %.2f' % q:^26}" for q in t17.QS) + "   choice of ar_auto")
    for d in sets:
        mt = TABLE[(g, d)]["meta"]
        out(f"  {d:<11} " + " ".join(f"{mt['noise'][lab]['s2_ratio_median']:>7.3f} {mt['noise'][lab]['frac_taps_zero_gain']:>7.3f} {mt['noise'][lab]['mean_gain']:>7.3f}"
                                       + ("*" if lab == mt["selected_q_label"] else " ") + " " for lab in t17.QLAB) + f"  ar_auto -> {mt['auto_choice']}")
    out("  seconds per 1,000 samples (fit + forecast of the chosen predictor / search over the other candidates): ar_sel (orders), ar_dd (q and orders), ar_dds (q and orders; "
        "root step apart: chosen / other candidates)")
    for d in sets:
        tr = t20.timing_ar_row20(TABLE[(g, d)]["meta"])
        out(f"  {d:<11} ar_sel {tr[4]:>7.3f} / {tr[5]:>7.3f} ({tr[1]} cand.)   ar_dd {tr[6]:>7.3f} / {tr[7]:>7.3f} ({tr[2]} cand.; transform and gain part {tr[8]:.3f})   "
            f"ar_dds {tr[9]:>7.3f} / {tr[10]:>7.3f} ({tr[3]} cand.; root step {tr[11]:.3f} / {tr[12]:.3f})")

# ---- what was expected
expected = []
if "U1" in ONLY:
    expected += [(f"u1_{d}_s{int(s)}_r{N_PCT(r)}", n_w2(d)) for s in SNRS_U1 for r in RATIOS for d in W2_SETS]
if "U1c" in ONLY:
    expected += [(f"u1c_{d}_s20_r{N_PCT(r)}", n_w2(d)) for r in RATIOS for d in W2_SETS]
if "U3" in ONLY:
    expected += [(f"u3_{d}", TINY_N if TINY else W1["sets"][d]["n"]) for d in W1_SETS]
if "U3b" in ONLY:
    expected += [(f"u3b_{d}", TINY_N if TINY else W1["sets"][d]["n"]) for d in W1_SETS]
missing = [nm for nm, n in expected if not unit_done(nm, n)]
out(f"\nunits finished: {len(expected) - len(missing)} of {len(expected)}; hours used in this run: {hours_used():.2f}")
if STATE["notes"]:
    out("notes for the report:")
    for s in STATE["notes"]:
        out("  - " + s.replace("\n", " ")[:600])
if STATE["failed"]:
    out("FAILED: " + ", ".join(STATE["failed"]))
if missing:
    out("NOT FINISHED: " + ", ".join(missing))
    out("Run the notebook again as HOW_TO_RUN_task25.md describes; finished units are skipped.")
else:
    out("ALL UNITS FINISHED.")

TINY_PROBLEMS, TINY_WARNINGS = [], []
if TINY:
    for u in STATE["failed"]:
        TINY_PROBLEMS.append(f"failed: {u} (details in kaggle_task25_log.txt)")
    for g, st_, det in GATE_ROWS:
        if st_ != "passed" and f"gate {g}" not in STATE["failed"]:
            TINY_PROBLEMS.append(f"gate {g}: {det[:200]}")
    if missing:
        TINY_PROBLEMS.append("units that were not finished: " + ", ".join(missing))
    if PREFLIGHT is None:
        TINY_PROBLEMS.append("the pre-flight of the file list did not run")
    if STATE["no_gpu_skipped"]:
        TINY_WARNINGS.append("no GPU: not tested: " + "; ".join(STATE["no_gpu_skipped"]))
    if RANGE_READ:
        TINY_WARNINGS.append("dry run: the WiFo-2 samples were read by range requests and the noise power reference is the mean square of those samples, not of the whole file")
    TINY_WARNINGS.append("TINY: gates G10 and G11 compare with Task 15b's own run_cell, gate G13 with Task 17's own run_cell17 and gate G14 with Task 20's own run_cell20, each "
                         "replayed on the same blocks and predictions (the packed full-file values cannot be compared with a run on 64 samples); the packed values are used in FULL only. "
                         "In FULL the cells of U3b have no earlier value: G10, G13 and G14 are marked not applicable there")
    for s in TINY_PROBLEMS:
        out("TINY problem: " + s)
    for s in TINY_WARNINGS:
        out("TINY note: " + s)
with open(os.path.join(OUT, "kaggle_task25_tables.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
json.dump(dict(finished=len(expected) - len(missing), expected=len(expected), missing=missing, failed=STATE["failed"], notes=STATE["notes"],
               gates=STATE["gates"], components=COMP_STATE, hours_used=hours_used(), tiny=TINY, mode=MODE, w2_size=W2_SIZE,
               tiny_problems=TINY_PROBLEMS, tiny_notes=TINY_WARNINGS, autocast=AUTOCAST, version="task25", revision=t25.REVISION, statistics_seconds=STATS_SECONDS),
          open(os.path.join(OUT, "kaggle_task25_status.json"), "w"), indent=1, default=str)

# ---- the zip of the outputs (the same files and names as before: task25/out/... and task25/units/...; no .tmp.npz)
# the unit files (float32 error arrays) are written with LZMA (13% smaller than deflate on the Task 20 unit files; python's zipfile reads it), the CSV and text files with deflate
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for folder, arc, comp in ((OUT, "task25/out", zipfile.ZIP_DEFLATED), (UNITS, "task25/units", zipfile.ZIP_LZMA)):
        for p in sorted(glob.glob(os.path.join(folder, "*"))):
            if os.path.isfile(p) and not p.endswith(".tmp.npz"):
                z.write(p, f"{arc}/{os.path.basename(p)}", compress_type=comp)
with zipfile.ZipFile(ZIP_PATH) as z:
    _names = z.namelist()
    _bad_member = z.testzip()
    size_by = {"units": sum(i.compress_size for i in z.infolist() if "/units/" in i.filename), "out": sum(i.compress_size for i in z.infolist() if "/out/" in i.filename)}
_n_units_zipped = sum(1 for _n in _names if _n.startswith("task25/units/") and _n.endswith(".npz"))
print(f"wrote {ZIP_PATH}: {len(_names)} files ({_n_units_zipped} unit files), {os.path.getsize(ZIP_PATH) / 1e6:.2f} MB (units {size_by['units'] / 1e6:.2f} MB, tables and logs "
      f"{size_by['out'] / 1e6:.2f} MB; target at most 45 MB)")
print("ALL UNITS FINISHED." if not missing else f"NOT FINISHED: {len(missing)} units left. Run again; finished units are skipped.")

# ---- the verdict: the last line this cell prints
_NEED = tuple("task25/out/kaggle_task25_" + s for s in ("tables.txt", "status.json", "log.txt", "cells.csv", "diffs.csv", "rate.csv", "rate_diffs.csv", "gates.csv", "orders.csv",
                                                       "auto.csv", "weights.csv", "g12.csv", "g13.csv", "g14.csv", "g15.csv", "g16.csv", "g19.csv", "gains.csv", "ext_orders.csv", "robust.csv", "roots.csv", "timing_ar.csv", "nz_choices.csv", "sgcs.csv", "gram_diag.csv"))
_zip_problems = [f"the zip {ZIP_PATH} lacks {_n}" for _n in _NEED if _n not in _names]
if _n_units_zipped != len(expected) - len(missing):
    _zip_problems.append(f"the zip holds {_n_units_zipped} unit files, {len(expected) - len(missing)} units are finished")
if _bad_member:
    _zip_problems.append(f"the zip has a damaged member: {_bad_member}")
if os.path.getsize(ZIP_PATH) > 45 * 10 ** 6:
    print(f"WARNING: the zip is {os.path.getsize(ZIP_PATH) / 1e6:.2f} MB, the limit of this task is 45 MB (the units are valid; tell the planning chat)")
print("\n" + "=" * 118)
print(f"time of this run: {hours_used() * 60:.1f} minutes")
if TINY:
    for _w in TINY_WARNINGS:
        print("NOTE: " + _w)
    TINY_PROBLEMS += _zip_problems
    if TINY_PROBLEMS:
        print(f"TINY RUN FAILED: {len(TINY_PROBLEMS)} thing(s) did not work:")
        for _k, _p in enumerate(TINY_PROBLEMS, 1):
            print(f"  {_k}. {_p}")
        print(f"Copy this list and kaggle_task25_log.txt (in {OUT}) to the planning chat. Do not start MODE = FULL.")
        print("TINY RUN FAILED")
    elif LAPTOP:
        print("TINY RUN OK (laptop dry run: CPU, range reads, local WiFo files)")
    elif STATE["no_gpu_skipped"]:
        print("TINY RUN OK (CPU only: the GPU path was NOT tested; run it again with a GPU before MODE = FULL)")
    else:
        print("TINY RUN OK")
else:
    if not missing and not STATE["failed"] and not _zip_problems and all(STATE["gates"].values()):
        print(f"FULL RUN OK ({len(expected) - len(missing)} of {len(expected)} units, zip written)")
    else:
        for _p in _zip_problems:
            print("PROBLEM: " + _p)
        print("FULL RUN NOT FINISHED")

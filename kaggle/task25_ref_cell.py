# ---------------------------------------------------------------- reference numbers and pins
# Not embedded in the notebook (Kaggle accepts notebook sources of at most 1 MB): the reference file travels in the small add-on package
# wireless_tsfm_code_task25.zip (uploaded as a new version of the dataset wireless-tsfm-code; Kaggle unpacks the zip into a folder named
# after it). The notebook carries only the checksums. The file holds: the sha256 of the code files (the Task 15b files, which stay in the folder
# wireless_tsfm_code_task15b of the same dataset, and task17_core.py, task20_core.py and task25_core.py), the pinned repositories and revisions of WiFo-2 and WiFo with
# size and sha256 of every file (copied from the Task 15b reference), the Task 15b values that gates G10 and G11 compare with (NMSE at step 1 and overall for
# five methods, the selected order, and the rate loss at 10 dB for four methods, in each of the 60 cells), the imported Task 17 values that gate G13
# compares with (step-1 and overall NMSE of the 16 methods, the rate loss and the perfect-CSI rate of the 8 methods for every gamma and user count, and the
# choices, in each of the 60 cells), the imported Task 20 values that gate G14 compares with (step-1 and overall NMSE of the 21 methods, the rate loss and the
# perfect-CSI rate of the 11 methods for every gamma and user count, and the choices, in each of the 60 Task 20 cells), and the GPU-hour estimates.
# Kaggle may unpack an uploaded .gz, so both forms are accepted: task25_reference.json.gz (checked by its own sha256) and
# task25_reference.json (the decompressed content, checked by the sha256 of that content). The name differs from the files of earlier packages.
# The folder that holds this file is "the add-on folder"; the other files are looked up by sha256 anywhere under /kaggle/input, the folder of
# Task 15b first.
REF_GZ_SHA256 = "__REF_SHA256__"
REF_JSON_SHA256 = "__REF_JSON_SHA256__"
REF_NAMES = ("task25_reference.json.gz", "task25_reference.json")
if os.environ.get("TASK25_REF_FILE"):
    _hits = [os.environ["TASK25_REF_FILE"]]
else:
    _hits = [p for _n in REF_NAMES for p in candidates(_n)]
_older = [p for _n in ("task17_reference.json.gz", "task17_reference.json", "task15b_reference.json.gz", "task15b_reference.json", "task11c_reference.json.gz", "task11c_reference.json")
          for p in candidates(_n)]
if not _hits:
    stop("not found: the reference file of this notebook (task25_reference.json.gz, or task25_reference.json when Kaggle has unpacked "
         f"it). Searched {INPUT_ROOT}: {INPUT['n_files']} files in {INPUT['n_dirs']} folders, none is called task25_reference.json(.gz)."
         + (" Reference files of older packages were found and are ignored: " + ", ".join(_older) + "." if _older else "")
         + "\n" + input_listing() + "\n" + PACKAGE_HINT)
_why, _text = [], None
for _h in _hits:
    _raw = open(_h, "rb").read()
    _size, _got = len(_raw), hashlib.sha256(_raw).hexdigest()
    if _h.endswith(".gz"):
        if _got != REF_GZ_SHA256:
            _why.append(f"{_h}: {_size:,} bytes, sha256 {_got}, expected {REF_GZ_SHA256}")
            continue
        _raw = gzip.decompress(_raw)
        _got = hashlib.sha256(_raw).hexdigest()
    if _got != REF_JSON_SHA256:
        _why.append(f"{_h}: {_size:,} bytes, content sha256 {_got}, expected {REF_JSON_SHA256}")
        continue
    _text, _used = _raw.decode("utf-8"), _h
    break
if _text is None:
    stop("content differs: the task25_reference file found under " + INPUT_ROOT + " is not the one that belongs to this notebook:\n  "
         + "\n  ".join(_why) + "\n" + PACKAGE_HINT)
REF = json.loads(_text)
PACKAGE_DIR = os.path.dirname(os.path.abspath(_used))
REF15 = REF["task15b"]                                        # the Task 15b values of gates G10 and G11
REF17 = REF["task17"]                                         # the imported Task 17 values of gate G13
REF20 = REF["task20"]                                         # the imported Task 20 values of gate G14
print(f"reference numbers from {_used} (sha256 equal): WiFo-2 {len(REF['wifo2']['sets'])} test sets, WiFo {len(REF['wifo1']['sets'])} test sets, "
      f"WiFo-2 sizes {', '.join(REF['wifo2']['sizes'])}; Task 15b values of {len(REF15['cells'])} cells (G10) and {len(REF15['link'])} cells (G11); "
      f"Task 17 values of {len(REF17['cells'])} cells (G13); Task 20 values of {len(REF20['cells'])} cells (G14)")
log(f"add-on folder: {PACKAGE_DIR} (it holds the reference file of this notebook)"
    + (f"; reference files of older packages found and ignored: {len(_older)}" if _older else ""))

if TINY:
    print(f"\nMODE = TINY. ESTIMATED TIME OF THIS RUN on a Kaggle T4 (minutes; estimates, not measurements of this run). WiFo-2 sets: "
          f"{', '.join(TINY_W2_SETS)}; WiFo sets: {', '.join(TINY_W1_SETS)}; {TINY_N} samples each")
    print(f"{'part':<56} {'likely':>7} {'range':>11}  basis")
    _tot = [0.0, 0.0, 0.0]
    for _e in REF["tiny"]["estimate"]:
        print(f"{_e['part'][:56]:<56} {_e['likely']:>7.1f} {_e['low']:>5.1f}-{_e['high']:<5.1f}  {_e['basis']}")
        _tot[0] += _e["likely"]; _tot[1] += _e["low"]; _tot[2] += _e["high"]
    print(f"{'total':<56} {_tot[0]:>7.1f} {_tot[1]:>5.1f}-{_tot[2]:<5.1f}")
    print(f"The estimate of the FULL run ({sum(e['hours'] for e in REF['estimates']):.2f} GPU hours, Base-Dense) is printed when MODE = \"FULL\".\n")
else:
    print("\nMODE = FULL. ESTIMATED GPU HOURS PER UNIT (Tesla T4; estimates from the measured times of the Task 15b run, not measurements of this run)")
    print(f"{'unit':<6} {'what':<66} {'likely h':>9} {'range h':>13}  basis")
    _tot = [0.0, 0.0, 0.0]
    for _e in REF["estimates"]:
        print(f"{_e['unit']:<6} {_e['what'][:66]:<66} {_e['hours']:>9.2f} {_e['low']:>6.2f}-{_e['high']:<6.2f}  {_e['basis']}")
        _tot[0] += _e["hours"]; _tot[1] += _e["low"]; _tot[2] += _e["high"]
    print(f"{'':<6} {'total, all units':<66} {_tot[0]:>9.2f} {_tot[1]:>6.2f}-{_tot[2]:<6.2f}")
    print(f"time budget of this notebook: {TIME_BUDGET_H} h; units run in the order {ONLY}; the notebook starts no new cell after the "
          f"budget, writes its tables and the zip, and ends with NOT FINISHED; a second run continues.\n")

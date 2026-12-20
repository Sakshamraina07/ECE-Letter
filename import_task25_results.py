"""Task 25 import: copy the CSV files of kaggle/task25_outputs.zip (the FULL run of task25_kaggle.ipynb) into results/ under their own names
(kaggle_task25_*.csv). Reads the zip, writes only new files, never overwrites (stops if a name exists), prints the size and sha256 of every
file written. No computation. Run from the project root:

    python import_task25_results.py

Safeguards: the status file inside the zip must say MODE FULL, version task25 and revision 25b, all expected units finished, none failed, every gate passed
(the status file lists them); otherwise nothing is written. Options for testing on a dry run (never for the real import): --zip <path>
--dest <folder> --allow-tiny.
The per-sample unit files (task25/units/*.npz) stay in the zip; task25_summary_tables.py reads them from there.
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=os.path.join("kaggle", "task25_outputs.zip"))
    ap.add_argument("--dest", default="results")
    ap.add_argument("--allow-tiny", action="store_true", help="test only: accept the zip of a TINY run")
    a = ap.parse_args()
    if not os.path.isdir(a.dest):
        sys.exit(f"{a.dest} does not exist (run this from the project root)")
    if not os.path.exists(a.zip):
        sys.exit(f"missing {a.zip}")
    with zipfile.ZipFile(a.zip) as z:
        status = json.loads(z.read("task25/out/kaggle_task25_status.json"))
        problems = []
        if status.get("version") != "task25":
            problems.append(f"the status file says version {status.get('version')!r}, not 'task25'")
        if status.get("revision") != "25b":
            problems.append(f"the status file says revision {status.get('revision')!r}, not '25b' (a zip of the first Task 25 build is not imported by this script)")
        if status.get("mode") != "FULL" and not a.allow_tiny:
            problems.append(f"the run was MODE {status.get('mode')}, not FULL")
        if status.get("missing"):
            problems.append(f"{len(status['missing'])} units missing: {status['missing'][:5]}")
        if status.get("failed"):
            problems.append(f"failed units: {status['failed']}")
        bad = [k for k, v in status.get("gates", {}).items() if not v]
        if bad:
            problems.append(f"gates not passed: {bad[:8]}")
        if status.get("finished") != status.get("expected"):
            problems.append(f"{status.get('finished')} of {status.get('expected')} units finished")
        if status.get("mode") == "FULL" and status.get("w2_size") != "base":
            problems.append(f"WiFo-2 size is {status.get('w2_size')}, not base")
        if status.get("mode") == "FULL" and status.get("expected") != 78:
            problems.append(f"{status.get('expected')} units expected by the run, the plan has 78")
        if problems:
            sys.exit("STOP: nothing written.\n  " + "\n  ".join(problems))
        names = sorted(n for n in z.namelist() if n.startswith("task25/out/") and n.endswith(".csv"))
        exist = [n for n in names if os.path.exists(os.path.join(a.dest, os.path.basename(n)))]
        if exist:
            sys.exit("STOP: these files already exist in the destination, nothing written: " + ", ".join(os.path.basename(n) for n in exist))
        total = 0
        for n in names:
            data = z.read(n)
            dst = os.path.join(a.dest, os.path.basename(n))
            with open(dst, "xb") as f:                          # "x": fails if the file exists
                f.write(data)
            total += len(data)
            print(f"{len(data):>12,}  {hashlib.sha256(data).hexdigest()[:16]}  {dst}")
    print(f"{len(names)} files, {total / 1e6:.2f} MB written to {a.dest}; run status: mode {status['mode']}, {status['finished']} of {status['expected']} "
          f"units, hours used {status['hours_used']:.2f}")


if __name__ == "__main__":
    main()

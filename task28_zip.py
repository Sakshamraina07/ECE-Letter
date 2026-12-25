"""Task 28, item 5, updated in Tasks 37, 37b, 37c and 37d: rebuild paper/overleaf_upload.zip for version 7.3 of the letter. Nothing is uploaded or published; the zip is a local file.

    python task28_zip.py

Members (archive name <- source in paper/): main.tex <- main_v6.tex, main_review.tex <- main_review_v6.tex, body_v6.tex, refs.bib, table_wifo_v6.tex, table_wifo2_v6.tex,
figs/fig_gap_vs_hold_v6.pdf, figs/fig_per_step_v6.pdf. The previous zip (version 7.2) is kept in paper/backup_before_task37d/ (made at the start of Task 37d); the script stops if that
copy is missing. After writing, the zip is read back: every member equals its source byte for byte, and every \\input, \\includegraphics and \\bibliography in the
zipped .tex files resolves to a member of the zip.
"""
import hashlib
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "paper")
ZIP = os.path.join(P, "overleaf_upload.zip")
BACKUP = os.path.join(P, "backup_before_task37d", "overleaf_upload.zip")
MEMBERS = [("main.tex", "main_v6.tex"), ("main_review.tex", "main_review_v6.tex"), ("body_v6.tex", "body_v6.tex"), ("refs.bib", "refs.bib"),
           ("table_wifo_v6.tex", "table_wifo_v6.tex"), ("table_wifo2_v6.tex", "table_wifo2_v6.tex"),
           ("figs/fig_gap_vs_hold_v6.pdf", "figs/fig_gap_vs_hold_v6.pdf"), ("figs/fig_per_step_v6.pdf", "figs/fig_per_step_v6.pdf")]

if not os.path.exists(BACKUP):
    sys.exit("STOP: the backup copy of the previous zip is missing: " + BACKUP)
for _, src in MEMBERS:
    if not os.path.isfile(os.path.join(P, src)):
        sys.exit("STOP: source missing: " + src)
old = zipfile.ZipFile(BACKUP).namelist()
print("previous zip (backup copy):", old)

tmp = ZIP + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for arc, src in MEMBERS:
        path = os.path.join(P, src)
        zi = zipfile.ZipInfo.from_file(path, arc)
        zi.compress_type = zipfile.ZIP_DEFLATED
        with open(path, "rb") as f:
            z.writestr(zi, f.read(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
os.replace(tmp, ZIP)

z = zipfile.ZipFile(ZIP)
assert z.testzip() is None
names = z.namelist()
ok_bytes = all(z.read(arc) == open(os.path.join(P, src), "rb").read() for arc, src in MEMBERS)
print(f"zip written: {ZIP}  ({os.path.getsize(ZIP):,} bytes, sha256 {hashlib.sha256(open(ZIP, 'rb').read()).hexdigest()})")
print(f"{'member':34} {'bytes':>9} {'zipped':>9}  source")
for zi, (arc, src) in zip(z.infolist(), MEMBERS):
    print(f"{zi.filename:34} {zi.file_size:9,} {zi.compress_size:9,}  paper/{src}")
print("members equal their sources byte for byte:", ok_bytes, "| member names:", names == [m[0] for m in MEMBERS])

# resolve inputs inside the zip (Overleaf compiles main.tex or main_review.tex from the zip root)
problems = []
for arc in ("main.tex", "main_review.tex", "body_v6.tex", "table_wifo_v6.tex", "table_wifo2_v6.tex"):
    t = "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in z.read(arc).decode("utf-8").splitlines())
    for m in re.finditer(r"\\input\{([^}]*)\}", t):
        n = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
        if n not in names:
            problems.append((arc, "input", m.group(1)))
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t):
        if m.group(1) not in names:
            problems.append((arc, "includegraphics", m.group(1)))
    for m in re.finditer(r"\\bibliography\{([^}]*)\}", t):
        for b in m.group(1).split(","):
            if b + ".bib" not in names:
                problems.append((arc, "bibliography", b))
print("unresolved \\input / \\includegraphics / \\bibliography in the zipped files:", problems)
print("main.tex begins:", z.read("main.tex").decode("utf-8").splitlines()[0:2])
if problems or not ok_bytes:
    sys.exit("STOP: zip check failed")

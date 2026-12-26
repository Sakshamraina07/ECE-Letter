"""Task 41: check the list of statements of version 8.0 (claims_v8_0.csv) against the text and the number files.

Every row names a fragment of paper/body_v8.tex, a source (N41 = results/task41_numbers.csv, N37 = results/task37_numbers.csv), a key of that file and a string
that the key's value or detail must contain. The script checks that the fragment is in the text exactly once or more, that the key exists and that the string is
there. It is a help for the audit, not the audit: it does not recompute anything and does not prove that the list is complete.

Usage: python task41_claims_check.py [CLAIMS] [BODY]      (defaults: paper/from_planning_task41/claims_v8_0.csv, paper/body_v8.tex)
"""
import csv
import sys

claims = sys.argv[1] if len(sys.argv) > 1 else "paper/from_planning_task41/claims_v8_0.csv"
body = open(sys.argv[2] if len(sys.argv) > 2 else "paper/body_v8.tex", encoding="utf-8").read()
src = {}
for name, path in (("N41", "results/task41_numbers.csv"), ("N37", "results/task37_numbers.csv")):
    with open(path, newline="", encoding="utf-8") as f:
        src[name] = {r["key"]: r["value"] + " | " + r["detail"] for r in csv.DictReader(f)}
bad = 0
rows = list(csv.DictReader(open(claims, newline="", encoding="utf-8"), delimiter="|"))
for r in rows:
    why = []
    if r["fragment"] not in body:
        why.append("fragment not in the text")
    if r["key"] not in src[r["source"]]:
        why.append("key not in " + r["source"])
    elif r["must_contain"] not in src[r["source"]][r["key"]]:
        why.append("source does not contain '%s' (it has: %s)" % (r["must_contain"], src[r["source"]][r["key"]][:200]))
    if why:
        bad += 1
        print("FAIL %-5s %s" % (r["id"], "; ".join(why)))
print("%d rows, %d failed" % (len(rows), bad))
sys.exit(1 if bad else 0)

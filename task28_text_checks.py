"""Task 28, item 4, updated in Tasks 37, 37b, 37c, 37d and, for versions 8.0 to 8.4, Tasks 41, 41b, 41c, 41d and 41e: static checks of version 8.4 of the letter (no LaTeX is installed on this machine, so nothing is compiled).

    python task28_text_checks.py

Reads (never modifies): paper/body_v8.tex, paper/table_wifo_v8.tex, paper/table_wifo2_v8.tex, paper/main_v8.tex, paper/main_review_v8.tex, paper/refs.bib,
paper/backup_before_task41/refs.bib (the refs.bib of version 7.3), paper/final_text_from_planning_v6.tex (header: keys no longer cited), paper/figs/*.pdf,
paper/main_v6.tex (title of version 7.3).
Writes: results/task28_text_checks_v8_4.csv  (check_id, check, status, detail); status is pass, fail or info (information that is not a pass/fail criterion).
The file is not overwritten: the script stops if it exists with other content.
"""
import csv
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "paper")
OUT = os.path.join(HERE, "results", "task28_text_checks_v8_4.csv")


def rd(name, base=P):
    return open(os.path.join(base, name), encoding="utf-8").read().replace("\r\n", "\n")


def strip_comments(t):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in t.split("\n"))


body_raw = rd("body_v8.tex")
tabs_raw = {n: rd(n + ".tex") for n in ("table_wifo_v8", "table_wifo2_v8")}
mains_raw = {n: rd(n + ".tex") for n in ("main_v8", "main_review_v8")}
FILES_RAW = {"body_v8.tex": body_raw, **{k + ".tex": v for k, v in tabs_raw.items()}, **{k + ".tex": v for k, v in mains_raw.items()}}
FILES = {k: strip_comments(v) for k, v in FILES_RAW.items()}
TEXT = FILES["body_v8.tex"] + "\n" + FILES["table_wifo_v8.tex"] + "\n" + FILES["table_wifo2_v8.tex"]       # everything that is typeset from the body
bib = rd("refs.bib")
bib6 = rd("refs.bib", os.path.join(P, "backup_before_task41"))
ROWS = []


def row(cid, check, ok, detail):
    status = "info" if ok is None else ("pass" if ok else "fail")
    ROWS.append([cid, check, status, detail])


# 1 abstract word count -----------------------------------------------------------------------------------------------------------------------------------
ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", FILES["body_v8.tex"], re.S).group(1)
ab_plain = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", ab.replace("~", " ")).replace("$", " ").replace("{", " ").replace("}", " ")
words = [w for w in ab_plain.split() if re.search(r"[A-Za-z0-9]", w)]
words_hy = [x for w in words for x in re.split(r"[-/]", w) if re.search(r"[A-Za-z0-9]", x)]
row("C01", "abstract has at most 100 words", len(words) <= 100,
    f"{len(words)} words (whitespace-separated tokens after '~' -> space, formulas and commands removed; hyphenated and slashed compounds counted as one word); "
    f"{len(words_hy)} words when compounds are split at '-' and '/'; at most 100 under the first count: {len(words) <= 100}; under the second: {len(words_hy) <= 100}; margin to the limit of 100: {100 - len(words)} words (first count), {100 - len(words_hy)} words (second count)")

# 2 cite keys ---------------------------------------------------------------------------------------------------------------------------------------------
keys_bib = re.findall(r"^@\w+\{([^,\s]+),", bib, re.M)
cites = []
for fn, t in FILES.items():
    for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", t):
        cites += [(fn, k.strip()) for k in m.group(1).split(",")]
missing = sorted({k for _, k in cites if k not in keys_bib})
row("C02", "every \\cite key exists in refs.bib", not missing,
    f"{len(cites)} citations with {len(set(k for _, k in cites))} distinct keys in {sorted(set(f for f, _ in cites))}; refs.bib has {len(keys_bib)} entries; missing keys: {missing}")
dup = sorted({k for k in keys_bib if keys_bib.count(k) > 1})
row("C02b", "refs.bib has no duplicate keys", not dup, f"duplicates: {dup}")
uncited = sorted(set(keys_bib) - {k for _, k in cites})
plan = rd("final_text_from_planning_v6.tex")
decl_txt = [m.group(1) for m in re.finditer(r"[Kk]eys no longer cited:\s*(?:\n%\s*)?([^)\n]*(?:\([^)]*\))?)", plan)]
declared = ({k for t_ in decl_txt for k in re.findall(r"[a-z][a-z0-9]*", t_)} & set(keys_bib)) | {"baddour"}
row("C02c", "the bib entries that the text does not cite are the ones that the planning header of version 7.3 declares as no longer cited, plus baddour (cited in 7.3, not in 8.0)", bool(decl_txt) and set(uncited) == declared,
    f"uncited in refs.bib: {uncited}; declared in the header of final_text_from_planning_v6.tex ({len(decl_txt)} places) plus baddour: {sorted(declared)}; declared but cited: {sorted(declared & {k for _, k in cites})}; uncited but not declared: {sorted(set(uncited) - declared)}")
bib_wo = re.sub(r"\n@misc\{(?:wifoinr|wifor),.*?\n\}\n?", "\n", bib, flags=re.S)
row("C02d", "refs.bib is the version 7.3 file (paper/backup_before_task41/refs.bib) plus the two entries wifoinr and wifor", bib != bib6 and bib_wo.strip() == bib6.strip() and "wifoinr" in keys_bib and "wifor" in keys_bib,
    f"refs.bib without the wifoinr and wifor entries equals the version 7.3 file: {bib_wo.strip() == bib6.strip()}; wifoinr in refs.bib: {'wifoinr' in keys_bib}; wifor in refs.bib: {'wifor' in keys_bib}")
need = {k_: ["author", "title", "howpublished", "year"] for k_ in ("airfm", "cfmbench", "wifoinr", "wifor")}
fields_ok = all(all(re.search(rf"\b{f}\s*=", re.search(rf"@\w+\{{{k},(.*?)\n\}}", bib, re.S).group(1)) for f in fl) for k, fl in need.items())
row("C02e", "the entries airfm, cfmbench, wifoinr and wifor have author, title, howpublished and year", fields_ok, "fields checked: author, title, howpublished, year")
J12 = {"airfm", "bates1969", "cfmbench", "kim2021", "peel2005", "quadriga", "truong2013", "vandebeek1995", "wifo", "wifo2", "wifoinr", "wifor", "yin2020"}
cited_set = {k for _, k in cites}
row("C02f", "exactly the 13 keys of the list of Task 41 are cited (airfm bates1969 cfmbench kim2021 peel2005 quadriga truong2013 vandebeek1995 wifo wifo2 wifoinr wifor yin2020)", cited_set == J12 and len(cited_set) == 13,
    f"cited keys: {sorted(cited_set)}; listed keys not cited: {sorted(J12 - cited_set)}; cited keys outside the list: {sorted(cited_set - J12)}")

# 3 labels and references ---------------------------------------------------------------------------------------------------------------------------------
labels = {}
for fn, t in FILES.items():
    for m in re.finditer(r"\\label\{([^}]*)\}", t):
        labels.setdefault(m.group(1), []).append(fn)
refs = []
for fn, t in FILES.items():
    for m in re.finditer(r"\\(?:ref|eqref|autoref|cref|Cref|pageref)\{([^}]*)\}", t):
        refs += [(fn, k.strip()) for k in m.group(1).split(",")]
undefined = sorted({k for _, k in refs if k not in labels})
unref = sorted(k for k in labels if k not in {r for _, r in refs})
row("C03", "every \\ref has a \\label", not undefined, f"{len(refs)} references to {len(set(k for _, k in refs))} labels; labels defined: {sorted(labels)}; undefined: {undefined}")
row("C03b", "every \\label is referenced", not unref, f"labels never referenced: {unref}; reference counts: " + ", ".join(f"{k} {sum(1 for _, r in refs if r == k)}" for k in sorted(labels)))
dupl = sorted(k for k, v in labels.items() if len(v) > 1)
row("C03c", "no label is defined twice", not dupl, f"duplicate labels: {dupl}")
lit = re.findall(r"\b(?:Table|Fig\.|Figure|Section|Eq\.)~?\s?[IVX]+\b|\b(?:Table|Fig\.|Figure)~?\s?\d+\b", TEXT)
row("C03d", "no typed-out table, figure or equation numbers instead of \\ref", not lit, f"literal numbers found: {lit}")

# 4 leftover names from version 5 -------------------------------------------------------------------------------------------------------------------------
bare = [m.group(0) + " ..." + TEXT[max(0, m.start() - 30):m.start()].replace("\n", " ")[-30:] for m in re.finditer(r"\bBlend\b(?!-N)", TEXT)]
row("C04", "no 'Blend' without '-N' as a method name (body and tables)", not bare, f"occurrences: {bare}")
old_title = "Wireless Foundation Models Versus Vector Prony in Channel Prediction"
old_head = "Wireless Foundation Models Versus Vector Prony"
leak = {name: sum(t.count(pat) for t in FILES_RAW.values()) for name, pat in (("fig:step1", "fig:step1"), ("table_wifo.tex / table_wifo", None), ("old title", old_title), ("old running head", old_head),
                                                                                  ("fig_step1_relative", "fig_step1_relative"), ("fig_per_step_wifo2", "fig_per_step_wifo2"))
        if pat is not None}
legacy_tab = sorted({m.group(0) for t in FILES_RAW.values() for m in re.finditer(r"table_wifo2?(?!_v8)(?:\.tex)?\b", t)})
legacy_body = sorted({m.group(0) for t in FILES_RAW.values() for m in re.finditer(r"(?:\\input\{body\}|\bbody\.tex\b)", t)})
row("C04b", "no leftover v5 identifiers (fig:step1, table_wifo.tex, table_wifo2.tex, old figure files, old title, old running head)", not any(leak.values()) and not legacy_tab, f"counts in all five tex files: {leak}; "
    f"table names without _v8: {legacy_tab}")
row("C04c", "no input of the old body file (\\input{body}, body.tex)", not legacy_body,
    f"found: {legacy_body} (comments counted: the file main_v8.tex starts with the comment 'Body in body.tex (Task 13)' - a stale comment, not typeset)" if legacy_body else "none")
codes = sorted({m.group(0) for m in re.finditer(r"\b(?:ar_[a-z0-9_]+|blend_[a-z0-9_]+|model_gain[a-z_]*|hold_dd|kaggle|task\d+|Task\s\d+|results/)\b", TEXT)})
row("C04d", "no code names, task numbers or file paths in the typeset text", not codes, f"found: {codes}")
dash = [m.group(0) for m in re.finditer(r"---|\u2014|\u2013", TEXT)]
row("C04e", "no em dashes (the manuscript uses '--' for ranges)", not dash, f"em dashes or en-dash characters found: {len(dash)}")
todo = re.findall(r"TODO|FIXME|XXX|\?\?|\\todo|\\comment|\\ldots\s*\?", TEXT + "".join(FILES_RAW.values()))
row("C04f", "no placeholders or comment macros (TODO, FIXME, XXX, ??)", not todo, f"found: {todo}")

# 5 title and running head --------------------------------------------------------------------------------------------------------------------------------
TITLE = "Wireless Foundation Models Versus Prony Predictors in Channel Prediction"
HEAD1, HEAD2 = "IEEE Wireless Communications Letters", "Raina and Raina: Wireless Foundation Models Versus Prony Predictors"
for fn in ("main_v8.tex", "main_review_v8.tex"):
    t = FILES[fn]
    ti = re.search(r"\\title\{([^}]*)\}", t)
    mb = re.search(r"\\markboth\{([^}]*)\}\{([^}]*)\}", t)
    row(f"C05-{fn[:-4]}", f"{fn}: title and running head", bool(ti and mb) and ti.group(1) == TITLE and mb.group(1) == HEAD1 and mb.group(2) == HEAD2,
        f"title = {ti.group(1) if ti else None!r}; markboth = {(mb.group(1), mb.group(2)) if mb else None!r}; expected {TITLE!r} and ({HEAD1!r}, {HEAD2!r})")
    cls = re.search(r"\\documentclass(\[[^\]]*\])?\{([^}]*)\}", t)
    inp = re.findall(r"\\input\{([^}]*)\}", t)
    bibs = re.findall(r"\\bibliography\{([^}]*)\}", t)
    row(f"C05b-{fn[:-4]}", f"{fn}: body and bibliography inputs", inp == ["body_v8"] and bibs == ["refs"], f"documentclass {cls.group(0) if cls else None}; \\input {inp}; \\bibliography {bibs}")
tm = re.search(r"\\title\{([^}]*)\}", FILES["main_v8.tex"]).group(1) == re.search(r"\\title\{([^}]*)\}", FILES["main_review_v8.tex"]).group(1)
row("C05c", "main_v8.tex and main_review_v8.tex have the same title, author block and running head", tm and re.search(r"\\author\{.*?\n", FILES["main_v8.tex"]).group(0) == re.search(r"\\author\{.*?\n", FILES["main_review_v8.tex"]).group(0)
    and re.search(r"\\markboth.*", FILES["main_v8.tex"]).group(0) == re.search(r"\\markboth.*", FILES["main_review_v8.tex"]).group(0), "compared: \\title, \\author, \\markboth lines")
try:
    old_main = rd("main_v6.tex")
    old_t = re.search(r"\\title\{([^}]*)\}", old_main).group(1)
    row("C05d", "the title changed from version 7.3 (title of main_v6.tex)", old_t != TITLE and old_t == old_title, f"title in main_v6.tex: {old_t!r}")
except OSError as e:
    row("C05d", "the title changed from version 7.3", False, f"main_v6.tex not readable: {e}")

# 6 tables and figures named in the text exist ------------------------------------------------------------------------------------------------------------
inputs = re.findall(r"\\input\{([^}]*)\}", FILES["body_v8.tex"])
inp_ok = {n: os.path.exists(os.path.join(P, n + ".tex")) for n in inputs}
gfx = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", TEXT)
gfx_ok = {g: os.path.exists(os.path.join(P, g)) and open(os.path.join(P, g), "rb").read(5) == b"%PDF-" for g in gfx}
row("C06", "\\input files and \\includegraphics files exist (figures are valid PDF files)", all(inp_ok.values()) and all(gfx_ok.values()) and len(inputs) == 2 and len(gfx) == 2,
    f"\\input: {inp_ok}; \\includegraphics: {gfx_ok}")
float_lab = {k for k, v in labels.items() if k.startswith(("tab:", "fig:"))}
named = {r for _, r in refs if r.startswith(("tab:", "fig:"))}
row("C06b", "every table and figure named in the text has a float with that label, and every float is named", named == float_lab and not (named - set(labels)), f"floats: {sorted(float_lab)}; named in the text: {sorted(named)}")
floats = []
for fn, t in FILES.items():
    for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}(.*?)\\end\{\1\}", t, re.S):
        floats.append((fn, m.group(1), len(re.findall(r"\\caption\{", m.group(2))), bool(re.search(r"\\caption\{.*?\}\s*\\label\{[^}]*\}", m.group(2), re.S))))
row("C06c", "every float has exactly one caption, followed by its label", len(floats) == 4 and all(c == 1 and ok for _, _, c, ok in floats), f"floats (file, environment, captions, caption then label): {floats}")

def spec_cols(t):
    m = re.search(r"\\begin\{tabular\}\{(.*?)\}\n", t)
    spec = re.sub(r"@\{[^}]*\}", "", m.group(1))
    return len(re.findall(r"[lrcX]|p\{[^}]*\}", spec)), m.group(1)


for tn in ("table_wifo_v8", "table_wifo2_v8"):
    t = FILES[tn + ".tex"]
    n_spec, spec_txt = spec_cols(t)
    body_t = t[t.index("\\toprule"):t.index("\\bottomrule")]
    bad_rows, n_rows = [], 0
    for ln in body_t.split("\n"):
        if not ln.rstrip().endswith("\\\\"):
            continue
        n_rows += 1
        spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", ln)]
        cells = ln.rstrip()[:-2].count("&") + 1
        n_cells = cells - len(spans) + sum(spans)
        if n_cells != n_spec:
            bad_rows.append((ln[:40], n_cells))
    row(f"C06d-{tn}", f"{tn}.tex: every row of the tabular has as many columns as its column specification", n_rows > 0 and not bad_rows,
        f"column specification {{{spec_txt}}} = {n_spec} columns; {n_rows} rows between \\toprule and \\bottomrule (multicolumn spans counted); rows with another count: {bad_rows}")

# 7 structural checks (compile-readiness without LaTeX) ---------------------------------------------------------------------------------------------------
for fn, t in FILES.items():
    tt = t.replace("\\{", "").replace("\\}", "").replace("\\\\", "")
    b = tt.count("{") - tt.count("}")
    bs = re.findall(r"\\begin\{([^}]*)\}", t)
    es = re.findall(r"\\end\{([^}]*)\}", t)
    dollars = len(re.findall(r"(?<!\\)\$", t))
    row(f"C07-{fn[:-4]}", f"{fn}: braces, environments and $ are balanced", b == 0 and sorted(bs) == sorted(es) and dollars % 2 == 0,
        f"brace balance {b}; environments begun {len(bs)} / ended {len(es)}, equal as multisets: {sorted(bs) == sorted(es)}; unescaped $ count {dollars}")
KNOWN = set("""section subsection label ref eqref cite textit emph textbf mathbf mathrm mathbb hat tfrac frac max in neq sum log begin end item caption centering includegraphics input toprule midrule bottomrule
cmidrule multicolumn IEEEPARstart IEEEkeywords documentclass usepackage newcommand title author thanks markboth maketitle bibliographystyle bibliography fdts left right quad qquad times cdot ldots dots text
mathcal boldsymbol gamma sigma beta mu lambda alpha pi tau rho theta delta Delta hline small footnotesize scriptsize tiny normalsize textwidth columnwidth linewidth hspace vspace noindent mbox textrm cline
renewcommand arraystretch tabcolsep resizebox setlength atop geq leq ge le approx sim pm mp infty partial nabla ell sqrt mid ldots lceil rceil lfloor rfloor operatorname underbrace overbrace widehat widetilde
bar tilde vec top bot circ ast star dagger ddagger S P Bbb intertext label nonumber displaystyle limits lvert rvert lVert rVert Vert vert emph url href footnote thispagestyle pagestyle raggedright raggedleft
bf it rm tt sf sc em endinput relax caption captionof lbrace rbrace langle rangle forall exists to rightarrow leftarrow Rightarrow Leftarrow leftrightarrow mapsto neg wedge vee cup cap subset subseteq supset
supseteq setminus emptyset varnothing hbar imath jmath ldots cdots vdots ddots mathbf mathsf mathit boldmath unboldmath bm bigl bigr Bigl Bigr biggl biggr Biggl Biggr big Big bigg Bigg""".split())
used = sorted({m for t in (TEXT + FILES["main_v8.tex"]) for m in []} | {m.group(1) for t in [TEXT, FILES["main_v8.tex"], FILES["main_review_v8.tex"]] for m in re.finditer(r"\\([A-Za-z]+)", t)})
unknown = [u for u in used if u not in KNOWN]
row("C07c", "macros used in the typeset files that are not standard LaTeX, amsmath, graphicx, booktabs or IEEEtran commands", None, f"{unknown} (info only: IEEEtran provides IEEEPARstart, IEEEkeywords and markboth; \\fdts is defined in main_v8.tex)")
pk = [x.strip() for m in re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", FILES["main_v8.tex"]) for x in m.split(",")]
pk_r = [x.strip() for m in re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", FILES["main_review_v8.tex"]) for x in m.split(",")]
need_pk = {"amsmath", "amssymb", "graphicx", "booktabs", "array", "cite", "url"}
row("C07d", "packages needed by the body and tables are loaded in both main files", need_pk <= set(pk) and need_pk <= set(pk_r) and (not re.search(r"\\toprule", TEXT) or "booktabs" in pk), f"main_v8: {pk}; main_review_v8: {pk_r}; needed: {sorted(need_pk)}")
# 8 version 6.4: repository URL, two authors, url package (Task 32) ------------------------------------------------------------------------------------------
REPO_URL = "https://github.com/Sakshamraina07/ECE-Letter"
urls_cmd = re.findall(r"\\url\{([^}]*)\}", TEXT)
urls_any = sorted(set(re.findall(r"https?://[^\s}\\]+", TEXT + FILES["main_v8.tex"] + FILES["main_review_v8.tex"])))
row("C08", f"the repository URL in the text is {REPO_URL}", urls_cmd == [REPO_URL] and urls_any == [REPO_URL], f"\\url arguments in the body and tables: {urls_cmd}; every http(s) address in body, tables and both main files: {urls_any}")
row("C08a", "the code-availability sentence is in the body, before the Acknowledgment and after the last section", bool(re.search(r"\\textit\{Code\.\} The code and the per-sample results are available at \\url\{", FILES["body_v8.tex"]))
    and FILES["body_v8.tex"].index("Code.") < FILES["body_v8.tex"].index(r"\section*{Acknowledgment}"), "found: \\textit{Code.} The code and the per-sample results are available at \\url{...}")
for fn in ("main_v8.tex", "main_review_v8.tex"):
    au = re.search(r"\\author\{(.*?)\\thanks\{", FILES[fn], re.S)
    names = [x.strip() for x in au.group(1).split(" and ")] if au else None
    row(f"C08b-{fn[:-4]}", f"{fn}: two authors, Saksham Raina and Ayushi Raina, in this order", names == ["Saksham Raina", "Ayushi Raina"], f"author names before \\thanks: {names}")
    th = re.search(r"\\thanks\{(.*)\}\}\s*$", re.search(r"\\author\{.*", FILES[fn]).group(0).strip())
    row(f"C08c-{fn[:-4]}", f"{fn}: the footnote names both authors with their affiliations and the corresponding author", bool(th) and "S. Raina is with" in th.group(1) and "A. Raina is with" in th.group(1) and "Corresponding author: Saksham Raina" in th.group(1) and "Cornell University" in th.group(1),
        f"footnote found: {bool(th)}; contains S. Raina / A. Raina / Cornell University / corresponding author: {bool(th) and 'S. Raina is with' in th.group(1)} / {bool(th) and 'A. Raina is with' in th.group(1)} / {bool(th) and 'Cornell University' in th.group(1)} / {bool(th) and 'Corresponding author: Saksham Raina' in th.group(1)}")
    row(f"C08d-{fn[:-4]}", f"{fn}: loads the url package", "url" in (pk if fn == "main_v8.tex" else pk_r), f"packages: {pk if fn == 'main_v8.tex' else pk_r}")
mh = [re.search(r"\\markboth\{[^}]*\}\{([^}]*)\}", FILES[f]).group(1) for f in ("main_v8.tex", "main_review_v8.tex")]
row("C08e", "both main files have the same title and the same running head, with both surnames", tm and mh[0] == mh[1] == HEAD2, f"running heads: {mh}; titles equal: {tm}")
ack = FILES["body_v8.tex"][FILES["body_v8.tex"].index(r"\section*{Acknowledgment}"):]
row("C08f", "the Acknowledgment is in the plural ('The authors reviewed ... take full responsibility'; version 8.2, 'The authors ran' in 8.1) and the body has no singular 'The author'", "The authors reviewed" in ack and "take full responsibility" in ack and not re.search(r"\bThe author\b", FILES["body_v8.tex"]) and not re.search(r"\b[Ii] ", re.sub(r"\$[^$]*\$", "", ack)),
    f"'The authors reviewed' in the Acknowledgment: {'The authors reviewed' in ack}; 'take full responsibility': {'take full responsibility' in ack}; 'The author' (singular) in the body: {bool(re.search(r'\bThe author\b', FILES['body_v8.tex']))}; first-person singular in the Acknowledgment: {bool(re.search(r'\bI ', ack))}")
row("C07e", "LaTeX compilation", None, "not run: no LaTeX installation on this machine; the checks above are static only")

# write ---------------------------------------------------------------------------------------------------------------------------------------------------
buf = io.StringIO()
w = csv.writer(buf, lineterminator="\n")
w.writerow(["check_id", "check", "status", "detail"])
w.writerows(ROWS)
t = buf.getvalue()
if "--dry" not in sys.argv:
    if os.path.exists(OUT):
        if open(OUT, newline="", encoding="utf-8").read() != t:
            sys.exit(f"STOP: {OUT} exists with different content; nothing is overwritten")
        print("output exists, identical, left as it is")
    else:
        with open(OUT, "x", newline="", encoding="utf-8") as f:
            f.write(t)
        print(f"written: {OUT} ({len(ROWS)} rows)")
for cid, chk, st, det in ROWS:
    print(f"[{cid}] {st.upper():4} {chk}\n        {det[:600]}")
print(f"\n{len(ROWS)} rows: pass {sum(r[2] == 'pass' for r in ROWS)}, fail {sum(r[2] == 'fail' for r in ROWS)}, info {sum(r[2] == 'info' for r in ROWS)}")

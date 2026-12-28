"""Macros and table rows for the TREC Precision Medicine experiment (human labels), from the Kaggle run 13 log.

Input  annotations/trec_pm/kaggle_run13_log.txt (PM / PMJUDGE lines of tools/trec_pm.py). Output evidence/pm.tex.
"""
import ast
import re
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "annotations" / "trec_pm").exists() or (p / "data" / "kaggle_run13_log.txt").exists())
LOG = ROOT / "annotations" / "trec_pm" / "kaggle_run13_log.txt"
LOG = LOG if LOG.exists() else ROOT / "data" / "kaggle_run13_log.txt"
S, C, J, X = {}, {}, {}, {}
for l in LOG.read_text(encoding="utf-8").splitlines():
    if m := re.match(r"PM\[(\w+)\] test (M\w+) \| (.*)", l):
        S[m[1], m[2]] = ast.literal_eval(m[3])
    elif m := re.match(r"PM\[(\w+)\] (M\w+-M\w+) \| nDCG (\{.*?\}) \| P10 (\S+) (\[.*?\])", l):
        C[m[1], m[2]] = ast.literal_eval(m[3])          # the last line of a profile wins (Holm over all contrasts)
    elif m := re.match(r"PM\[(\w+)\] (condensed|facets|evidence vs grade) (\{.*)", l):
        X[m[1], m[2]] = ast.literal_eval(m[3])
    elif m := re.match(r"PMJUDGE \S*/(\S+)#primed \| (M\w+-M\w+) \| human (\S+) (\[.*?\]) \| llm (\S+) (\[.*?\])", l):
        J[m[1].split("@")[0], m[2]] = [(float(m[3]), *ast.literal_eval(m[4])), (float(m[5]), *ast.literal_eval(m[6]))]


def sg(x, b="$"):
    return f"{b}{'+' if x >= 0 else '-'}{b}{abs(x):.3f}"


def ci(d, lo, hi):
    return f"{sg(d)}{'' if lo <= 0 <= hi else '$^{' + chr(92) + 'dagger}$'} [{sg(lo)}, {sg(hi)}]"


def con(r):
    return ci(r["delta"], *r["ci95"]) if r else "--"


name = {"M1": "BM25", "M2": "Dense retrieval", "M3": "Hybrid candidates + cross-encoder", "M5": "M3 + all conditions in the abstract", "M5i": "M5 + subclasses",
        "M6": "M3 + all conditions in one sentence", "M6n": "M6 + nested string matches", "M7": "M6 + subclasses", "M9": "Zero-shot LLM reranker", "M9ev": "M9 + evidence term of M7"}
best = {(p, k): max(v[k] for (q, _), v in S.items() if q == p) for p in ("pinned", "strong") for k in ("ndcg10", "p10")}
rows = []
for s, n in name.items():
    c = []
    for p in ("pinned", "strong"):
        for k in ("ndcg10", "p10"):
            v = S.get((p, s))
            c.append("--" if not v else (r"\textbf{%.3f}" if v[k] == best[p, k] else "%.3f") % v[k])
    rows.append(f"{s} & {n} & " + " & ".join(c) + r"\\")
what = {"M7-M6": "subclass inference (primary)", "M6-M5": "sentence binding", "M7-M3": "evidence term", "M9-M3": "LLM reranker", "M9-M7": "LLM vs evidence",
        "M9ev-M9": "evidence on LLM", "M7-M6n": "subclasses vs string", "M5i-M5": "subclasses, no binding"}
pv = lambda r, k: "--" if not r or k not in r else ("$<$0.001" if r[k] < .001 else f"{min(1, r[k]):.3f}")
cr = []
for c, w in what.items():
    a, b = C.get(("pinned", c)), C.get(("strong", c)); k = "p" if c == "M7-M6" else "holm"
    cr.append(f"{c.replace('-', '$-$')}, {w} & {con(a)} & {pv(a, k)} & {con(b)} & {pv(b, k)}" + r"\\")
jr = []
for c in ("M7-M6", "M6-M5", "M7-M3", "M9-M3", "M9-M7", "M9ev-M9"):
    a, b = J["phi-4", c], J["Meta-Llama-3.1-8B-Instruct", c]
    assert a[0] == b[0]
    jr.append(f"{c.replace('-', '$-$')} & {ci(*a[0])} & {ci(*a[1])} & {ci(*b[1])}" + r"\\")
F = X["pinned", "facets"]; tot = {k: sum(v[x] for x in ("own", "nested_only", "sub_only", "none")) for k, v in F.items()}
so = {k: v["sub_only"] for k, v in F.items()}; good = tot["Exact"] + tot["More Specific"]
E = X["pinned", "evidence vs grade"]; pc = lambda a, b=1: f"{100 * a / b:.1f}"
ms = F["More Specific"]
out = {"pmVocDis": "49", "pmVocSub": "1,283",  # config/trec_pm_vocab.json
       "pmSysRows": "\n".join(rows), "pmConRows": "\n".join(cr), "pmJudgeRows": "\n".join(jr),
       "pmFacetPairs": f"{sum(tot.values()):,}", "pmFacetBase": pc(good, sum(tot.values())), "pmSubOnly": sum(so.values()),
       "pmSubOnlyGood": pc(so["Exact"] + so["More Specific"], sum(so.values())),
       "pmSpecN": f"{tot['More Specific']:,}", "pmSpecOwn": pc(ms["own"], tot["More Specific"]), "pmSpecNested": pc(ms["own"] + ms["nested_only"], tot["More Specific"]),
       "pmSpecSub": pc(tot["More Specific"] - ms["none"], tot["More Specific"]), "pmSubInSpec": pc(ms["any_sub"], tot["More Specific"]),
       "pmSubInNot": pc(F["Not Disease"]["any_sub"], tot["Not Disease"]), "pmSubInExact": pc(F["Exact"]["any_sub"], tot["Exact"])}
for k, n in {"none": "None", "direct": "Direct", "inferred_only": "Inf", "document_only": "Doc"}.items():
    out |= {f"pmEv{n}N": f"{E[k]['n']:,}", f"pmEv{n}Rel": pc(E[k]["rel"]), f"pmEv{n}Def": pc(E[k]["definitely"])}
for p, t in (("pinned", "P"), ("strong", "S")):
    for c in what:
        if r := C.get((p, c)):
            k = "pm" + t + c.replace("6n", "6Nested").replace("5i", "5Sub").translate(str.maketrans({"-": "V", "1": "One", "3": "Three", "5": "Five", "6": "Six", "7": "Seven", "9": "Nine"}))
            out |= {k: sg(r["delta"]), k + "lo": sg(r["ci95"][0]), k + "hi": sg(r["ci95"][1]), k + "p": f"{r['p']:.3f}", k + "cnt": r["nonzero"]}
    r = X[p, "condensed"]["M7-M6"]; out |= {f"pm{t}Cond": con(r).replace("$^{\\dagger}$", "")}
Path(__file__).with_name("pm.tex").write_text("% generated by pm_from_log.py; do not edit\n" + "\n".join(r"\newcommand{\%s}{%s}" % kv for kv in out.items()) + "\n", encoding="utf-8")
print("\n".join(f"{k}: {v}" for k, v in out.items()))

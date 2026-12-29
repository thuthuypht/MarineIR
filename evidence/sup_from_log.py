"""Macros and table rows of the condition-level training and the TREC Genomics 2005 test from the SUP / GEN lines of the Kaggle logs.

Input  annotations/graph_rag/sup_dev_log.txt, sup_fuse_log.txt (development, topics of 2020) and sup_test_log.txt (one frozen run)
       sup_posthoc_log.txt: exploratory controls computed on the stored scores after the test had been read
Output evidence/sup.tex
"""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = next(d for d in [*(p / "annotations" / "graph_rag" for p in HERE.parents), HERE / "data"] if (d / "sup_dev_log.txt").exists())
D, DC, T, TC, KV = {}, {}, {}, {}, {}
for f in ("sup_dev_log.txt", "sup_fuse_log.txt", "sup_test_log.txt"):
    for l in (SRC / f).read_text(encoding="utf-8").splitlines() if (SRC / f).exists() else ():
        if m := re.match(r"SUP \w+ \| (.+?) \| nDCG10 ([\d.]+) \| P10 ([\d.]+)", l):
            D[m[1]] = (float(m[2]), float(m[3]))
        elif m := re.match(r"SUP dev2020 \| (.+?) - (.+?) \| (\S+) (\[.*?\]) p (\S+) nonzero (\d+)", l):
            DC[m[1], m[2]] = (float(m[3]), *ast.literal_eval(m[4]), float(m[5]))
        elif m := re.match(r"GEN test \| (primary|secondary|descriptive) \| (.+?) - (.+?) \| (\S+) (\[.*?\]) p (\S+)(?: holm (\S+))? nonzero (\d+) \| P10 (\S+) (\[.*?\]) \| AP100 (\S+) (\[.*?\])", l):
            TC[m[2], m[3]] = {"role": m[1], "g": (float(m[4]), *ast.literal_eval(m[5])), "p": float(m[6]), "h": float(m[7]) if m[7] else None, "pten": (float(m[9]), *ast.literal_eval(m[10])), "ap": (float(m[11]), *ast.literal_eval(m[12]))}
        elif m := re.match(r"GEN test \| (.+?) \| nDCG10 ([\d.]+) \| P10 ([\d.]+) \| AP100 ([\d.]+) \| (.*)", l):
            T[m[1]] = (float(m[2]), float(m[3]), float(m[4]), dict((a, float(b)) for a, b in re.findall(r"([\w-]+) ([\d.]+)", m[5])))
        elif m := re.match(r"GEN topics with a relevant abstract (\d+) of (\d+), clusters (\d+), judged pairs (\d+), relevant (\d+)", l):
            KV |= dict(zip(("supUsed", "supAsked", "supClusters", "supJudged", "supRelevant"), (f"{int(x):,}" for x in m.groups())))
        elif m := re.match(r"GEN capped recall of the candidates (\{.*\})", l):
            KV["supRecText"] = "%.3f" % ast.literal_eval(m[1])["text"]; KV["supRecGraph"] = "%.3f" % ast.literal_eval(m[1])["graph"]
        elif m := re.match(r"GEN (\{.*\})", l):
            KV["supCorpus"] = f"{ast.literal_eval(m[1])['corpus']:,}"
        elif m := re.match(r"GEN prepared (\d+) pairs, with facts ([\d.]+), all concepts supported ([\d.]+)", l):
            KV |= {"supPairs": f"{int(m[1]):,}", "supFactShare": f"{100 * float(m[2]):.0f}", "supAllShare": f"{100 * float(m[3]):.0f}"}
PH, PC = {}, {}
for l in (SRC / "sup_posthoc_log.txt").read_text(encoding="utf-8").splitlines():
    if m := re.match(r"GEN posthoc \| (.+?) \| nDCG10 ([\d.]+) \| P10 ([\d.]+)", l):
        PH[m[1]] = (float(m[2]), float(m[3]))
    elif m := re.match(r"GEN posthoc \| (.+?) - (.+?) \| (\S+) (\[.*?\]) p (\S+) nonzero", l):
        PC[m[1], m[2]] = (float(m[3]), *ast.literal_eval(m[4]), float(m[5]))
    elif m := re.match(r"GEN posthoc primary: better (\d+), worse (\d+), equal (\d+); .* (\S+) to (\S+)$", l):
        KV |= {"supBetter": m[1], "supWorse": m[2], "supEqual": m[3], "supLooLo": f"$+${float(m[4]):.3f}", "supLooHi": f"$+${float(m[5]):.3f}"}
for l in (SRC / "test_log.txt").read_text(encoding="utf-8").splitlines():
    if m := re.match(r"FUSE test \| paper rule \| nDCG10 ([\d.]+) \| P10 ([\d.]+)", l):
        D["paper rule"] = (float(m[1]), float(m[2]))
TBD = r"\textbf{??}"
sg = lambda x: f"{'$+$' if x >= 0 else '$-$'}{abs(x):.3f}"
pv = lambda v: TBD if v is None else "$<$0.001" if v < .001 else f"{min(v, 1):.3f}"
con = lambda r: TBD if not r else f"{sg(r[0])}{'' if r[1] <= 0 <= r[2] else '$^{' + chr(92) + 'dagger}$'} [{sg(r[1])}, {sg(r[2])}]"
# name in the test, name in the development logs, label, macro
ROWS = [("BM25", None, "BM25", "Bm"), ("cross-encoder", "cross-encoder", "Cross-encoder, untrained", "Ce"), ("graph rule", "paper rule", "Cross-encoder, untrained + paper rule", "Rule"), ("Qwen3-Reranker", "Qwen3-Reranker", "Qwen3-Reranker-4B", "Qwen"), ("verifier zero-shot", "chain", "Condition verifier, untrained", "Zero"), None,
        ("overall0", "overall0", "Verifier, one label", "OvO"), ("overall1", "overall1", "Verifier, one label, facts", "OvF"), ("cond0", "cond0", "Verifier, condition labels", "CoO"), ("cond1", "cond1", "Verifier, condition labels, facts", "CoF"),
        ("cross-encoder fine-tuned", "CE text", "Cross-encoder, trained", "Ft"), None,
        ("text", "ce+cross", "Text combination", "Txt"), ("full, one label", "ce+cross+0.5*overall0", "\\ + verifier, one label", "FuOne"), ("full, no facts", "ce+cross+0.5*cond0", "\\ + verifier, condition labels", "FuNo"), ("full", "ce+cross+0.5*cond1", "\\ + verifier, condition labels, facts", "Fu")]
R = [r for r in ROWS if r]; bd = [max(D[r[1]][k] for r in R if r[1]) for k in (0, 1)]; bt = [max((T[r[0]][k] for r in R if r[0] in T), default=0) for k in (0, 1, 2)]
cell = lambda v, b: (r"\textbf{%.3f}" if v == b else "%.3f") % v
rows = [r"\addlinespace" if r is None else f"{r[2]} & " + " & ".join([cell(D[r[1]][k], bd[k]) if r[1] else "--" for k in (0, 1)] + [cell(T[r[0]][k], bt[k]) if r[0] in T else TBD for k in (0, 1, 2)]) + r"\\" for r in ROWS]
CON = [("full", "text", "Condition verifier added to the text combination (primary)"), ("cond1", "overall0", "Condition labels and facts vs.\\ one label"), ("cond0", "overall0", "Condition labels vs.\\ one label"), ("cond1", "cond0", "Facts in the trained verifier"), ("cond1", "verifier zero-shot", "Trained vs.\\ untrained verifier"),
       ("full", "full, one label", "Condition labels and facts in the combination"), ("full", "cross-encoder fine-tuned", "Full system vs.\\ trained cross-encoder"), ("full", "Qwen3-Reranker", "Full system vs.\\ Qwen3-Reranker"), ("cond1", "cross-encoder fine-tuned", "Condition verifier vs.\\ trained cross-encoder")]
dv, short = {r[0]: D[r[1]][0] for r in R if r[1]}, {r[0]: r[3] for r in R}
crow = [f"{n} & {sg(dv[a] - dv[b])} & {con(TC[a, b]['g'] if (a, b) in TC else None)} & {pv((TC[a, b]['h'] if i else TC[a, b]['p']) if (a, b) in TC else None)}" + r"\\" + (r"\addlinespace" if not i else "") for i, (a, b, n) in enumerate(CON)]
out = {"supSysRows": "\n".join(rows), "supConRows": "\n".join(crow), "supTopics": "40", "supClusters": "27", "supCommit": "ca27b54", "supCorpus": TBD, **KV}
TPL = ("gene-disease", "gene-process", "gene-gene", "mutation")
for n, k in short.items():
    out |= {f"supDev{k}": "%.3f" % dv[n]} if n in dv else {}
    v = T.get(n); out |= {f"supTest{k}": "%.3f" % v[0] if v else TBD, f"supTest{k}P": "%.3f" % v[1] if v else TBD, f"supTest{k}A": "%.3f" % v[2] if v else TBD}
for a in short:
    for b in short:
        if a in dv and b in dv and (a, b) in {*TC, *(c[:2] for c in CON)}:
            k = f"sup{short[a]}V{short[b]}"; r = TC.get((a, b)); out[k + "D"] = sg(dv[a] - dv[b])
            out |= {k: sg(r["g"][0]), k + "lo": sg(r["g"][1]), k + "hi": sg(r["g"][2]), k + "p": pv(r["p"]), k + "h": pv(r["h"]), k + "abs": "%.3f" % abs(r["g"][0])} if r else {k + x: TBD for x in ("", "lo", "hi", "p", "h", "abs")}
for (a, b), r in DC.items():
    q = {"cond0": "CoO", "cond1": "CoF", "overall0": "OvO", "overall1": "OvF", "chain": "Zero", "chain+graph": "ZeroG", "Qwen3-Reranker": "Qwen", "CE text": "Ft"}
    if a in q and b in q:
        k = f"supDev{q[a]}V{q[b]}"; out |= {k: sg(r[0]), k + "lo": sg(r[1]), k + "hi": sg(r[2]), k + "p": pv(r[3])}
for (a, b), k in {("text + 0.5 BM25", "text"): "PhBm", ("text + 0.5 dense", "text"): "PhDe", ("text + 0.5 Qwen3-Reranker", "text"): "PhQw", ("text + 0.5 verifier zero-shot", "text"): "PhZe", ("full", "text + 0.5 verifier zero-shot"): "PhFuZe", ("full", "text + 0.5 Qwen3-Reranker"): "PhFuQw", ("text + rule", "text"): "PhRu", ("full + rule", "full"): "PhFuRu", ("graph rule", "cross-encoder fine-tuned"): "PhRuFt", ("cond1 + rule", "cond1"): "PhCoRu", ("text + 0.5 overall1", "text"): "PhOvF"}.items():
    r = PC[a, b]; out |= {"sup" + k: sg(r[0]), f"sup{k}lo": sg(r[1]), f"sup{k}hi": sg(r[2]), f"sup{k}p": pv(r[3])}
WN = [("BM25", "BM25"), ("dense", "Dense retrieval"), ("Qwen3-Reranker", "Qwen3-Reranker-4B"), ("verifier zero-shot", "Verifier, untrained"), ("overall0", "Verifier, one label"), ("overall1", "Verifier, one label, facts"), ("cond0", "Verifier, condition labels"), ("cond1", "Verifier, condition labels, facts")]
out["supPhRows"] = "\n".join(f"{n} & " + " & ".join("%.3f" % PH[f"text + {w} {k}"][0] for w in ("0.25", "0.5", "1.0")) + f" & {con(next((PC[c] for c in ((f'text + 0.5 {k}', 'text'),) if c in PC), TC.get(({'overall0': 'full, one label', 'cond0': 'full, no facts', 'cond1': 'full'}.get(k), 'text'), {}).get('g')))}" + r"\\" for k, n in WN)
trow = [f"{r[2]} & " + " & ".join("%.3f" % T[r[0]][3][t] if r[0] in T else TBD for t in TPL) + r"\\" if r else r"\addlinespace" for r in ROWS]
out["supTplRows"] = "\n".join(trow)
(HERE / "sup.tex").write_text("% generated by sup_from_log.py; do not edit\n" + "\n".join(r"\newcommand{\%s}{%s}" % kv for kv in out.items()) + "\n", encoding="utf-8")
if __name__ == "__main__":
    print("\n".join(f"{k}: {v}" for k, v in out.items()))

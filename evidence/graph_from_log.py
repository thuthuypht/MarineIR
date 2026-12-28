"""Macros and table rows of the witness-graph experiment from the FUSE / MARINE / GRAPH / KG lines of the Kaggle logs.

Input  annotations/graph_rag/dev_log.txt (development topics, cross-validated), test_log.txt (frozen run on the 2020 topics) and
       marine_log.txt (40 marine questions, LLM labels).
Output evidence/graph.tex
"""
import ast
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = next(d for d in [*(p / "annotations" / "graph_rag" for p in HERE.parents), HERE / "data"] if (d / "dev_log.txt").exists())
S, C, M, MC, KV, PR = {}, {}, {}, {}, {}, {}
for f in ("dev_log.txt", "test_log.txt", "marine_log.txt"):
    if not (SRC / f).exists():
        continue
    for l in (SRC / f).read_text(encoding="utf-8").splitlines():
        if m := re.match(r"FUSE (dev|test) \| (.+?) \| nDCG10 ([\d.]+) \| P10 ([\d.]+)", l):
            if (m[1] == "dev") == f.startswith("dev"):
                S[m[1], m[2]] = (float(m[3]), float(m[4]))
        elif m := re.match(r"FUSE (dev|test) \| (.+?) - (.+?) \| (\S+) (\[.*?\]) p (\S+) nonzero (\d+) \| P10 (\S+) (\[.*?\])", l):
            if (m[1] == "dev") == f.startswith("dev"):
                C[m[1], m[2], m[3]] = (float(m[4]), *ast.literal_eval(m[5]), float(m[6]), int(m[7]), float(m[8]), *ast.literal_eval(m[9]))
        elif m := re.match(r"MARINE (\w+) (\w+) \| (.+?) \| nDCG10 ([\d.]+) \| labelled ([\d.]+)", l):
            M[m[1], m[2], m[3]] = (float(m[4]), float(m[5]))
        elif m := re.match(r"MARINE (\w+) (\w+) \| (.+?) - (.+?) \| (\S+) (\[.*?\]) p (\S+)", l):
            MC[m[1], m[2], m[3], m[4]] = (float(m[5]), *ast.literal_eval(m[6]), float(m[7]))
        elif m := re.match(r"PROBE (\d+) pairs \| (\{.*\})", l):
            PR = ast.literal_eval(m[2]); KV[f[:3], "probe"] = int(m[1])
        elif m := re.match(r"(KG|GRAPH) (\{.*\})", l):
            KV[f[:3], m[1]] = ast.literal_eval(m[2])
        elif m := re.match(r"GRAPH prepared (\d+) pairs \| capped recall@100 (\{.*?\})", l):
            KV[f[:3], "recall"] = ast.literal_eval(m[2]); KV[f[:3], "pairs"] = int(m[1])


def sg(x):
    return f"{'$+$' if x >= 0 else '$-$'}{abs(x):.3f}"


def con(r):
    return "--" if not r else f"{sg(r[0])}{'' if r[1] <= 0 <= r[2] else '$^{' + chr(92) + 'dagger}$'} [{sg(r[1])}, {sg(r[2])}]"


def pv(r, holm=None):
    v = holm if holm is not None else (r[3] if r else None)
    return "--" if v is None else "$<$0.001" if v < .001 else f"{min(v, 1):.3f}"


ROWS = [("BM25*", "BM25"), ("dense*", "Dense retrieval (BGE-base)"), ("PPR*", "Additive PageRank ($s_{+}$)"), ("CPPR*", "Conjunctive PageRank ($s_{\\wedge}$)"), None,
        ("cross-encoder", "Cross-encoder (M3)"), ("M7 rule", "Sentence rule (M7)"), ("paper rule", "Paper rule"), ("graph rule", "Graph rule"), None,
        ("Qwen3-Reranker", "Qwen3-Reranker-4B"), ("chain", "Condition verifier, text only"), ("chain+rewired", "Condition verifier, rewired facts"), ("chain+graph", "Condition verifier, witness facts"), None,
        ("CE text", "Fine-tuned cross-encoder, text only"), ("CE graph", "Fine-tuned cross-encoder, witness facts"), ("GNN text+graph", "Graph neural network combiner"),
        ("LTR text single", "LambdaMART, text"), ("LTR text", "LambdaMART, text (matched)"), ("LTR text+graph", "LambdaMART, text and graph")]
shown = {r[0] for r in ROWS if r}
best = {(p, k): max((v[k] for (q, n), v in S.items() if q == p and n in shown), default=0) for p in ("dev", "test") for k in (0, 1)}
rows = []
for r in ROWS:
    if r is None:
        rows.append(r"\addlinespace"); continue
    c = []
    for p in ("dev", "test"):
        for k in (0, 1):
            v = S.get((p, r[0])); c.append("--" if not v else (r"\textbf{%.3f}" if v[k] == best[p, k] else "%.3f") % v[k])
    rows.append(f"{r[1]} & " + " & ".join(c) + r"\\")
SEC = [("LTR text+graph", "LTR text", "Graph evidence, matched text system"), ("CPPR*", "PPR*", "Conjunctive vs.\\ additive PageRank"), ("graph rule", "cross-encoder", "Graph rule vs.\\ text"), ("graph rule", "M7 rule", "Graph rule vs.\\ sentence rule"), ("chain", "Qwen3-Reranker", "Condition verifier vs.\\ reranker"),
       ("chain+graph", "chain", "Witness facts in the verifier"), ("chain+graph", "chain+rewired", "Witness vs.\\ rewired facts"), ("CE graph", "CE text", "Witness facts in the cross-encoder"), ("LTR text+graph", "CE text", "Full system vs.\\ cross-encoder"),
       ("LTR text+graph", "Qwen3-Reranker", "Full system vs.\\ Qwen3-Reranker")]
PRIM = ("LTR text+graph", "LTR text single")


def holm(part):
    p = sorted((C[part, a, b][3], (a, b)) for a, b, _ in SEC if (part, a, b) in C); out, run = {}, 0
    for i, (v, k) in enumerate(p):
        run = max(run, v * (len(p) - i)); out[k] = min(1, run)
    return out


H = {p: holm(p) for p in ("dev", "test")}
crow = [f"Graph evidence (primary) & {con(C.get(('dev', *PRIM)))} & {pv(C.get(('dev', *PRIM)))} & {con(C.get(('test', *PRIM)))} & {pv(C.get(('test', *PRIM)))}" + r"\\", r"\addlinespace"]
for a, b, n in SEC:
    crow.append(f"{n} & {con(C.get(('dev', a, b)))} & {pv(C.get(('dev', a, b)), H['dev'].get((a, b)))} & {con(C.get(('test', a, b)))} & {pv(C.get(('test', a, b)), H['test'].get((a, b)))}" + r"\\")
ABL = [("LTR text+links", "LTR text", "Text + condition links"), ("LTR text+relations", "LTR text", "Text + relations and background paths"), ("LTR text+search", "LTR text", "Text + PageRank scores"), ("LTR text+symbolic", "LTR text", "Text + all symbolic features"), ("LTR text+grounded", "LTR text", "Text + models that read the facts"),
       None, ("LTR graph-links", "LTR text+graph", "Full system without condition links"), ("LTR graph-relations", "LTR text+graph", "Full system without relations"), ("LTR graph-search", "LTR text+graph", "Full system without PageRank"), ("LTR graph-chain", "LTR text+graph", "Full system without grounded verifier"), ("LTR graph-ce", "LTR text+graph", "Full system without grounded cross-encoder")]
arow = [r"\addlinespace" if x is None else f"{x[2]} & {con(C.get(('dev', x[0], x[1])))} & {con(C.get(('test', x[0], x[1])))}" + r"\\" for x in ABL]
MR = [("M3", "Cross-encoder (M3)"), ("M4", "Passage selection (M4)"), ("M7", "Event rule (M7)"), ("M9", "LLM reranker (M9)"), ("chain", "Condition verifier, text only"), ("chain+rewired", "Condition verifier, rewired facts"), ("chain+graph", "Condition verifier, event-graph facts")]
MCR = [("chain+graph", "chain", "Event-graph facts vs.\\ none"), ("chain+graph", "chain+rewired", "Event-graph vs.\\ rewired facts"), ("chain+graph", "M3", "Verifier with facts vs.\\ M3"), ("chain+graph", "M7", "Verifier with facts vs.\\ M7"), ("chain+graph", "M9", "Verifier with facts vs.\\ M9"), ("chain", "M9", "Verifier without facts vs.\\ M9")]
mcrow = [f"{n} & " + " & ".join(con(MC.get((j, p, a, b))) for j, p in (("phi", "all"), ("llama", "all"))) + r"\\" for a, b, n in MCR]
mrow = [f"{n} & " + " & ".join("%.3f" % M[j, p, s][0] if (j, p, s) in M else "--" for j in ("phi", "llama") for p in ("test", "all")) + r"\\" for s, n in MR]
out = {"wgSysRows": "\n".join(rows), "wgConRows": "\n".join(crow), "wgAblRows": "\n".join(arow), "wgMarRows": "\n".join(mrow), "wgMarConRows": "\n".join(mcrow)}
short = {"CPPR*": "Cppr", "PPR*": "Ppr", "cross-encoder": "Ce", "M7 rule": "Sent", "paper rule": "Paper", "graph rule": "Graph", "Qwen3-Reranker": "Qwen", "chain": "Chain", "chain+graph": "ChainG", "chain+rewired": "ChainR", "CE text": "Ft", "CE graph": "FtG",
         "LTR text": "T", "LTR text+graph": "F", "LTR text single": "Tone", "GNN text+graph": "Gnn", "BM25*": "Bm", "dense*": "Dense"}
for (p, a, b), r in C.items():
    if a in short and b in short:
        k = f"wg{p.capitalize()}{short[a]}V{short[b]}"; out |= {k: sg(r[0]), k + "lo": sg(r[1]), k + "hi": sg(r[2]), k + "abs": f"{abs(r[0]):.3f}", k + "p": pv(r), k + "h": pv(r, H[p].get((a, b))), k + "cnt": r[4], k + "pten": sg(r[5]), k + "ptenlo": sg(r[6]), k + "ptenhi": sg(r[7])}
for (p, a), v in S.items():
    if a in short:
        out |= {f"wg{p.capitalize()}{short[a]}N": f"{v[0]:.3f}", f"wg{p.capitalize()}{short[a]}P": f"{v[1]:.3f}"}
for (j, p, a, b), r in MC.items():
    if a in ("chain", "chain+graph") and b in (*short, "M3", "M7", "M9"):
        k = f"wgMar{j.capitalize()}{p.capitalize()}{short[a]}V" + {"M3": "MThree", "M7": "MSeven", "M9": "MNine"}.get(b, short.get(b, "")); out |= {k: sg(r[0]), k + "abs": f"{abs(r[0]):.3f}", k + "lo": sg(r[1]), k + "hi": sg(r[2])}
for (f, k), v in KV.items():
    if k in ("KG", "GRAPH"):
        out |= {f"wg{f.capitalize()}{re.sub('[^a-zA-Z]', '', x)}": f"{y:,}" for x, y in v.items() if isinstance(y, int)}
    elif k == "probe":
        out["wgProbePairs"] = f"{v:,}"
    elif k == "recall":
        out |= {f"wg{f.capitalize()}Rec{re.sub('[^a-zA-Z]', '', x)}": f"{y:.3f}" for x, y in v.items()}
    else:
        out[f"wg{f.capitalize()}Pairs"] = f"{v:,}"
for k, v in PR.items():
    n = "wgProbe" + k.capitalize(); f3 = lambda x: f"{'$+$' if x >= 0 else '$-$'}{abs(x):.2f}"
    out |= {n + "N": v["n"], n + "Own": f3(v["own"]), n + "Others": f3(v["others"]), n + "Most": f"{100 * v['own_drops_most']:.0f}"}
(HERE / "graph.tex").write_text("% generated by graph_from_log.py; do not edit\n" + "\n".join(r"\newcommand{\%s}{%s}" % kv for kv in out.items()) + "\n", encoding="utf-8")
if __name__ == "__main__":
    print("\n".join(f"{k}: {v}" for k, v in out.items()))

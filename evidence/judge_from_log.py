"""Macros and tables for the LLM-judge results (Section 'Results with LLM relevance labels').

Inputs (both in annotations/llmjudge/, transcribed from the Kaggle logs of runs 11 and 12):
  kaggle_run12_judges.json        judge configurations: agreement with NIST (TREC-COVID) and with the experts
  kaggle_run12_eval_compact.txt   EVAL lines of tools/eval_report.py for every label set, run and setting
Writes evidence/judge.tex.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "annotations" / "llmjudge"
if not SRC.exists():                      # standalone copy of the manuscript folder
    SRC = Path(__file__).resolve().parent / "data"
J = json.loads((SRC / "kaggle_run12_judges.json").read_text())
SYS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M9ev", "M6h", "M7h", "M8h"]
CON = ["M7-M6", "M6-M5", "M5-M3", "M7-M3", "M8-M3", "M8-M7", "M4-M3", "M9-M3", "M7-M9", "M9ev-M9", "M7h-M6h", "M7h-M7", "M6h-M6",
       "Etest", "Eall", "EtestH", "AM7-M6", "AM7-M3", "AM8-M3", "AM9-M3", "AM9ev-M9", "AM7-M9"]
E = {}
for line in (SRC / "kaggle_run12_eval_compact.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    lab, lam, mu, excl, nd, cs = line.split("|")
    E[lab] = {"lam": float(lam), "mu": float(mu), "excl": excl, "nd": dict(zip(SYS, nd.split())),
              "c": {k: (v.split() if v != "-" else None) for k, v in zip(CON, cs.split(";"))}}
out = {}


def num(s):
    return float(s.replace("+.", "+0.").replace("-.", "-0.")) if s.startswith(("+", "-")) else float("0" + s if s.startswith(".") else s)


def sg(x):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.3f}"


def cell(v, n=False):
    if not v:
        return "--"
    d, lo, hi = num(v[0]), num(v[1]), num(v[2])
    star = "" if lo <= 0 <= hi else "$^{\\dagger}$"
    return f"{sg(d)}{star}\\newline [{sg(lo)}, {sg(hi)}]"


def nd(lab, s):
    v = E[lab]["nd"].get(s, "-")
    return "--" if v == "-" else f"0{v}" if v.startswith(".") else v


# judge configurations
P = J["external_prepare"]
out.update({"jxDocs": f"{P['documents']:,}", "jxTopics": P["topics"], "jxNist": f"{P['nist_labels']:,}", "jxPairs": f"{P['pairs']:,}",
            "jxSample": P["sample_pairs"], "jxBMnist": f"{P['ndcg10_nist']['BM25']:.3f}", "jxCEnist": f"{P['ndcg10_nist']['BM25+MiniLM-CE']:.3f}",
            "jxBGEnist": f"{P['ndcg10_nist']['BM25+bge-reranker-v2-m3']:.3f}", "jxJudged": f"{100 * P['judged_at_10']:.0f}",
            "jxBMpub": f"{P['published_beir']['BM25']:.3f}", "jxCEpub": f"{P['published_beir']['BM25+MiniLM-CE']:.3f}"})
rows = []
letters = "ABCDE"
for L, c in zip(letters, J["candidates"]):
    st, tp, pr = c["strat"], c["top10"], c["practice"]
    for k, v in (("kw", st["kw"]), ("kbOne", st["kb1"]), ("kbTwo", st["kb2"]), ("top", tp["kw"]), ("r", c["topic_r"]),
                 ("eOne", pr["kw1"]), ("eTwo", pr["kw2"])):
        out[f"jc{L}{k}"] = f"{v:.2f}"
    g = c["pool"]; n = sum(g.values())
    out[f"jc{L}twoPct"] = f"{100 * g.get('2', 0) / n:.0f}"; out[f"jc{L}onePct"] = f"{100 * g.get('1', 0) / n:.0f}"
    prim = "$^{\\ast}$" if c["spec"] == J["primary"] else ""
    rows.append(f"{c['name']}{prim} & {c['mode']} & {st['kw']:.2f} & {st['kb1']:.2f} & {st['kb2']:.2f} & {tp['kw']:.2f} & "
                f"{c['topic_r']:.2f} & {pr['kw1']:.2f} & {pr['kw2']:.2f} \\\\")
out["jExpertsKw"] = f"{J['practice_experts']['kw']:.2f}"
out["jRAgreeKw"] = f"{J['run11_agreement_llama_granite']['kw']:.2f}"
vs = J["validation_sample"]
out["jvPairs"] = vs["pairs"]; out["jvPoolTwo"] = vs["main_pool_strata"]["2"]; out["jvPoolOne"] = vs["main_pool_strata"]["1"]
out["jvPoolZero"] = vs["main_pool_strata"]["0"]
out["jvPoolTwoPct"] = f"{100 * vs['main_pool_strata']['2'] / sum(vs['main_pool_strata'].values()):.1f}"

# MarineIR results: primary = P (Phi-4), sensitivity: Llama primed (L), Granite primed (G); run-11 labels in the release
LABS = {"P": "P-main:P~primed", "L": "main:L~primed", "G": "main:G~primed"}
NAMES = {"P": "Phi-4 (4-bit)$^{\\ast}$", "L": "Llama-3.1-8B", "G": "Granite-3.3-8B"}
res_rows = []
for k, lab in LABS.items():
    vals = " & ".join(nd(lab, s) for s in ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M9ev", "M7h"])
    res_rows.append(f"{NAMES[k]} & {vals} \\\\")
    e = E[lab]
    out[f"jr{k}lam"] = f"{e['lam']:g}"; out[f"jr{k}excl"] = e["excl"].split(":")[0]; out[f"jr{k}exclTest"] = e["excl"].split(":")[1]
    for s in SYS:
        out[f"jr{k}{s.replace('9ev', 'Nev').replace('h', 'H')}"] = nd(lab, s)
con_rows = []
spec = [("M7 $-$ M6 (primary), test", "main", "M7-M6"), ("M7 $-$ M6, inference-eligible test questions", "main", "Etest"),
        ("M6 $-$ M5, test", "main", "M6-M5"), ("M7 $-$ M3, test", "main", "M7-M3"), ("M4 $-$ M3, test", "main", "M4-M3"),
        ("M7h $-$ M6h, test", "main", "M7h-M6h"), ("M9 $-$ M3, all questions", "main", "AM9-M3"),
        ("M7 $-$ M9, all questions", "main", "AM7-M9"), ("M9ev $-$ M9, all questions", "main", "AM9ev-M9"),
        ("M7 $-$ M6, test, strong text profile", "strong", "M7-M6"), ("M7 $-$ M3, test, strong text profile", "strong", "M7-M3"),
        ("M7 $-$ M6, test, fixed $\\lambda=0.25$, $\\mu=1$", "main-fixed", "M7-M6")]
for title, kind, key in spec:
    cells = []
    for k in ("P", "L", "G"):
        lab = (("P-" if k == "P" else "") + f"{kind}:{k}~primed")
        cells.append(cell(E[lab]["c"].get(key)))
    con_rows.append(f"{title} & " + " & ".join(cells) + " \\\\")
for k in ("P", "L", "G"):
    for kind, tag in (("main", ""), ("strong", "S"), ("main-fixed", "F")):
        lab = (("P-" if k == "P" else "") + f"{kind}:{k}~primed")
        for key in CON:
            v = E[lab]["c"].get(key)
            if v:
                nm = f"jd{tag}{k}" + re.sub(r"[^A-Za-z]", "", key.replace("9ev", "Nev").replace("h", "H").replace("-", "")
                                            .replace("1", "One").replace("3", "Three").replace("4", "Four").replace("5", "Five")
                                            .replace("6", "Six").replace("7", "Seven").replace("8", "Eight").replace("9", "Nine"))
                out[nm] = sg(num(v[0])); out[nm + "lo"] = sg(num(v[1])); out[nm + "hi"] = sg(num(v[2]))
                if key.startswith("E"):
                    out[nm + "n"] = v[3]; out[nm + "diff"] = v[4]
# strong-profile text baselines
for k in ("P", "L", "G"):
    lab = ("P-" if k == "P" else "") + f"strong:{k}~primed"
    out[f"js{k}MThree"] = nd(lab, "M3"); out[f"js{k}MSeven"] = nd(lab, "M7")

W = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
with open(Path(__file__).with_name("judge.tex"), "w", encoding="utf-8") as f:
    f.write("% Generated by evidence/judge_from_log.py from annotations/llmjudge/ (Kaggle runs 11 and 12). Do not edit.\n")
    for k, v in out.items():
        name = re.sub(r"[^A-Za-z]", "", "".join(W.get(ch, ch) for ch in k))
        f.write(f"\\newcommand{{\\{name}}}{{{v}}}\n")
    f.write("\\newcommand{\\jJudgeRows}{%\n" + "\n".join(rows) + "}\n")
    f.write("\\newcommand{\\jResRows}{%\n" + "\n".join(res_rows) + "}\n")
    f.write("\\newcommand{\\jConRows}{%\n" + "\n".join(con_rows) + "}\n")
print(len(out), "macros")

"""Check the transcribed LLM-judge numbers (annotations/llmjudge/kaggle_run12_*.{txt,json}) against the run directories
of Kaggle runs 11 and 12 in results/ (evaluation report.json, external_summary.json, practice_summary.json).
Prints the number of values checked and every mismatch; exits with status 1 if any value differs."""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "annotations" / "llmjudge"
if not (ROOT / "results").exists():
    sys.exit("results/ not found: run this script from the code repository (github.com/thuthuypht/MarineIR)")
SYS = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M9ev", "M6h", "M7h", "M8h"]
comp = {}
for line in (SRC / "kaggle_run12_eval_compact.txt").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        lab, lam, mu, ex, nd, cs = line.split("|")
        comp[lab] = (float(lam), nd.split(), cs.split(";"))
short = lambda l: (l.replace("Meta-Llama-3.1-8B-Instruct", "L").replace("granite-3.3-8b-instruct", "G")  # noqa: E731
                   .replace("phi-4@4bit", "P").replace("consensus", "C").replace("#", "~"))
num = lambda s: float(s.replace("+.", "0.").replace("-.", "-0."))  # noqa: E731
n = bad = 0
for e in sorted(glob.glob(str(ROOT / "results" / "*_evaluation_*"))):
    p = Path(e) / "report.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text())
    lab = short(r["label"])
    if lab not in comp:
        continue
    lam, nd, cs = comp[lab]
    checks = [(r["selected_weight"], lam, 1e-9)]
    for s, v in zip(SYS, nd):
        x = r["systems"].get(s, {}).get("test_ndcg10")
        checks.append((x, None if v == "-" else float("0" + v), 6e-4))
    con = {c["comparison"]: c for c in r["contrasts_test"]}
    for key, v in zip(["M7-M6", "M6-M5", "M5-M3", "M7-M3", "M8-M3", "M8-M7", "M4-M3", "M9-M3", "M7-M9", "M9ev-M9", "M7h-M6h",
                       "M7h-M7", "M6h-M6"], cs[:13]):
        if v != "-":
            d, lo, hi = (num(t) for t in v.split()[:3])
            c = con[key]
            checks += [(float(c["delta_ndcg10"]), d, 6e-5), (float(c["ci95_low"]), lo, 6e-5), (float(c["ci95_high"]), hi, 6e-5)]
    el = r["eligible"]["test"]
    d, lo, hi = (num(t) for t in cs[13].split()[:3])
    checks += [(el["delta"], d, 6e-5), (el["ci95"][0], lo, 6e-5), (el["ci95"][1], hi, 6e-5)]
    for got, want, tol in checks:
        n += 1
        if (got is None) != (want is None) or (got is not None and abs(got - want) > tol):
            bad += 1
            print("MISMATCH", r["label"], got, want)
J = json.loads((SRC / "kaggle_run12_judges.json").read_text())
for c in J["candidates"]:
    for jd in glob.glob(str(ROOT / "results" / "*_judge_*")):
        meta = json.loads((Path(jd) / "judge.json").read_text())
        if c["spec"] not in meta["models"]:
            continue
        if (Path(jd) / "external_summary.json").exists():
            s = json.loads((Path(jd) / "external_summary.json").read_text())["judges"][c["spec"]]
            for got, want in ((s["stratified_sample"]["kappa_linear"], c["strat"]["kw"]), (s["top10_judged"]["kappa_linear"], c["top10"]["kw"]),
                              (s["per_topic_pearson"], c["topic_r"])):
                n += 1; bad += abs(got - want) > 1e-6
        if (Path(jd) / "practice_summary.json").exists():
            s = json.loads((Path(jd) / "practice_summary.json").read_text())["judges"][c["spec"]]
            for got, want in ((s["expert_1"]["kappa_linear"], c["practice"]["kw1"]), (s["expert_2"]["kappa_linear"], c["practice"]["kw2"])):
                n += 1; bad += abs(got - want) > 1e-6
print(f"{n} values checked, {bad} mismatches")
sys.exit(1 if bad else 0)

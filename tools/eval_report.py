"""Compact report of evaluation runs (for logs and the manuscript), with the pre-declared eligible-subset analysis.

  python tools/eval_report.py --evaluation results/<evaluation run> [--label name] [--evaluation ... --label ...]

For each evaluation: nDCG@10 of every system on the test families (and on all 40 questions), the contrasts of
contrasts.tsv on the test split, and the primary contrast M7-M6 on the inference-eligible test questions (a requested
taxon or place has a descendant in the ontology; fixed by the parser before any judgment) and on all eligible
questions, with a family bootstrap (2,000 draws, seed 7) and the number of questions on which the two systems differ.
Prints EVAL lines and writes report.json into each evaluation directory.
"""
import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, read_json, save_json, table  # noqa: E402
from semantics import Ontology  # noqa: E402

GEO = ("observed_at", "fished_in", "landed_at", "origin", "destination", "reared_at")


def eligible_qids(run):
    onto = Ontology()
    out = set()
    for q in lines(run / "queries.jsonl"):
        c = q.get("constraints") or {}
        t = "taxon" in c and any(p == c["taxon"] for p in onto.taxon_parent.values())
        g = any(r in c and any(c[r] in ps for ps in onto.region_parents.values()) for r in GEO)
        if t or g:
            out.add(q["qid"])
    return out


def family_boot(diffs, fam, reps=2000, seed=7):
    by = defaultdict(list)
    for q, d in diffs.items():
        by[fam[q]].append(d)
    fams = sorted(by)
    means = {f: statistics.mean(v) for f, v in by.items()}
    rng = random.Random(seed)
    vals = sorted(statistics.mean(means[rng.choice(fams)] for _ in fams) for _ in range(reps))
    return round(statistics.mean(means.values()), 4), round(vals[int(.025 * reps)], 4), round(vals[int(.975 * reps) - 1], 4), len(fams)


def contrast(per, a, b, qids, fam):
    d = {q: per[(q, a)] - per[(q, b)] for q in qids if (q, a) in per and (q, b) in per}
    if not d:
        return None
    m, lo, hi, nf = family_boot(d, fam)
    return {"queries": len(d), "families": nf, "delta": m, "ci95": [lo, hi], "nonzero": sum(abs(x) > 1e-12 for x in d.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluation", type=Path, action="append", required=True)
    ap.add_argument("--label", action="append", default=[])
    a = ap.parse_args()
    for i, e in enumerate(a.evaluation):
        label = a.label[i] if i < len(a.label) else e.name
        meta = read_json(e / "evaluation.json")
        run = ROOT / "results" / meta["source_run"]
        rows = table(e / "per_query.tsv")
        all_q = sorted({r["qid"] for r in rows})
        split_all = {r["qid"]: r["split"] for r in rows}
        # questions without any judged relevant paper have no nDCG and are excluded, as in the protocol
        per = {(r["qid"], r["system"]): float(r["ndcg10"]) for r in rows if str(r["ndcg10"]).strip() not in ("", "nan", "None")}
        rows = [r for r in rows if (r["qid"], r["system"]) in per]
        fam = {r["qid"]: r["family"] for r in rows}
        split = {r["qid"]: r["split"] for r in rows}
        systems = sorted({r["system"] for r in rows}, key=lambda s: (len(s), s))
        test = sorted(q for q in fam if split[q] == "test")
        allq = sorted(fam)
        elig = eligible_qids(run)
        rep = {"label": label, "excluded_questions": [q for q in all_q if q not in fam], "evaluation": e.name, "run": run.name, "qrels": meta.get("source") or "experts",
               "selected_weight": meta.get("selected_weight"), "selected_mu": meta.get("selected_mu"), "systems": {}}
        for s in systems:
            t = [per[(q, s)] for q in test if (q, s) in per]
            al = [per[(q, s)] for q in allq if (q, s) in per]
            rep["systems"][s] = {"test_ndcg10": round(statistics.mean(t), 4) if t else None,
                                 "all_ndcg10": round(statistics.mean(al), 4) if al else None}
        rep["contrasts_test"] = [{k: r[k] for k in ("comparison", "role", "queries", "families", "delta_ndcg10", "ci95_low",
                                                     "ci95_high", "wilcoxon_p", "holm_p")}
                                 for r in table(e / "contrasts.tsv") if r["split"] == "test"]
        rep["eligible"] = {"test": contrast(per, "M7", "M6", [q for q in test if q in elig], fam),
                           "all": contrast(per, "M7", "M6", [q for q in allq if q in elig], fam),
                           "test_M7h_M6h": contrast(per, "M7h", "M6h", [q for q in test if q in elig], fam),
                           "all_M7h_M6h": contrast(per, "M7h", "M6h", [q for q in allq if q in elig], fam)}
        rep["all_questions"] = {c: contrast(per, *c.split("-"), allq, fam) for c in
                                ("M7-M6", "M7-M3", "M8-M3", "M9-M3", "M7-M9", "M9ev-M9", "M7h-M7", "M8h-M3")}
        save_json(e / "report.json", rep)
        print(f"EVAL {label} | weight {rep['selected_weight']} mu {rep['selected_mu']} | qrels {Path(str(rep['qrels'])).name} | "
              f"questions without a relevant paper: {len(rep['excluded_questions'])} "
              f"(test {sum(split_all.get(q) == 'test' for q in rep['excluded_questions'])})")
        print(f"EVAL {label} | test nDCG@10 | " + " ".join(f"{s} {v['test_ndcg10']:.3f}" for s, v in rep["systems"].items()
                                                         if v["test_ndcg10"] is not None))
        print(f"EVAL {label} | all nDCG@10 | " + " ".join(f"{s} {v['all_ndcg10']:.3f}" for s, v in rep["systems"].items()
                                                        if v["all_ndcg10"] is not None))
        for r in rep["contrasts_test"]:
            print(f"EVAL {label} | test {r['comparison']} ({r['role']}) | d {float(r['delta_ndcg10']):+.4f} "
                  f"[{float(r['ci95_low']):+.4f},{float(r['ci95_high']):+.4f}] | p {r['wilcoxon_p'] or '-'} holm {r['holm_p'] or '-'}")
        for k, v in list(rep["eligible"].items()) + [("all40 " + k, v) for k, v in rep["all_questions"].items()]:
            if v:
                print(f"EVAL {label} | {k} | n {v['queries']} ({v['families']} fam, {v['nonzero']} differ) | d {v['delta']:+.4f} "
                      f"[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()

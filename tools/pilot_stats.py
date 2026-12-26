"""Pre-judgment statistics of a pilot ranking run (no relevance labels needed).

  python tools/pilot_stats.py --run results/<rank run> [--pool annotations/<run>_k10_bg3] [--weight 0.25]

Per system at the run's weight: witnessed papers in the top 10 (M7 witness, h_tau >= tau), top-10 overlap with M3
and with M7, and the number of questions whose top 10 (set or order) differs between M7 and M6, overall and on the
inference-eligible questions (a requested taxon or place has a descendant in the ontology). With --pool: pool size
per question. Writes results/<ts>_pilot_stats_<id>/pilot_stats.json and prints a short report.
"""
import argparse
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import lines, new_run, read_json, save_json, table  # noqa: E402
from evaluation import run_systems  # noqa: E402
from ranking import sorted_rows  # noqa: E402
from semantics import Ontology  # noqa: E402

GEO = ("observed_at", "fished_in", "landed_at", "origin", "destination", "reared_at")


def eligible(q, onto):
    c = q.get("constraints") or {}
    t = "taxon" in c and any(p == c["taxon"] for p in onto.taxon_parent.values())
    g = any(r in c and any(c[r] in ps for ps in onto.region_parents.values()) for r in GEO)
    return bool(t or g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pool", type=Path)
    ap.add_argument("--weight", type=float)
    a = ap.parse_args()
    man = read_json(a.run / "manifest.json")
    w = a.weight if a.weight is not None else man["weight"]
    mu = man.get("mu", 1.0)
    onto = Ontology()
    qs = {q["qid"]: q for q in lines(a.run / "queries.jsonl")}
    feats = defaultdict(list)
    for r in lines(a.run / "features.jsonl"):
        feats[r["qid"]].append(r)
    systems = [s for s in run_systems(a.run) if s not in ("M1", "M2")]
    top = {s: {qid: sorted_rows(rows, s, w, mu)[:10] for qid, rows in feats.items()} for s in systems}
    witness = lambda r: r.get("inferred", 0) >= 1
    out = {"run": a.run.name, "weight": w, "mu": mu, "questions": len(qs), "candidates_per_question": statistics.mean(len(v) for v in feats.values()),
           "eligible": sorted(q for q in qs if eligible(qs[q], onto)), "systems": {}}
    elig = set(out["eligible"])
    out["questions_with_any_witness_in_100"] = sum(any(witness(r) for r in rows) for rows in feats.values())
    out["questions_with_direct_witness_in_100"] = sum(any(r.get("direct", 0) >= 1 for r in rows) for rows in feats.values())
    for s in systems:
        t = top[s]
        if not any(t.values()):
            continue
        ov = lambda other: statistics.mean(len({r["id"] for r in t[q]} & {r["id"] for r in top[other][q]}) / 10 for q in t)
        out["systems"][s] = {"witnessed_in_top10": sum(witness(r) for q in t for r in t[q]),
                             "overlap_top10_with_M3": round(ov("M3"), 3) if "M3" in top else None,
                             "overlap_top10_with_M7": round(ov("M7"), 3) if "M7" in top else None}
    if "M7" in top and "M6" in top:
        diff = [q for q in feats if [r["id"] for r in top["M7"][q]] != [r["id"] for r in top["M6"][q]]]
        diffset = [q for q in feats if {r["id"] for r in top["M7"][q]} != {r["id"] for r in top["M6"][q]}]
        out["m7_vs_m6_top10_order_differs"] = sorted(diff)
        out["m7_vs_m6_top10_set_differs"] = sorted(diffset)
        out["m7_vs_m6_differs_outside_eligible"] = sorted(set(diff) - elig)
        out["m7_vs_m6_differs_by_split"] = {sp: sum(qs[q].get("split") == sp for q in diff) for sp in ("train", "dev", "test")}
    rows_all = [r for v in feats.values() for r in v]
    if rows_all and "inferred_h" in rows_all[0]:                 # classifier index (M6h-M8h)
        out["hybrid"] = {"questions_with_direct_witness_in_100": sum(any(r["direct_h"] >= 1 for r in v) for v in feats.values()),
                         "questions_with_any_witness_in_100": sum(any(r["inferred_h"] >= 1 for r in v) for v in feats.values()),
                         "candidates_with_witness_rules": sum(r["inferred"] >= 1 for r in rows_all),
                         "candidates_with_witness_hybrid": sum(r["inferred_h"] >= 1 for r in rows_all)}
        if "M7h" in top and "M6h" in top:
            d = [q for q in feats if [r["id"] for r in top["M7h"][q]] != [r["id"] for r in top["M6h"][q]]]
            out["hybrid"]["m7h_vs_m6h_top10_order_differs"] = sorted(d)
            out["hybrid"]["m7h_vs_m6h_differs_test"] = sum(qs[q].get("split") == "test" for q in d)
    if rows_all and "llm" in rows_all[0]:
        key = "llm_logit" if "llm_logit" in rows_all[0] else "llm"
        vals = sorted(r[key] for r in rows_all)
        out["llm_score"] = {"field": key, "ties_at_min_share": round(sum(v == vals[0] for v in vals) / len(vals), 3),
                            "quantiles": [round(vals[int(q * (len(vals) - 1))], 4) for q in (0, .1, .5, .9, 1)]}
    if a.pool and (a.pool / "pool.json").exists():
        pool = table(a.pool / "assessor_1.csv")
        per = defaultdict(int)
        for r in pool:
            per[r["qid"]] += 1
        out["pool"] = {"pairs": len(pool), "per_question_mean": statistics.mean(per.values()),
                       "per_question_min": min(per.values()), "per_question_max": max(per.values())}
    stage, dest = new_run("pilot_stats")
    save_json(stage / "pilot_stats.json", out)
    os.replace(stage, dest)
    for k in ("questions", "questions_with_direct_witness_in_100", "questions_with_any_witness_in_100", "eligible",
              "m7_vs_m6_top10_order_differs", "m7_vs_m6_top10_set_differs", "m7_vs_m6_differs_by_split", "pool",
              "hybrid", "llm_score"):
        print(k, out.get(k))
    for s, v in out["systems"].items():
        print(s, v)
    print("Pilot statistics:", dest)


if __name__ == "__main__":
    main()

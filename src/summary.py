"""Descriptive summary of one ranking run (no relevance labels needed): how event evidence and the ontology
change the probes' rankings. Printed compactly so a Kaggle log is enough to update the manuscript."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import lines, read_json, save_json, table, write_table

REWEIGHTED = ("M5", "M6", "M7", "M7tax", "M7geo", "M8", "M8bin", "M8nopen")


def _tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def run_summary(run, k=10, examples=2):
    run = Path(run)
    feats = {(r["qid"], r["id"]): r for r in lines(run / "features.jsonl")}
    ranks = defaultdict(dict)
    for r in table(run / "rankings.tsv"):
        ranks[(r["qid"], r["system"])][r["id"]] = int(r["rank"])
    first = defaultdict(dict)
    if (run / "first_stage.tsv").exists():
        for r in table(run / "first_stage.tsv"):
            first[(r["qid"], r["system"])][r["id"]] = int(r["rank"])
    proofs = {(p["qid"], p["id"]): p for p in lines(run / "proofs.jsonl")}
    docs = {d["id"]: d for d in lines(run / "documents.jsonl")}
    queries = lines(run / "queries.jsonl")
    top = lambda d: {i for i, r in d.items() if r <= k}
    rows, promoted = [], []
    for q in queries:
        qid = q["qid"]
        base = ranks[(qid, "M3")]
        f = [feats[(qid, d)] for d in base]
        row = {"qid": qid, "family": q.get("family", ""), "constraints": json.dumps(q["constraints"], sort_keys=True),
               "candidates": len(base), "flat": sum(x["flat"] for x in f), "direct": sum(x["direct"] for x in f),
               "inferred": sum(x["inferred"] for x in f),
               "inferred_only": sum(1 for x in f if x["inferred"] and not x["direct"]),
               "violations": sum(x["violation"] for x in f)}
        for s in ("M3",) + REWEIGHTED:
            t = top(ranks[(qid, s)])
            row[f"{s}_evidence@{k}"] = sum(feats[(qid, d)]["inferred"] for d in t)
            row[f"{s}_violation@{k}"] = sum(feats[(qid, d)]["violation"] for d in t)
            if s != "M3":
                row[f"{s}_new@{k}"] = len(t - top(base))
                row[f"{s}_order_changed"] = int(any(ranks[(qid, s)][d] != base[d] for d in base))
        for s in ("M1", "M2", "M4"):
            if first.get((qid, s)):
                row[f"{s}_overlap@{k}_with_M3"] = len(top(first[(qid, s)]) & top(base))
        rows.append(row)
        m7 = ranks[(qid, "M7")]
        moved = sorted((d for d in top(m7) - top(base)), key=lambda d: m7[d])
        for d in moved[:examples]:
            p = proofs.get((qid, d), {})
            promoted.append({"qid": qid, "id": d, "M3_rank": base[d], "M7_rank": m7[d], "stratum": docs[d].get("stratum", ""),
                             "inferred_only": int(feats[(qid, d)]["inferred"] and not feats[(qid, d)]["direct"]),
                             "section": p.get("section", ""),
                             "sources": ";".join(sorted({a["source"] for a in (p.get("assertions") or {}).values() if a})),
                             "edges": json.dumps(p.get("edges") or [], ensure_ascii=False)[:200],
                             "passage": (p.get("passage") or "")[:220]})
    tot = lambda key: sum(r[key] for r in rows)
    overall = {"queries": len(rows), "candidates": tot("candidates"), "flat": tot("flat"), "direct": tot("direct"),
               "inferred": tot("inferred"), "inferred_only": tot("inferred_only"), "violations": tot("violations")}
    for s in ("M3",) + REWEIGHTED:
        overall[f"{s}_evidence@{k}"] = tot(f"{s}_evidence@{k}")
        overall[f"{s}_violation@{k}"] = tot(f"{s}_violation@{k}")
        if s != "M3":
            overall[f"{s}_queries_top{k}_changed"] = sum(1 for r in rows if r[f"{s}_new@{k}"])
            overall[f"{s}_new@{k}"] = tot(f"{s}_new@{k}")
    man = read_json(run / "manifest.json")
    ext = read_json(run / "extraction.json") if (run / "extraction.json").exists() else {}
    strata = Counter(d.get("stratum", "") for d in docs.values())
    summary = {"run": run.name, "documents": man["document_count"], "events": man["event_count"], "proofs": man["proof_count"],
               "weight": man.get("weight"), "mu": man.get("mu"), "tau": man.get("tau"), "limit": man.get("limit"),
               "ontology": man.get("ontology"), "invariance": man.get("invariance_checks"), "strata": dict(strata),
               "documents_with_events": ext.get("documents_with_events"), "overall": overall}
    write_table(run / "summary_queries.tsv", list(rows[0]), rows)
    if promoted:
        write_table(run / "summary_promoted.tsv", list(promoted[0]), promoted)
    save_json(run / "summary.json", summary)
    # LaTeX: one row per probe (direct, inferred, inferred-only, violations, evidence@k M3->M7, violation@k M3->M8, new@k M7/M8)
    tex = [f"% Generated from {run.name} by run.py summarize. Do not edit by hand.",
           r"\newcommand{\censusrows}{%"]
    for r in rows:
        tex.append(" & ".join(str(x) for x in (
            r["qid"], r["direct"], r["inferred"], r["inferred_only"], r["violations"],
            f"{r[f'M3_evidence@{k}']}$\\to${r[f'M7_evidence@{k}']}", f"{r[f'M3_violation@{k}']}$\\to${r[f'M8_violation@{k}']}",
            r[f"M7_new@{k}"], r[f"M8_new@{k}"])) + r" \\")
    tex.append("}")
    for key, val in (("censusdirect", overall["direct"]), ("censusinferred", overall["inferred"]),
                     ("censusinferredonly", overall["inferred_only"]), ("censusviolations", overall["violations"]),
                     ("censusMthreeevidence", overall[f"M3_evidence@{k}"]), ("censusMsevenevidence", overall[f"M7_evidence@{k}"]),
                     ("censusMthreeviolation", overall[f"M3_violation@{k}"]), ("censusMeightviolation", overall[f"M8_violation@{k}"]),
                     ("censusMsevenchanged", overall[f"M7_queries_top{k}_changed"]),
                     ("censusMeightchanged", overall[f"M8_queries_top{k}_changed"])):
        tex.append(r"\newcommand{\%s}{%s}" % (key, val))
    (run / "summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    # compact log output
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    cols = ["qid", "family", "candidates", "flat", "direct", "inferred", "inferred_only", "violations",
            f"M3_evidence@{k}", f"M7_evidence@{k}", f"M8_evidence@{k}", f"M3_violation@{k}", f"M8_violation@{k}",
            f"M5_new@{k}", f"M6_new@{k}", f"M7_new@{k}", f"M7tax_new@{k}", f"M7geo_new@{k}", f"M8_new@{k}", f"M8bin_new@{k}",
            f"M8nopen_new@{k}"] + [c for c in rows[0] if c.endswith("_with_M3")]
    print("QUERIES\t" + "\t".join(cols))
    for r in rows:
        print("Q\t" + "\t".join(str(r.get(c, "")) for c in cols))
    for p in promoted:
        print("PROMOTED\t" + "\t".join(str(p[c]) for c in p))
    print("Summary:", run / "summary.json")
    return summary

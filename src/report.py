"""Before/after comparison of two ranking runs and LaTeX tables for the manuscript."""
import json
from collections import defaultdict
from pathlib import Path

from common import RESULTS, lines, new_run, read_json, save_json, table, write_table
import os


def _ranks(run):
    out = defaultdict(dict)
    for r in table(Path(run) / "rankings.tsv"):
        out[(r["qid"], r["system"])][r["id"]] = int(r["rank"])
    return out


def _proofs(run):
    return {(p["qid"], p["id"]): p for p in lines(Path(run) / "proofs.jsonl")}


def _features(run):
    return {(r["qid"], r["id"]): r for r in lines(Path(run) / "features.jsonl")}


def reason(old_f, new_f, new_p):
    """Short label explaining why the evidence changed between the two runs."""
    o, n = old_f.get("D", 0), new_f["inferred"]
    if n and not o:
        src = {a["source"] for a in (new_p.get("assertions") or {}).values() if a}
        return "new event support (" + ", ".join(sorted(src)) + ")"
    if o and not n:
        c = new_p.get("conflict") if new_p else None
        return "v1 support withdrawn" + (f"; conflict on {c.get('role', c.get('kind'))}" if c else "")
    if new_f["violation"]:
        c = new_p.get("conflict") or {}
        return f"explicit {c.get('kind', 'conflict')} on {c.get('role', 'event')} (M8 penalty)"
    if n and o:
        return "support kept"
    return ""


def compare_runs(old, new, old_system="D", new_systems=("M7", "M8")):
    old, new = Path(old), Path(new)
    ro, rn = _ranks(old), _ranks(new)
    fo, fn = _features(old), _features(new)
    pn = _proofs(new)
    docs = {d["id"]: d for d in lines(new / "documents.jsonl")}
    qs = lines(new / "queries.jsonl")
    rows, summary = [], []
    for q in qs:
        qid = q["qid"]
        a = ro[(qid, "A")]
        old_sys = ro[(qid, old_system)]
        base = rn[(qid, "M3")]
        changed = set()
        for did in base:
            if old_sys.get(did) != a.get(did) or any(rn[(qid, s)].get(did) != base[did] for s in new_systems):
                changed.add(did)
            if fo.get((qid, did), {}).get("D") or fn[(qid, did)]["inferred"] or fn[(qid, did)]["violation"]:
                changed.add(did)
        for did in sorted(changed, key=lambda d: base[d]):
            f_old, f_new, p = fo.get((qid, did), {}), fn[(qid, did)], pn.get((qid, did), {})
            rows.append({"qid": qid, "id": did, "title": docs[did]["title"][:120],
                         "rank_text": base[did], "rank_v1_" + old_system: old_sys.get(did),
                         **{"rank_v2_" + s: rn[(qid, s)].get(did) for s in new_systems},
                         "v1_flag": f_old.get(old_system if old_system in "BCD" else "D"),
                         "v2_inferred": f_new["inferred"], "v2_graded": round(f_new["graded"], 3), "v2_violation": f_new["violation"],
                         "v2_witness_section": p.get("section", ""), "v2_witness_passage": (p.get("passage") or "")[:300],
                         "v2_witness_sources": ";".join(sorted({x["source"] for x in (p.get("assertions") or {}).values() if x})),
                         "v2_conflict": json.dumps(p.get("conflict"), ensure_ascii=False) if p.get("conflict") else "",
                         "reason": reason(f_old, f_new, p)})
        top = lambda d: {k for k, r in d.items() if r <= 10}
        summary.append({"qid": qid, "query": q["query"], "constraints": json.dumps(q["constraints"]),
                        "v1_pairs_D_not_C": sum(1 for (qq, _), f in fo.items() if qq == qid and f.get("D") and not f.get("C")),
                        "v1_order_changed": int(any(old_sys[d] != a[d] for d in a)),
                        "v1_top10_changed": int(top(old_sys) != top(a)),
                        **{f"v2_{s}_order_changed": int(any(rn[(qid, s)][d] != base[d] for d in base)) for s in new_systems},
                        **{f"v2_{s}_top10_changed": int(top(rn[(qid, s)]) != top(base)) for s in new_systems},
                        "v2_direct": sum(fn[(qid, d)]["direct"] for d in base),
                        "v2_inferred": sum(fn[(qid, d)]["inferred"] for d in base),
                        "v2_inferred_only": sum(fn[(qid, d)]["inferred"] and not fn[(qid, d)]["direct"] for d in base),
                        "v2_violations": sum(fn[(qid, d)]["violation"] for d in base)})
    stage, dest = new_run("compare")
    write_table(stage / "compare_pairs.tsv", list(rows[0]), rows)
    write_table(stage / "compare_queries.tsv", list(summary[0]), summary)
    md = [f"# Before/after: {old.name} ({old_system}) vs {new.name} ({', '.join(new_systems)})", ""]
    for s in summary:
        md.append(f"## {s['qid']}: {s['query']}")
        md.append(f"constraints {s['constraints']}; v1 order changed {s['v1_order_changed']}, "
                  + ", ".join(f"v2 {k[3:]} {v}" for k, v in s.items() if k.startswith("v2_")))
        for r in rows:
            if r["qid"] == s["qid"] and (r["reason"] or r["rank_text"] != r.get("rank_v2_M7")):
                md.append(f"- {r['id']} text #{r['rank_text']} -> v1 {old_system} #{r['rank_v1_' + old_system]}, "
                          + ", ".join(f"{k[8:]} #{r[k]}" for k in r if k.startswith("rank_v2_")) + f" | {r['reason']}")
                if r["v2_witness_passage"]:
                    md.append(f"  - witness ({r['v2_witness_section']}; {r['v2_witness_sources']}): \"{r['v2_witness_passage']}\"")
        md.append("")
    (stage / "compare.md").write_text("\n".join(md), encoding="utf-8")
    save_json(stage / "compare.json", {"old": old.name, "new": new.name, "old_system": old_system, "new_systems": list(new_systems)})
    os.replace(stage, dest)
    print("Comparison:", dest)
    return dest


def _tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def latex_report(run, evaluation=None, compare=None):
    """Write tables.tex next to the run: corpus/extraction, rank-change probe, and (if labelled) metrics."""
    run = Path(run)
    man = read_json(run / "manifest.json")
    ext = read_json(run / "extraction.json") if (run / "extraction.json").exists() else {}
    out = [f"% Generated from {run.name}. Do not edit by hand.", ""]
    out.append(r"\newcommand{\runid}{" + _tex(run.name) + "}")
    out.append(r"\newcommand{\ndocs}{" + str(man["document_count"]) + "}")
    out.append(r"\newcommand{\nqueries}{" + str(man["query_count"]) + "}")
    out.append(r"\newcommand{\nevents}{" + str(man["event_count"]) + "}")
    if ext:
        src = ext["assertions_by_source"]
        tot = sum(src.values())
        out.append(r"\newcommand{\extractionrows}{%")
        for k in ("observation", "rearing", "transfer", "capture", "capture_intent", "landing"):
            out.append(f"{_tex(k)} & {ext['by_type'].get(k, 0)} \\\\")
        out.append("}")
        out.append(r"\newcommand{\assertionrows}{%")
        for k in ("explicit", "coordinated", "linked-paragraph", "linked-section", "linked-document"):
            out.append(f"{_tex(k)} & {src.get(k, 0)} & {100 * src.get(k, 0) / max(1, tot):.1f} \\\\")
        out.append("}")
        d = ext.get("diagnostics", {})
        for k in ("sentences", "hedged", "negated_triggers", "unresolved_links", "linked", "intent_only"):
            out.append(r"\newcommand{\diag" + k.replace("_", "") + "}{" + str(d.get(k, 0)) + "}")
    if compare:
        rows = table(Path(compare) / "compare_queries.tsv")
        out.append(r"\newcommand{\comparerows}{%")
        for r in rows:
            out.append(" & ".join([r["qid"], r["v1_order_changed"], r["v1_top10_changed"], r["v2_direct"], r["v2_inferred"],
                                   r["v2_inferred_only"], r.get("v2_M7_order_changed", ""), r.get("v2_M8_order_changed", ""),
                                   r["v2_violations"]]) + r" \\")
        out.append("}")
    if evaluation:
        ev = Path(evaluation)
        cons = table(ev / "contrasts.tsv")
        out.append(r"\newcommand{\contrastrows}{%")
        for r in cons:
            if r["split"] in ("test", "dev") and r["kind"] == "natural":
                f = lambda x: f"{float(x):.3f}" if x not in ("", None) else "--"
                out.append(" & ".join([_tex(r["comparison"]), r["split"], r["queries"], r["families"], f(r["delta_ndcg10"]),
                                       f"[{f(r['ci95_low'])}, {f(r['ci95_high'])}]", f(r.get("wilcoxon_p", "")),
                                       f(r.get("holm_p", ""))]) + r" \\")
        out.append("}")
    path = run / "tables.tex"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("LaTeX macros:", path)
    return path
